"""Check the complete command sweep against the recorded navigation corridor.

This is a final motion gate, in addition to Nav2's global/local KeepoutFilters.
It does not create free cells, change a velocity, or grant motion authority.
"""
import ast
import math
from pathlib import Path

import numpy as np
import yaml


def load_footprint(path):
    """Use the same padded footprint that the running Nav2 configuration uses."""
    config = yaml.safe_load(Path(path).read_text())
    shapes = []
    for key in ('global_costmap', 'local_costmap'):
        settings = config[key][key]['ros__parameters']
        footprint = settings['footprint']
        if isinstance(footprint, str):
            footprint = ast.literal_eval(footprint)
        points = np.asarray(footprint, dtype=float)
        padding = float(settings.get('footprint_padding', 0.))
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or
                not np.isfinite(points).all() or not math.isfinite(padding) or padding < 0):
            raise ValueError('Invalid navigation footprint for corridor motion guard')
        # Nav2 padFootprint applies padding along the sign of each coordinate.
        shapes.append(points + np.sign(points) * padding)
    if shapes[0].shape != shapes[1].shape or not np.allclose(shapes[0], shapes[1]):
        raise ValueError('Global/local Nav2 footprints differ; cannot choose a corridor guard footprint')
    return shapes[0]


def bounded_command(command, max_linear, max_yaw):
    """Apply the existing DDS command envelope, without raising small speeds."""
    x, y, yaw = map(float, command)
    if not all(math.isfinite(v) for v in (x, y, yaw, max_linear, max_yaw)):
        raise ValueError('Non-finite corridor command')
    if max_linear <= 0 or max_yaw <= 0:
        raise ValueError('Invalid motion envelope')
    speed = math.hypot(x, y)
    if speed > max_linear:
        x, y = x * max_linear / speed, y * max_linear / speed
    return x, y, max(-max_yaw, min(max_yaw, yaw))


def expand_convex_footprint(points, margin):
    """Circumscribe the footprint plus a disk, covering motion between samples."""
    points = np.asarray(points, dtype=float)
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    cross = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if ((lengths <= 1e-10).any() or not ((cross > 1e-10).all() or (cross < -1e-10).all())):
        raise ValueError('Corridor motion guard requires a strictly convex footprint')
    direction = 1. if cross[0] > 0 else -1.
    outward = direction * np.column_stack((edges[:, 1], -edges[:, 0])) / lengths[:, None]
    offsets = np.einsum('ij,ij->i', outward, points) + margin
    return np.asarray([np.linalg.solve(np.stack((outward[i-1], outward[i])),
                                       [offsets[i-1], offsets[i]]) for i in range(len(points))])


class MotionCorridorGuard:
    MASK_TOPIC = '/navigation/corridor_mask'

    def __init__(self, footprint, horizon=.6):
        self.footprint = np.asarray(footprint, dtype=float)
        if (self.footprint.ndim != 2 or self.footprint.shape[1] != 2 or
                len(self.footprint) < 3 or not np.isfinite(self.footprint).all() or
                not math.isfinite(horizon) or horizon <= 0):
            raise ValueError('Invalid corridor motion guard geometry')
        self.radius = float(np.linalg.norm(self.footprint, axis=1).max())
        expand_convex_footprint(self.footprint, 0.)  # validate once before accepting commands
        self.horizon = horizon
        self.grid = None
        self.info_ready = False
        self.reason = 'corridor_waiting_mask'

    def accept_info(self, message):
        self.info_ready = bool(message.type == 0 and message.base == 0. and
                               message.multiplier == 1. and
                               message.filter_mask_topic == self.MASK_TOPIC)
        if not self.info_ready:
            self.reason = 'corridor_invalid_filter_info'

    def check(self, pose, command, pose_age):
        """Return False for unobserved/outside cells, stale TF, or any swept overlap."""
        if not all(math.isfinite(v) for v in command):
            self.reason = 'corridor_nonfinite_command'
            return False
        # A stop remains possible before any map or localization is available.
        if not any(abs(v) > 1e-9 for v in command):
            return True
        if self.grid is None:
            self.reason = 'corridor_waiting_mask'
            return False
        if not self.info_ready:
            self.reason = 'corridor_waiting_filter_info'
            return False
        if pose is None or not np.isfinite(pose).all() or len(pose) != 3:
            self.reason = 'corridor_pose_unavailable'
            return False
        # Same bounded source-TF deadline as localization_odom_timeout. This
        # does not renew the pose or bypass the footprint/sweep checks below.
        if not math.isfinite(pose_age) or not -.1 <= pose_age <= .6:
            self.reason = 'corridor_pose_stale'
            return False
        x, y, yaw = pose
        if not self.grid.footprint_allowed(x, y, yaw, self.footprint):
            self.reason = 'corridor_current_footprint_outside'
            return False
        vx, vy, wz = command
        # Bound motion of EVERY footprint vertex between samples. Expand each
        # sampled polygon by the maximum half-step vertex travel, covering the
        # intervals too (including shallow corner grazing during a pure turn).
        travel_rate = math.hypot(vx, vy) + abs(wz) * self.radius
        steps = max(1, int(math.ceil(travel_rate * self.horizon /
                                     (float(self.grid.resolution) * .25))))
        swept_footprint = expand_convex_footprint(self.footprint,
                                                 travel_rate * self.horizon / (2. * steps))
        cosine, sine = math.cos(yaw), math.sin(yaw)
        for index in range(steps):
            # Midpoint envelopes cover each entire interval. An envelope at
            # t=0 would add clearance behind a tight start cap even when the
            # commanded motion only goes forward into the recorded road.
            t = self.horizon * (index + .5) / steps
            angle = wz * t
            if abs(wz) < 1e-8:
                dx, dy = vx * t, vy * t
            else:
                dx = (vx * math.sin(angle) + vy * (math.cos(angle) - 1.)) / wz
                dy = (vx * (1. - math.cos(angle)) + vy * math.sin(angle)) / wz
            if not self.grid.footprint_allowed(x + cosine * dx - sine * dy,
                                               y + sine * dx + cosine * dy,
                                               yaw + angle, swept_footprint):
                self.reason = 'corridor_predicted_boundary'
                return False
        self.reason = 'corridor_command_inside'
        return True
