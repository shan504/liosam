"""Check the complete command sweep against the recorded navigation corridor.

This is a final motion gate, in addition to Nav2's global/local KeepoutFilters.
It does not create free cells, change a velocity, or grant motion authority.
"""
import ast
import math
from pathlib import Path
import time

import numpy as np
import yaml
from corridor_boundary import polygon_cells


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
        self.rejected_checks = {}
        self.last_rejection = None
        self.last_rejection_time = None

    def _reject(self, reason, pose, command, pose_age, *, sample_pose=None,
                sample_time=None, footprint=None):
        """Keep one bounded rejection even if the next command is accepted.

        Counters count guard checks (command callbacks AND timer rechecks),
        not DDS commands. Geometry is collected only after a failed check;
        it never affects the acceptance decision or expands the allowed road.
        """
        self.reason = reason
        self.rejected_checks[reason] = self.rejected_checks.get(reason, 0) + 1
        now = time.monotonic()
        def number(value):
            return round(float(value), 6) if math.isfinite(value) else None
        detail = {'reason': reason, 'time_monotonic_s': round(now, 6),
                  'pose': None if pose is None else [number(v) for v in pose],
                  'pose_age_s': number(pose_age), 'command': [number(v) for v in command]}
        if sample_pose is not None:
            detail.update(sample_time_s=number(sample_time),
                          sample_pose=[number(v) for v in sample_pose])
            try:
                x, y, yaw = sample_pose
                c, s = math.cos(yaw), math.sin(yaw)
                polygon = footprint @ np.array([[c, s], [-s, c]]) + [x, y]
                cells = polygon_cells(polygon, self.grid.resolution, self.grid.origin)
                inside = ((cells[:, 0] >= 0) & (cells[:, 1] >= 0) &
                          (cells[:, 0] < self.grid.width) & (cells[:, 1] < self.grid.height))
                allowed = np.zeros(len(cells), dtype=bool)
                allowed[inside] = self.grid.allowed[cells[inside, 1], cells[inside, 0]]
                bad = cells[~allowed]
                detail.update(overlap_cells=len(cells), outside_cells=len(bad),
                              outside_map_cells=int(np.count_nonzero(~inside)),
                              cell_resolution_m=self.grid.resolution,
                              # Up to four [column,row] indices and their map XY
                              # centres distinguish edge grazing from a genuinely
                              # misplaced footprint without growing the log.
                              outside_cell_examples=bad[:4].tolist(),
                              outside_xy_examples=np.round(self.grid.origin +
                                  (bad[:4] + .5)*self.grid.resolution, 6).tolist())
            except Exception as error:
                # Evidence collection must never interrupt the already-decided
                # rejection/StopMove, even for numerically invalid far-away TF.
                detail['geometry_diagnostic_error'] = type(error).__name__
        self.last_rejection, self.last_rejection_time = detail, now
        return False

    def diagnostics(self, now=None):
        now = time.monotonic() if now is None else now
        return {'rejected_checks_by_reason': dict(self.rejected_checks),
                'last_rejection_age_s': (None if self.last_rejection_time is None else
                                         round(max(0., now-self.last_rejection_time), 3)),
                'last_rejection': self.last_rejection}

    def accept_info(self, message):
        self.info_ready = bool(message.type == 0 and message.base == 0. and
                               message.multiplier == 1. and
                               message.filter_mask_topic == self.MASK_TOPIC)
        if not self.info_ready:
            self.reason = 'corridor_invalid_filter_info'

    def check(self, pose, command, pose_age):
        """Return False for unobserved/outside cells, stale TF, or any swept overlap."""
        if not all(math.isfinite(v) for v in command):
            return self._reject('corridor_nonfinite_command', pose, command, pose_age)
        # A stop remains possible before any map or localization is available.
        if not any(abs(v) > 1e-9 for v in command):
            return True
        if self.grid is None:
            return self._reject('corridor_waiting_mask', pose, command, pose_age)
        if not self.info_ready:
            return self._reject('corridor_waiting_filter_info', pose, command, pose_age)
        if pose is None or not np.isfinite(pose).all() or len(pose) != 3:
            return self._reject('corridor_pose_unavailable', pose, command, pose_age)
        # Same bounded source-TF deadline as localization_odom_timeout. This
        # does not renew the pose or bypass the footprint/sweep checks below.
        if not math.isfinite(pose_age) or not -.1 <= pose_age <= .6:
            return self._reject('corridor_pose_stale', pose, command, pose_age)
        x, y, yaw = pose
        # Most road-centre commands have ample surveyed clearance. A box
        # enclosing all body rotations/translations AND the existing sampled
        # envelopes proves those exact checks would pass, in one small slice.
        # No acceptance cache: new poses, commands and masks are checked again.
        # A failed box proof falls back to the unchanged exact sweep below.
        vx, vy, wz = command
        travel_rate = math.hypot(vx, vy) + abs(wz) * self.radius
        steps = max(1, int(math.ceil(travel_rate * self.horizon /
                                     (float(self.grid.resolution) * .25))))
        swept_footprint = expand_convex_footprint(self.footprint,
                                                 travel_rate * self.horizon / (2. * steps))
        reach = max(self.radius, float(np.linalg.norm(swept_footprint, axis=1).max()))
        reach += math.hypot(vx, vy) * self.horizon
        if self.grid.box_allowed([x-reach, y-reach], [x+reach, y+reach]):
            self.reason = 'corridor_command_inside'
            return True
        if not self.grid.footprint_allowed(x, y, yaw, self.footprint):
            return self._reject('corridor_current_footprint_outside', pose, command, pose_age,
                                sample_pose=pose, sample_time=0., footprint=self.footprint)
        # Bound motion of EVERY footprint vertex between samples. Expand each
        # sampled polygon by the maximum half-step vertex travel, covering the
        # intervals too (including shallow corner grazing during a pure turn).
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
            sample = (x + cosine * dx - sine * dy, y + sine * dx + cosine * dy, yaw + angle)
            if not self.grid.footprint_allowed(*sample, swept_footprint):
                return self._reject('corridor_predicted_boundary', pose, command, pose_age,
                                    sample_pose=sample, sample_time=t, footprint=swept_footprint)
        self.reason = 'corridor_command_inside'
        return True
