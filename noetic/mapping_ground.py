"""Measured mapping display ground; never modifies point coordinates or TF.

Dense previews are refitted from their current corrected geometry and historical
body anchors. No planes from a previous pose-graph revision are reused.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       'navigation' / 'original_go2' / 'go2_3d'))
from live_ground import measured_ground, ground_candidates, grounded_components
from corridor_recorder import pose_matrix, mount_from_parameter
from surveyed_corridor import rigid_matrix


def standing_height(ground_from_source, first_lidar_pose, mount):
    """Same first-body-height contract used by navigation map preparation."""
    mount = mount_from_parameter(mount)
    body = (rigid_matrix(ground_from_source) @ rigid_matrix(first_lidar_pose) @
            np.linalg.inv(pose_matrix(mount['xyz'] + mount['xyzw'])))
    height = float(body[2, 3])
    if not np.isfinite(height) or not .1 < height < 1.:
        raise ValueError('首帧机身高度与地面/安装标定不符，不能猜测随行地面')
    return height


def body_positions(ground_from_source, lidar_poses, mount):
    mount = mount_from_parameter(mount)
    ground = rigid_matrix(ground_from_source)
    inverse = np.linalg.inv(pose_matrix(mount['xyz'] + mount['xyzw']))
    return np.asarray([(ground @ rigid_matrix(pose) @ inverse)[:3, 3]
                       for pose in lidar_poses], dtype=float).reshape(-1, 3)


def fit_snapshot(points, bodies, height):
    """Fit one corrected accumulated snapshot, using historical body priors."""
    bodies = np.asarray(bodies, dtype=float).reshape(-1, 3)
    if not np.isfinite(bodies).all() or not .1 < float(height) < 1.:
        raise ValueError('Invalid mapping ground body anchors')
    if not len(bodies):
        return None
    anchors = bodies.copy()
    anchors[:, 2] -= height
    candidates, parameters = ground_candidates(np.asarray(points)[:, :3])
    return grounded_components(candidates, anchors, parameters)


def obstacle_selection(points, ground, band=.10):
    """Only remove observed local ground; unsupported returns remain visible."""
    points = np.asarray(points)[:, :3]
    finite = np.isfinite(points).all(axis=1)
    if not np.isfinite(band) or band < 0:
        raise ValueError('Invalid mapping ground rejection band')
    if ground is None:
        return finite
    heights, supported = ground.evaluate(points)
    return finite & (~supported | (heights >= band) | (heights <= -band))
