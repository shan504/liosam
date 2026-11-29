"""Physical LiDAR self returns and signed-body diagnostics; no map-dependent rules."""
import numpy as np

SELF_HALF_EXTENT_M = .30


def lidar_xyz(points):
    """Read physical-sensor XYZ from Livox returns without changing their bytes."""
    return np.column_stack([points[name] for name in ('x', 'y', 'z')])


def filter_lidar_self(points, half_extent=SELF_HALF_EXTENT_M):
    """Drop the inclusive sensor-centred cube BEFORE per-return deskewing.

    This only excludes returns; it does not create free observations/rays. Keep
    the structured point records, intensity and individual acquisition offsets.
    The input must be physical LiDAR coordinates (identity driver extrinsics).
    """
    if not np.isfinite(half_extent) or half_extent <= 0.:
        raise ValueError('LiDAR self-filter extent must be positive and finite')
    xyz = lidar_xyz(points)
    # Compare in the original scalar dtype so exact 0.30 m FLOAT32 edges have
    # the same inclusive meaning as a caller-supplied FLOAT64 edge.
    extent = np.asarray(half_extent, dtype=xyz.dtype)
    finite = np.isfinite(xyz).all(axis=1)
    self_hit = finite & np.all(np.abs(xyz) <= extent, axis=1)
    return points[finite & ~self_hit], int(np.count_nonzero(self_hit))


def sector_counts(xyz, minimum=.5, maximum=3.):
    """Disjoint horizontal sectors; positive body X is front, positive Y left."""
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] < 3:
        raise ValueError('Signed-sector diagnostics require Nx3 XYZ')
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    keep = np.isfinite(xyz[:, :3]).all(axis=1) & (r >= minimum) & (r <= maximum)
    x, y = xyz[keep, 0], xyz[keep, 1]
    longitudinal = np.abs(x) >= np.abs(y)
    return dict(front=int(np.count_nonzero(longitudinal & (x >= 0.))),
                rear=int(np.count_nonzero(longitudinal & (x < 0.))),
                left=int(np.count_nonzero(~longitudinal & (y >= 0.))),
                right=int(np.count_nonzero(~longitudinal & (y < 0.))))
