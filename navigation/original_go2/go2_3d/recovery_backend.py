"""Spawn-worker endpoint for the unchanged selected-map recovery algorithm.

Only the child constructs the Open3D map/index or calls Relocalizer.observe.
The parent receives plain data; no native objects cross the process boundary.
"""
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np


def load_map_source(source):
    if source['kind'] == 'array':
        return np.asarray(source['points'])
    if source['kind'] != 'mmap':
        raise ValueError('unknown recovery map source')
    path = Path(source['path'])
    stat = path.stat()
    if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != tuple(source['stat']):
        raise ValueError('recovery map cache changed before worker initialization')
    dtype = np.dtype(source['dtype'])
    if dtype.hasobject:
        raise ValueError('recovery map cannot use object dtype')
    return np.memmap(path, mode='r', dtype=dtype, offset=source['offset'],
                     shape=tuple(source['shape']), order='C')


class RecoveryBackend:
    def __init__(self, source, config):
        import open3d as o3d
        from relocalization import RecoveryConfig, Relocalizer

        self._points = load_map_source(source)
        self.relocalizer = Relocalizer(self._points, RecoveryConfig(**config))
        self.worker_info = dict(backend='recovery', open3d_version=o3d.__version__,
                                map_points=len(self._points), map_source=source['kind'])

    def reset(self):
        self.relocalizer.reset()

    def observe(self, points, odom, correction, stamp):
        # monotonic time is shared by processes on the same host. Measure age
        # after dispatch, not before serialization/queueing in the ROS process.
        return asdict(self.relocalizer.observe(points, odom, correction,
                                               stamp, time.monotonic()))
