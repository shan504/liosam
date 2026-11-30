"""Process fixture for dispatch/session tests; does not simulate GICP geometry."""
import ctypes
import os
import time

from recovery_backend import load_map_source


class RecoveryBackend:
    def __init__(self, source, config):
        self.points = load_map_source(source)
        self.config = config
        self.worker_info = dict(fixture='recovery_dispatch', map_source=source['kind'],
                                points=len(self.points))
        self.reset()

    def reset(self):
        self.confirmations = 0

    def observe(self, points, odom, correction, stamp):
        if points.get('delay_us'):
            block = ctypes.PyDLL(None).usleep
            block.argtypes = [ctypes.c_uint]
            block.restype = ctypes.c_int
            block(points['delay_us'])
        fresh = 0 <= time.monotonic()-stamp <= self.config['max_scan_age']
        self.confirmations = self.confirmations + 1 if fresh else 0
        return dict(accepted=fresh and self.confirmations >= self.config['confirmations'],
                    pose=odom, correction=correction, fitness=.8, rmse=.1,
                    confirmations=self.confirmations, reason='fixture',
                    child_pid=os.getpid(), tag=points.get('tag'))
