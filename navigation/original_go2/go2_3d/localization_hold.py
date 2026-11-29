"""Bound dead reckoning by the last accepted scan, never by rejected scans."""
from collections import deque

import numpy as np
from geometry import rotation_angle


class OdometryBudget:
    def __init__(self):
        self.reset(None, None)

    def reset(self, odom, stamp):
        self.previous = None if odom is None else odom.copy()
        self.stamp = stamp
        self.distance = self.angle = 0.0
        self.history = deque()
        self.discarded_stamp = None
        if odom is not None and stamp is not None:
            self.history.append((stamp, odom.copy()))

    def observe(self, odom, stamp):
        if self.previous is None or stamp < self.stamp:
            return False
        if stamp > self.stamp:
            delta = np.linalg.inv(self.previous) @ odom
            self.distance += float(np.linalg.norm(delta[:3, 3]))
            self.angle += float(rotation_angle(delta))
            self.previous, self.stamp = odom.copy(), stamp
            self.history.append((stamp, odom.copy()))
            # This is a small recent odometry journal, not a map/route cap.
            # Never silently rebase to an age outside retained measurements.
            if len(self.history) > 1024:
                self.discarded_stamp = self.history.popleft()[0]
        return True

    def rebased(self, odom, stamp):
        """New accepted source anchor, preserving motion while GICP computed.

        A delayed match must not erase an out-and-back manoeuvre observed
        after its scan. Replaying newer actual odometry keeps cumulative
        distance/rotation bounds independent of solver completion latency.
        """
        if self.discarded_stamp is not None and stamp < self.discarded_stamp:
            raise ValueError('accepted scan predates retained odometry motion history')
        budget = OdometryBudget()
        budget.reset(odom, stamp)
        for observed_stamp, observed_odom in self.history:
            if observed_stamp > stamp:
                budget.observe(observed_odom, observed_stamp)
        return budget

    def exceeded(self, distance, angle):
        # Accumulate travel, including reversals; returning to the starting
        # pose cannot replenish the dead-reckoning budget.
        if self.distance > distance:
            return 'odometry_distance_limit'
        if self.angle > angle:
            return 'odometry_angle_limit'
        return ''
