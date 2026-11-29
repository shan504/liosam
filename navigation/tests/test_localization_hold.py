"""Delayed accepted scans keep measured motion, not just net displacement."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'original_go2/go2_3d'
sys.path.insert(0, str(ROOT))
from geometry import pose_matrix
from localization_hold import OdometryBudget


def pose(x=0., angle=0.):
    return pose_matrix([x, 0., 0.], [0., 0., np.sin(angle/2), np.cos(angle/2)])


class DelayedAcceptanceBudget(unittest.TestCase):
    def test_rebase_counts_out_and_back_since_exact_source_pose(self):
        old = OdometryBudget()
        old.reset(pose(-.2), 100)
        old.observe(pose(.9), 200)
        old.observe(pose(), 300)
        newer = old.rebased(pose(), 150)
        self.assertAlmostEqual(newer.distance, 1.8)
        self.assertEqual(newer.stamp, 300)
        self.assertEqual(newer.exceeded(1.5, np.pi), 'odometry_distance_limit')
        self.assertAlmostEqual(old.distance, 2.0)  # Original budget was not mutated.

    def test_rebase_counts_opposite_turns_and_excludes_pre_source_motion(self):
        old = OdometryBudget()
        old.reset(pose(angle=-.5), 100)
        old.observe(pose(), 200)
        old.observe(pose(angle=np.deg2rad(70.)), 300)
        old.observe(pose(), 400)
        newer = old.rebased(pose(), 200)
        self.assertAlmostEqual(np.degrees(newer.angle), 140.)
        self.assertEqual(newer.exceeded(1.5, np.deg2rad(120.)), 'odometry_angle_limit')
        self.assertAlmostEqual(newer.distance, 0.)

    def test_history_gap_cannot_silently_reduce_motion_budget(self):
        old = OdometryBudget()
        old.reset(pose(), 1)
        for stamp in range(2, 1030):
            old.observe(pose(), stamp)
        self.assertEqual(len(old.history), 1024)
        with self.assertRaisesRegex(ValueError, 'predates'):
            old.rebased(pose(), 2)
        self.assertEqual(old.rebased(pose(), 1028).stamp, 1029)

    def test_explicit_reset_discards_previous_localization_episode(self):
        budget = OdometryBudget()
        budget.reset(pose(), 10)
        budget.observe(pose(2.), 20)
        budget.reset(pose(5.), 30)
        self.assertEqual(budget.distance, 0.)
        self.assertEqual(len(budget.history), 1)
        self.assertFalse(budget.observe(pose(), 29))
        self.assertEqual(budget.stamp, 30)


if __name__ == '__main__':
    unittest.main()
