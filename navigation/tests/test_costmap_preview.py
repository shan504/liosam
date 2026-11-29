"""The browser receives bounded-rate snapshots without changing Nav2 cells."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'original_go2/go2_3d'))
from costmap_preview import GLOBAL_TOPIC, SOURCE_TOPIC, SnapshotRelay


class CostmapPreview(unittest.TestCase):
    def test_first_immediate_then_only_latest_snapshot_at_five_seconds(self):
        received = []
        relay = SnapshotRelay(received.append)
        initial = NS(header=NS(stamp=1, frame_id='map'), info=NS(resolution=.05), data=bytes([0,99,100,255]))
        relay.offer(initial, 10.)
        self.assertEqual(received, [initial])
        for index in range(1, 5):
            relay.offer(NS(header=NS(stamp=index+1), data=bytes([index])), 10.+index)
        self.assertEqual(len(received), 1)
        newest = relay.pending
        self.assertFalse(relay.tick(14.99))
        self.assertTrue(relay.tick(15.))
        self.assertIs(received[-1], newest)
        self.assertIsNone(relay.pending)
        self.assertFalse(relay.tick(30.))
        # Exact message identity: no timestamp refresh, clipping, cell clearing
        # or resampling can affect consumers of the original Nav2 topic.
        self.assertIs(received[0], initial)
        self.assertEqual(initial.header.stamp, 1)
        self.assertEqual(initial.info.resolution, .05)
        self.assertEqual(initial.data, bytes([0,99,100,255]))
        self.assertNotEqual(GLOBAL_TOPIC, SOURCE_TOPIC)


if __name__ == '__main__':
    unittest.main()
