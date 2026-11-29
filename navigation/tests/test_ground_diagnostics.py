"""Ground/guard evidence is bounded, fresh-labelled and never motion authority."""
import json
from pathlib import Path
import sys
import unittest

GO2 = Path(__file__).resolve().parents[1]/'original_go2/go2_3d'
sys.path.insert(0,str(GO2))
from navigation_diagnostics import ControlHistory, structured_status, status_event, GUARD_STATUS_MARKER
from fault_recorder import FlightRecorder
from navigation_diagnostics import TIMING_STATUS_MARKER


class GroundDiagnostics(unittest.TestCase):
    def test_control_timing_survives_text_clipping_and_expires(self):
        timing = dict(tick_gap_s=.05, max_tick_gap_s=.07, corridor_check_s=.001,
                      max_corridor_check_s=.02, checked_pose_age_s=.03,
                      tf_edge_ages_s={'map->odom':.03, 'odom->base_link':.02,
                                      'base_link->base_footprint':.03})
        text = 'gate=forwarding Move requests; '+('x'*2300)
        text += TIMING_STATUS_MARKER+json.dumps(timing)
        history = ControlHistory()
        history.status('control', text, 10.)
        self.assertEqual(history.snapshot(10.1)['control_timing']['details'], timing)
        self.assertFalse(history.snapshot(14.)['control_timing']['fresh'])
        event = status_event('control', text)
        self.assertEqual(event['control_timing']['details'], timing)
        recorder = FlightRecorder()
        recorder.observe('control', event, 10.)
        self.assertEqual(recorder.oversize_events, 0)
        self.assertEqual(recorder.events[-1][0]['data']['control_timing']['details'], timing)

    def test_live_ground_counts_persist_and_expire_without_claiming_free_space(self):
        history = ControlHistory()
        report = dict(state='publishing_current_obstacles',ground_state='current_scan_local_surfaces',
            measured_ground_cells=42,unsupported_points=71,front_obstacle_points=5,
            ground_return_points=980,ground_processing_s=.031,front_unknown_points=2,
            measured_ground_z_at_body=None,localization_valid=True)
        history.status('obstacle_status',json.dumps(report),10.)
        fresh = history.snapshot(10.1)['ground_obstacles']
        self.assertTrue(fresh['fresh'])
        self.assertEqual(fresh['details'],report)
        self.assertFalse(history.executing)
        self.assertFalse(history.snapshot(13.1)['ground_obstacles']['fresh'])
        history.status('obstacle_status','broken JSON',14.)
        failed = history.snapshot(14.)['ground_obstacles']
        self.assertFalse(failed['parsed'])
        self.assertNotIn('details',failed)

    def test_guard_tail_extracted_before_long_control_text_is_truncated(self):
        guard = dict(rejected_checks_by_reason={'corridor_current_footprint_outside':473},
            last_rejection_age_s=.2,last_rejection=dict(reason='corridor_current_footprint_outside',
                pose=[-6.3,-4.2,-2.6],pose_age_s=.06,command=[.3,0.,0.],
                outside_cell_examples=[[12,13],[14,15]],sample_time_s=0.))
        text = 'gate=waiting for fresh /cmd_vel; '+('x'*2300)+GUARD_STATUS_MARKER+json.dumps(guard)
        text += '; sensor_clock={"state":"host_stamped_inputs"}'
        history = ControlHistory()
        history.status('control',text,5.)
        summary = history.snapshot(5.1)
        self.assertEqual(summary['corridor_guard']['details'],guard)
        self.assertNotIn('corridor_diagnostics',summary['latest']['control']['text'])
        event = status_event('control',text)
        self.assertEqual(event['corridor_guard']['details'],guard)
        recorder = FlightRecorder()
        recorder.observe('control',event,5.)
        self.assertEqual(recorder.oversize_events,0)
        self.assertEqual(recorder.events[-1][0]['data']['corridor_guard']['details'],guard)

    def test_invalid_and_oversized_payloads_are_bounded_without_fake_ground_values(self):
        for value in ('[]','{"front_obstacle_points":NaN}','{"ground_processing_s":1e999}',
                      '{"value":"'+'x'*3000+'"}'):
            with self.subTest(value=value[:30]):
                self.assertFalse(structured_status(value)['parsed'])
        self.assertIsNone(structured_status('gate=received zero /cmd_vel',GUARD_STATUS_MARKER))
        nested = {'outside_cell_examples':[[i,i] for i in range(40)]}
        bounded = structured_status(json.dumps(nested))
        self.assertEqual(len(bounded['details']['outside_cell_examples']),8)
        recorder = FlightRecorder()
        recorder.observe('obstacle_status',status_event('obstacle_status',json.dumps(nested)),1.)
        self.assertEqual(recorder.coverage_snapshot(1.)['sources']['obstacle_status']['messages'],1)


if __name__ == '__main__':
    unittest.main()
