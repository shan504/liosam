"""Continuous live/save clearance from measured pauses and turns, without ROS."""
import copy
import json
import math
from pathlib import Path
import sqlite3
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'noetic'))
sys.path.insert(0, str(ROOT/'navigation'))
from corridor_export import snapshot_document, SourceFrameCorridor
from prepare_map import rigid, quaternion
from surveyed_corridor import POLICY, CorridorIndex, index_from_document


def body(x, y=0., yaw=0.):
    return rigid([x, y, .37], [0., 0., math.sin(yaw/2), math.cos(yaw/2)])


def create_snapshot(route, *, frame='odom', source_from_ground=None, confirmations=None):
    """Each tuple is (seconds, measured body pose); scans continue at 5 Hz."""
    source_from_ground = np.eye(4) if source_from_ground is None else source_from_ground
    physical = dict(parent='base_link', child='livox_frame', xyz=[.215, 0., .25],
                    xyzw=[0., math.sin(math.pi/12), 0., math.cos(math.pi/12)])
    mount = rigid(physical['xyz'], physical['xyzw'])
    db = sqlite3.connect(':memory:')
    db.executescript('CREATE TABLE scans(stamp INTEGER PRIMARY KEY,anchor INTEGER,points BLOB);'
                    'CREATE TABLE poses(stamp INTEGER PRIMARY KEY,pose TEXT);'
                    'CREATE TABLE corridor_events(stamp INTEGER PRIMARY KEY,anchor INTEGER,body_relative TEXT);'
                    'CREATE TABLE meta(name TEXT PRIMARY KEY,value TEXT);')
    db.execute("INSERT INTO meta VALUES('surveyed_corridor',?)",
               (json.dumps(dict(enabled=True, policy=POLICY, mount=physical)),))
    db.execute("INSERT INTO meta VALUES('frame',?)", (frame,))
    poses, bodies = {}, {}
    for second, matrix in route:
        stamp = int(second*1_000_000_000)
        bodies[stamp] = source_from_ground @ matrix
        lidar = bodies[stamp] @ mount
        poses[stamp] = [*lidar[:3, 3], *quaternion(lidar[:3, :3])]
        db.execute('INSERT INTO poses VALUES(?,?)', (stamp, json.dumps(poses[stamp])))
    keys = sorted(poses)
    # The exact byte payload is deliberately nontrivial; metadata processing
    # must not decode, discard or alter measured XYZ/intensity.
    raw = np.array([[.4, .1, .01, 7.], [.4, -.1, 4., 19.]], dtype='<f4').tobytes()
    scan_stamps = sorted(set(range(keys[0], keys[-1]+1, 200_000_000)) | set(keys))
    for stamp in scan_stamps:
        anchor = max(key for key in keys if key <= stamp)
        db.execute('INSERT INTO scans VALUES(?,?,?)', (stamp, anchor, raw))
    confirmations = (keys[0], keys[-1]) if confirmations is None else confirmations
    for stamp in confirmations:
        db.execute('INSERT INTO corridor_events VALUES(?,?,?)',
                   (stamp, stamp, json.dumps(np.linalg.inv(mount).tolist())))
    db.commit()
    return db, poses, np.linalg.inv(source_from_ground), mount


class PauseTurnCorridor(unittest.TestCase):
    def check_route(self, route, samples):
        for frame, source in [('east_map', np.eye(4)), ('west_map',
                rigid([13., -8., 2.], [0., math.sin(.15), 0., math.cos(.15)]))]:
            with self.subTest(frame=frame):
                db, poses, ground, mount = create_snapshot(route, frame=frame, source_from_ground=source)
                before = db.execute('SELECT stamp,anchor,points FROM scans ORDER BY stamp').fetchall()
                original_poses = copy.deepcopy(poses)
                document = snapshot_document(db, poses, frame, ground, mount)
                self.assertEqual(document['version'], 2)
                self.assertEqual(len(document['paths']), 1)
                self.assertEqual([e['stamp_ns'] for e in document['paths'][0]], sorted(poses))
                index = index_from_document(document, ground)
                samples = np.asarray(samples, dtype=float)
                self.assertTrue(index.contains(samples).all())
                # Exactly the same index is available to source-frame map
                # filtering, irrespective of the selected map's origin/tilt.
                source_points = samples @ source[:3, :3].T + source[:3, 3]
                np.testing.assert_array_equal(SourceFrameCorridor(ground, document).contains(source_points),
                                              np.ones(len(samples), dtype=bool))
                self.assertEqual(poses, original_poses)
                self.assertEqual(db.execute('SELECT stamp,anchor,points FROM scans ORDER BY stamp').fetchall(), before)
                db.close()

    def test_ten_second_pause_then_forward_removes_between_rectangle_returns(self):
        route = [(1., body(0.)), (2., body(.8)), (12., body(.8)), (14., body(2.5))]
        # Discrete forward confirmations leave this middle part uncleared.
        samples = [[x, y, z] for x in np.linspace(.1, 3.4, 35)
                   for y in (-.499, .0, .499) for z in (-2., .2, 9.)]
        self.assertFalse(CorridorIndex([route[0][1], route[-1][1]]).contains([[1.5, 0., 1.]])[0])
        self.check_route(route, samples)

    def test_ninety_and_one_eighty_degree_turns_use_actual_intermediate_headings(self):
        for angle in (math.pi/2, math.pi):
            with self.subTest(angle=angle):
                route = [(1., body(0.)), (2., body(.8))]
                route.extend((3.+i, body(.8, yaw=angle*i/6)) for i in range(7))
                route.append((11., body(.8+1.4*math.cos(angle), 1.4*math.sin(angle), angle)))
                samples = []
                for _, pose in route:
                    # Points at every measured heading include both full-width
                    # edges and all heights, even while no forward event fires.
                    for x in (.01, .5, .99):
                        for y in (-.499, .499):
                            p = pose @ [x, y, 3., 1.]
                            samples.append(p[:3])
                self.check_route(route, samples)

    def test_hairpin_keeps_real_vertices_and_missing_pose_history_is_not_bridged(self):
        route = [(1., body(0.)), (2., body(1.)), (3., body(2.)),
                 (4., body(2., 0., math.pi/2)), (5., body(2., 1., math.pi/2)),
                 (6., body(2., 2., math.pi/2)), (7., body(2., 2., math.pi)),
                 (8., body(1., 2., math.pi)), (9., body(0., 2., math.pi))]
        db, poses, ground, mount = create_snapshot(route)
        complete = snapshot_document(db, poses, 'odom', ground, mount)
        self.assertFalse(index_from_document(complete, ground).contains([[0., 1., 1.]])[0])
        incomplete = {stamp: poses[stamp] for stamp in (min(poses), max(poses))}
        partial = snapshot_document(db, incomplete, 'odom', ground, mount)
        self.assertEqual([len(path) for path in partial['paths']], [1, 1])
        self.assertFalse(index_from_document(partial, ground).contains([[0., 1., 1.]])[0])
        db.close()

    def test_real_scan_outage_and_teleport_remain_disconnected(self):
        for problem in ('outage', 'teleport'):
            with self.subTest(problem=problem):
                end = 30. if problem == 'teleport' else 4.
                db, poses, ground, mount = create_snapshot([(1., body(0.)), (2., body(.5)),
                                                            (8., body(end)), (9., body(end+.5))])
                if problem == 'outage':
                    db.execute('DELETE FROM scans WHERE stamp>2000000000 AND stamp<8000000000')
                document = snapshot_document(db, poses, 'odom', ground, mount)
                self.assertEqual([len(path) for path in document['paths']], [1, 1])
                self.assertFalse(index_from_document(document, ground).contains([[2., 0., 1.]])[0])
                db.close()

    def test_sustained_small_reverse_steps_split_but_bounded_pause_wobble_does_not(self):
        route = [(1., body(0.)), (1.2, body(.2))]
        route.extend((1.4+i*.2, body(.2-.04*(i+1))) for i in range(55))
        route.append((12.6, body(-1.8)))
        db, poses, ground, mount = create_snapshot(route, confirmations=(1_000_000_000,
                                                1_200_000_000, 12_600_000_000))
        document = snapshot_document(db, poses, 'odom', ground, mount)
        self.assertEqual([len(path) for path in document['paths']], [2, 1])
        self.assertFalse(index_from_document(document, ground).contains([[-.4, 0., .5]])[0])
        db.close()
        pause = [(1., body(0.)), (2., body(.8))]
        pause.extend((3.+i, body(.8 if i % 2 else .76)) for i in range(10))
        pause.append((14., body(2.5)))
        self.check_route(pause, [[1.5, -.499, 1.], [1.5, .499, 1.]])

    def test_live_anchor_versions_override_newer_database_loop_correction(self):
        db, poses, ground, mount = create_snapshot([(1., body(0.)), (2., body(.6)), (3., body(1.2))])
        original = snapshot_document(db, poses, 'odom', ground, mount)
        db.execute('UPDATE poses SET pose=?', (json.dumps([100., 100., .62, 0., 0., 0., 1.]),))
        live = snapshot_document(db, poses, 'odom', ground, mount, events=original['poses'])
        self.assertEqual(live, original)
        db.close()

    def test_explicit_live_events_must_match_captured_scan_and_active_anchor(self):
        for problem in ('missing_scan', 'different_anchor', 'different_geometry'):
            with self.subTest(problem=problem):
                db, poses, ground, mount = create_snapshot([(1., body(0.)), (2., body(.6))])
                events = snapshot_document(db, poses, 'odom', ground, mount)['poses']
                if problem == 'missing_scan':
                    db.execute('DELETE FROM scans WHERE stamp=2000000000')
                elif problem == 'different_anchor':
                    db.execute('UPDATE scans SET anchor=1000000000 WHERE stamp=2000000000')
                else:
                    events[-1]['body_pose'][0][3] += 1.
                with self.assertRaises(ValueError):
                    snapshot_document(db, poses, 'odom', ground, mount, events=events)
                db.close()


if __name__ == '__main__':
    unittest.main()
