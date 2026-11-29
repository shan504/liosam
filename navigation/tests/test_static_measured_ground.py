"""Recorded farm grades use the same measured ground as live navigation."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'navigation'))
sys.path.insert(0, str(ROOT / 'noetic'))
from prepare_go2_map import accumulate_voxels, prepare, voxel_ground
# These existing tests isolate geometry/terrain conversion, not navigation authority.
from functools import partial
prepare = partial(prepare, require_corridor=False)
from prepare_map import apply, point_array, rigid
from terrain import GroundWithRoadReference, TerrainModel, load_terrain
from live_ground import ground_candidates, grounded_components
from test_surveyed_corridor_map import (digest_tree, grid_labels, make_recording,
                                       pose_values, save_recording)


def voxel_db(db):
    db.execute('CREATE TABLE voxels (x INTEGER,y INTEGER,z INTEGER,sx REAL,sy REAL,'
               'sz REAL,si REAL,hits INTEGER,ni INTEGER, PRIMARY KEY(x,y,z)) WITHOUT ROWID')


def long_graded_recording(root, name, grade, tilted):
    record = make_recording(root, name, tilted=tilted)
    xy = (np.indices((430, 40)).reshape(2, -1).T + .25) * .1 - [1., 2.]
    ground = np.column_stack((xy, grade * np.maximum(xy[:, 0], 0.)))
    blocks = []
    # These are actual objects outside the manually surveyed 1m strip.
    for x, y, height in [(20., 1., .65), (30., -.95, .15)]:
        cells = (np.indices((8, 8)).reshape(2, -1).T + .5) * .04 + [x, y]
        blocks.append(np.column_stack((cells, grade * cells[:, 0] + height)))
    road = np.vstack((ground, *blocks, [[39., 1.5, 9.]]))
    source_xyz = apply(apply(road, record['lane']), record['saved_from_map'])
    values = np.column_stack((source_xyz, np.arange(len(road), dtype=float)))
    with sqlite3.connect(record['database']) as db:
        for table in ('poses', 'scans', 'corridor_events'):
            db.execute('DELETE FROM ' + table)
        for index in range(81):
            x, stamp = index * .5, (index + 1) * 1_000_000_000
            body = record['saved_from_map'] @ record['lane'] @ rigid(
                [x, 0., .37 + grade*x], [0., 0., 0., 1.])
            lidar = body @ record['mount']
            db.execute('INSERT INTO poses VALUES (?,?)', (stamp, json.dumps(pose_values(lidar))))
            selected = values[np.abs(road[:, 0] - x) <= 2.5]
            local = np.column_stack((apply(selected, np.linalg.inv(lidar)), selected[:, 3])).astype('<f4')
            for step in range(5):
                db.execute('INSERT INTO scans VALUES (?,?,?)',
                           (stamp + step * 200_000_000, stamp, local.tobytes()))
            if index in (0, 80):
                db.execute('INSERT INTO corridor_events VALUES (?,?,?)',
                           (stamp, stamp, json.dumps(np.linalg.inv(record['mount']).tolist())))
    return record, road


class StaticMeasuredGround(unittest.TestCase):
    def test_sorted_voxel_stream_preserves_cells_across_tiny_batches_and_negative_boundaries(self):
        xy = (np.indices((200, 80)).reshape(2, -1).T + .5) * .04 - [4., 1.6]
        floor = np.column_stack((xy, .06 * xy[:, 0]))
        body_foot = np.array([[-3., 0., -.18], [0., 0., 0.], [3., 0., .18]])
        points = np.column_stack((floor, np.ones(len(floor))))
        candidates, parameters = ground_candidates(floor)
        expected = grounded_components(candidates, body_foot, parameters)
        with sqlite3.connect(':memory:') as db:
            voxel_db(db)
            accumulate_voxels(db, points, .02)
            actual = voxel_ground(db, body_foot, .02, block_size=37)
        np.testing.assert_array_equal(actual.cells, expected.cells)
        np.testing.assert_allclose(actual.planes, expected.planes, atol=1e-10)
        self.assertFalse(actual.statistics['secondary_point_statistics_database'])

    def test_two_named_long_grades_filter_measured_ground_beyond_corridor_without_flattening(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, grade, tilted in [('orchard_ascent', .025, False),
                                        ('orchard_descent', -.025, True)]:
                with self.subTest(map=name):
                    record, points = long_graded_recording(root, name, grade, tilted)
                    manifest = save_recording(record)
                    version = record['version']
                    archive_before = digest_tree(version)
                    with patch('terrain._accumulate', side_effect=AssertionError('no second raw-return SQL pass')):
                        result = prepare(version, root/'cache')
                    metadata = yaml.safe_load((result/'metadata.yaml').read_text())
                    terrain = load_terrain(result, metadata)
                    self.assertIsInstance(terrain, GroundWithRoadReference)
                    # Formerly unsupported ground outside the white strip,
                    # >30m after start and >0.75m above/below the initial plane.
                    road = np.array([[30.025, 1.225, grade*30.025],
                                     [35.025, -1.575, grade*35.025]])
                    mapped = apply(road, record['lane'])
                    heights, measured = terrain.measured.height_at(mapped[:, :2])
                    np.testing.assert_array_equal(measured, True)
                    np.testing.assert_allclose(heights, road[:, 2], atol=.012)
                    np.testing.assert_array_equal(grid_labels(result, mapped[:, :2]), 254)
                    # Trees/objects remain obstacles on either grade.
                    objects = np.array([[20.14, 1.14, grade*20.14+.65],
                                        [30.14, -.81, grade*30.14+.15]])
                    object_xy = apply(objects, record['lane'])[:, :2]
                    np.testing.assert_array_equal(grid_labels(result, object_xy), 0)
                    # Explicit road continuity is still applied independently.
                    lane = apply(np.array([[12.025, .025, 0.], [31.025, .025, 0.]]), record['lane'])
                    np.testing.assert_array_equal(grid_labels(result, lane[:, :2]), 254)
                    prior = point_array(result/'map.pcd')
                    self.assertGreater(float(prior[:, 2].max()), 8.99)
                    self.assertGreater(np.ptp(prior[:, 2]), 8.9)
                    self.assertEqual(metadata['pc_geometry'], 'full_registered_returns')
                    self.assertEqual(metadata['terrain_model']['source'], 'existing_localization_voxels')
                    self.assertEqual(digest_tree(version), archive_before)
                    before = digest_tree(result)
                    self.assertEqual(prepare(version, root/'cache'), result)
                    self.assertEqual(digest_tree(result), before)

    def test_measured_primary_and_explicit_road_fallback_roundtrip_and_validation(self):
        measured = TerrainModel([[0, 0]], [[0., 0., .3]])
        road = TerrainModel([[0, 0], [8, 0]], [[0., 0., 0.], [0., 0., .4]],
                            parameters={'resolution': .05},
                            statistics={'evidence': 'operator_trajectory_reference'})
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            meta = {'terrain_model': measured.save(directory/'terrain.npz'),
                    'road_reference_model': road.save(directory/'road.npz')}
            combined = load_terrain(directory, meta)
            z, supported = combined.height_at([[.025, .025], [.425, .025], [.8, .025]])
            np.testing.assert_array_equal(supported, [True, True, False])
            np.testing.assert_allclose(z[:2], [.3, .4])
            self.assertFalse(combined.statistics['road_reference_is_measured'])
            legacy = load_terrain(directory, {'terrain_model': meta['terrain_model']})
            self.assertIsInstance(legacy, TerrainModel)
            bad = dict(meta, road_reference_model=dict(meta['road_reference_model'], file='../road.npz'))
            with self.assertRaises(ValueError):
                load_terrain(directory, bad)
            with self.assertRaises(ValueError):
                load_terrain(directory, {'road_reference_model': meta['road_reference_model']})
            with self.assertRaises(ValueError):
                GroundWithRoadReference(measured, measured)

    def test_no_ground_support_is_not_invented_when_a_recorded_corridor_exists(self):
        xy = (np.indices((30, 30)).reshape(2, -1).T + .5) * .05 - .75
        points = np.column_stack((xy, np.full(len(xy), 1.), np.ones(len(xy))))
        with sqlite3.connect(':memory:') as db:
            voxel_db(db)
            accumulate_voxels(db, points, .02)
            with self.assertRaisesRegex(ValueError, 'No measured local ground'):
                voxel_ground(db, np.array([[0., 0., 0.]]), .02)
            measured = voxel_ground(db, np.array([[0., 0., 0.]]), .02, allow_unobserved=True)
        self.assertEqual(len(measured.cells), 0)
        self.assertEqual(measured.statistics['evidence'], 'no_supported_measured_ground')
        self.assertFalse(measured.height_at([[0., 0.], [1., 1.]])[1].any())


if __name__ == '__main__':
    unittest.main()
