"""A recorded start must not collide solely through Nav2 edge rasterization."""
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT/'navigation', ROOT/'noetic', ROOT/'navigation/original_go2/go2_3d'):
    sys.path.insert(0, str(path))
import prepare_go2_map as maps
from corridor_boundary import (PADDED_FOOTPRINT, polygon_cells,
                               recorded_footprint_cells, export_boundary)
from grid_io import create_pgm, read_pgm


def nav2_edge(a, b):
    """Independent scalar oracle for Humble's inclusive LineIterator."""
    x, y = map(int, a)
    dx, dy = map(int, np.abs(b-a))
    sx, sy = (1 if b[0] >= a[0] else -1), (1 if b[1] >= a[1] else -1)
    if dx >= dy:
        denominator, numerator, increment = dx, dx//2, dy
        conditional, every = (0, sy), (sx, 0)
    else:
        denominator, numerator, increment = dy, dy//2, dx
        conditional, every = (sx, 0), (0, sy)
    result = set()
    for _ in range(max(dx, dy)+1):
        result.add((x, y))
        numerator += increment
        if numerator >= denominator:
            numerator -= denominator
            x += conditional[0]
            y += conditional[1]
        x += every[0]
        y += every[1]
    return result


def nav2_edges(vertices, resolution, origin=(0., 0.)):
    indices = np.floor((vertices-np.asarray(origin))/resolution).astype(np.int64)
    cells = set()
    for a, b in zip(indices, np.roll(indices, -1, axis=0)):
        cells |= nav2_edge(a, b) | nav2_edge(b, a)
    return cells


class RecordedBodyRasterTests(unittest.TestCase):
    def test_exact_grid_edge_is_not_an_obstacle_at_the_recorded_pose(self):
        vertices = PADDED_FOOTPRINT + [1.09, 1.02]
        interior = set(map(tuple, polygon_cells(vertices, .05)))
        edges = nav2_edges(vertices, .05)
        self.assertTrue(edges-interior)  # Reproduces the old all-trajectories collision.
        result = set(map(tuple, recorded_footprint_cells(vertices, .05)))
        self.assertEqual(result, interior | edges)
        self.assertIn((30, 25), result)

    def test_rotated_and_negative_origin_use_only_observed_body_raster(self):
        for yaw, origin in [(0., [-2., -3.]), (.73, [-3., -4.]), (-1.2, [0., 0.])]:
            c, s = math.cos(yaw), math.sin(yaw)
            vertices = PADDED_FOOTPRINT @ np.array([[c, s], [-s, c]]) + [-.91, -.77]
            interior = set(map(tuple, polygon_cells(vertices, .05, origin)))
            result = set(map(tuple, recorded_footprint_cells(vertices, .05, origin)))
            self.assertEqual(result, interior | nav2_edges(vertices, .05, origin))

    def test_two_named_map_exports_keep_recorded_edges_clear_with_bounded_clearance(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, center, yaw in [('raster_positive', [1.09, 1.02], 0.),
                                      ('raster_negative_turn', [-1.09, -.77], .73)]:
                with self.subTest(map=name):
                    directory = Path(tmp)/name
                    directory.mkdir()
                    c, s = math.cos(yaw), math.sin(yaw)
                    pose = np.eye(4)
                    pose[:2, :2] = [[c, -s], [s, c]]
                    pose[:3, 3] = [*center, .37]
                    event = dict(stamp_ns=1, anchor_stamp_ns=1, body_pose=pose.tolist())
                    survey = dict(poses=[event], paths=[[event]])
                    body = maps.recorded_body_cells({1: pose}, [(1, 1)], survey,
                                                    np.eye(4), np.eye(4), .05)
                    vertices = PADDED_FOOTPRINT @ pose[:2, :2].T + center
                    interior = set(map(tuple, polygon_cells(vertices, .05)))
                    self.assertEqual(body, interior | nav2_edges(vertices, .05))
                    cells = np.asarray(list(body))
                    lower, upper = cells.min(axis=0)-3, cells.max(axis=0)+3
                    width, height = upper-lower+1
                    image = create_pgm(directory/'nav.pgm', int(width), int(height), fill=0)
                    image.flush(); image._mmap.close()
                    nav = dict(image='nav.pgm', resolution=.05, origin=[*(lower*.05), 0.],
                               mode='trinary', negate=0, occupied_thresh=.65, free_thresh=.25)
                    nav['origin'] = list(map(float, nav['origin']))
                    (directory/'nav.yaml').write_text(yaml.safe_dump(nav))
                    export_boundary(directory, body, body_cells=body)
                    nav=yaml.safe_load((directory/'nav.yaml').read_text())
                    lower=np.rint(np.asarray(nav['origin'][:2])/.05).astype(int)
                    mask = read_pgm(directory/'corridor_core.pgm')
                    grid = read_pgm(directory/'nav.pgm')
                    try:
                        height,width=mask.shape
                        allowed = set(map(tuple, np.column_stack(np.nonzero(mask[::-1] < 100))[:, ::-1]+lower))
                        self.assertTrue(body < allowed)
                        # Body recording stays exact; only the exported
                        # permission gains the explicitly authorized 15cm.
                        for extra in allowed-body:
                            distance = np.linalg.norm(cells-np.asarray(extra),axis=1).min()*.05
                            self.assertLessEqual(distance,.15+1e-9)
                        for x, y in nav2_edges(vertices, .05, lower*.05):
                            self.assertLess(mask[int(height)-1-y, x], 100)
                            self.assertEqual(grid[int(height)-1-y, x], 254)
                    finally:
                        mask._mmap.close(); grid._mmap.close()

    def test_recorded_raster_change_invalidates_geometry_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            version = Path(tmp)
            before = maps.cache_key(version, [], geometry_only=True)
            original = maps.inspect.getsource
            def changed(function):
                value = original(function)
                return value+'\n# changed recorded raster\n' if function is maps.recorded_footprint_cells else value
            with patch.object(maps.inspect, 'getsource', changed):
                self.assertNotEqual(before, maps.cache_key(version, [], geometry_only=True))


if __name__ == '__main__':
    unittest.main()
