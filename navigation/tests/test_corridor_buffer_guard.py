"""Exported 1 m road buffer reaches every footprint gate, without ROS motion."""
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
GO2 = ROOT / 'navigation/original_go2/go2_3d'
for directory in (ROOT / 'navigation', ROOT / 'noetic', GO2):
    sys.path.insert(0, str(directory))

from corridor_boundary import BoundaryGrid, INFO_TOPIC, MASK_TOPIC, export_boundary, validate_boundary
from corridor_motion_guard import MotionCorridorGuard, load_footprint
from grid_io import create_pgm, read_pgm
from prepare_go2_map import prepare
from prepare_map import apply, point_array
from test_nav2_terrain_height import generated_config
from test_surveyed_corridor_map import make_recording, save_recording, digest_tree


def read_bundle(directory):
    """Use the map-server lower-left raster orientation and production consumer."""
    nav = yaml.safe_load((directory / 'nav.yaml').read_text())
    images = []
    for filename in ('corridor_keepout.pgm', nav['image']):
        mapped = read_pgm(directory / filename)
        try:
            images.append(np.array(mapped[::-1]))
        finally:
            mapped._mmap.close()
    mask, static = images
    height, width = mask.shape
    message = NS(header=NS(frame_id='map'), data=mask.ravel().tolist(), info=NS(
        width=width, height=height, resolution=nav['resolution'], origin=NS(
            position=NS(x=nav['origin'][0], y=nav['origin'][1], z=0.),
            orientation=NS(x=0., y=0., z=0., w=1.))))
    return BoundaryGrid.from_message(message), static


def exported_strip(directory, offset=(0., 0.), corner=False):
    """A canonical 1 m surveyed strip, never an already-expanded test mask."""
    directory.mkdir()
    resolution = .05
    shift = np.rint(np.asarray(offset) / resolution).astype(int)
    lower = shift + [0, -10]
    height, width = (140, 120) if corner else (40, 120)
    image = create_pgm(directory / 'nav.pgm', width, height, fill=0)
    image.flush()
    image._mmap.close()
    nav = dict(image='nav.pgm', resolution=resolution, origin=[*(lower * resolution), 0.],
               mode='trinary', negate=0, occupied_thresh=.65, free_thresh=.25)
    # Convert NumPy scalars before YAML serialization.
    nav['origin'] = list(map(float, nav['origin']))
    (directory / 'nav.yaml').write_text(yaml.safe_dump(nav))
    cells = {(int(x + shift[0]), int(y + shift[1]))
             for x in range(120) for y in range(-10, 10)}
    if corner:
        cells.update((int(x + shift[0]), int(y + shift[1]))
                     for x in range(100, 120) for y in range(10, 120))
    descriptor = export_boundary(directory, cells)
    validate_boundary(directory, {'corridor_boundary': descriptor})
    return read_bundle(directory)


def motion_guard(grid, footprint):
    guard = MotionCorridorGuard(footprint)
    guard.grid = grid
    guard.accept_info(NS(type=0, base=0., multiplier=1., filter_mask_topic=MASK_TOPIC))
    return guard


class ExportedBufferGuard(unittest.TestCase):
    def test_same_permission_reaches_generated_costmaps_and_swept_motion_at_two_origins(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, _ = generated_config(root / 'config')
            footprint = load_footprint(root / 'config/nav2_3d.yaml')
            for name in ('global_costmap', 'local_costmap'):
                parameters = config[name][name]['ros__parameters']
                self.assertEqual(parameters['global_frame'], 'map')
                self.assertIn('corridor_keepout', parameters['filters'])
                self.assertEqual(parameters['corridor_keepout']['filter_info_topic'], INFO_TOPIC)
                self.assertTrue(parameters['obstacle_layer']['scan']['marking'])
            for name, offset in [('buffer_origin', (0., 0.)),
                                 ('buffer_shifted', (20., -8.))]:
                with self.subTest(map=name):
                    grid, static = exported_strip(root / name, offset)
                    np.testing.assert_array_equal(static, np.where(grid.allowed, 254, 0))
                    guard = motion_guard(grid, footprint)
                    # The original strip ends at y=.5. The entire body at .75
                    # crosses that old boundary, but stays in the new buffer.
                    x, y = np.asarray(offset) + [3., .75]
                    self.assertTrue(grid.footprint_allowed(x, y, 0., footprint))
                    self.assertTrue(guard.check((x, y, 0.), (.3, 0., 0.), .05))
                    self.assertTrue(guard.check((x, y, 0.), (.3, 0., .08), .05))
                    # A body extending past the outer 1 m buffer still stops.
                    self.assertFalse(guard.check((x, offset[1] + 1.4, 0.), (.3, 0., 0.), .05))
                    self.assertEqual(guard.reason, 'corridor_current_footprint_outside')
                    # Current pose fits, but a forward-facing swept footprint
                    # must not cross the hard boundary during the next .6 s.
                    pose = (x, offset[1] + .98, math.pi / 2)
                    self.assertTrue(grid.footprint_allowed(*pose, footprint))
                    self.assertFalse(guard.check(pose, (.3, 0., 0.), .05))
                    self.assertEqual(guard.reason, 'corridor_predicted_boundary')
                    self.assertFalse(guard.check((x, y, 0.), (.3, 0., 0.), .7))
                    self.assertEqual(guard.reason, 'corridor_pose_stale')

    def test_buffer_rounds_caps_without_filling_concave_road_bounding_box(self):
        with tempfile.TemporaryDirectory() as temporary:
            for name, offset in [('corner_origin', (0., 0.)),
                                 ('corner_shifted', (-25., 11.))]:
                with self.subTest(map=name):
                    grid, static = exported_strip(Path(temporary) / name, offset, corner=True)
                    # Axis cap within .8 m is permitted; diagonal .8+.8 is
                    # outside a 1 m Euclidean buffer. The large L-shaped road
                    # must not free its unsurveyed central bounding-box area.
                    probes = np.asarray(offset) + [[-.8, -.475], [-.8, -1.3], [2., 3.]]
                    np.testing.assert_array_equal(grid.contains(probes), [True, False, False])
                    np.testing.assert_array_equal(static[~grid.allowed], 0)
                    self.assertLess(grid.origin[0], offset[0])
                    self.assertLess(grid.origin[1], offset[1] - .5)

    def test_raw_and_aligned_archives_keep_geometry_and_share_buffer_policy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            origins = []
            for name, tilted in [('buffer_saved_aligned', False), ('buffer_saved_raw', True)]:
                with self.subTest(map=name):
                    record = make_recording(root, name, tilted=tilted)
                    save_recording(record)
                    original = digest_tree(record['version'])
                    directory = prepare(record['version'], root / 'cache')
                    grid, static = read_bundle(directory)
                    origins.append(tuple(grid.origin))
                    # The map-owned lane transform differs in yaw for these
                    # raw tilted and aligned archives. Apply it exactly once.
                    point = apply(np.array([[2., .8, 0.]]), record['lane'])[0]
                    yaw = math.atan2(record['lane'][1, 0], record['lane'][0, 0])
                    guard = motion_guard(grid, np.array([[-.41, -.23], [-.41, .23],
                                                        [.41, .23], [.41, -.23]]))
                    self.assertTrue(guard.check((*point[:2], yaw), (.3, 0., 0.), .05))
                    outside = apply(np.array([[2., 1.8, 0.]]), record['lane'])[0]
                    self.assertFalse(grid.contains([outside[:2]])[0])
                    np.testing.assert_array_equal(static, np.where(grid.allowed, 254, 0))
                    # Buffer permissions affect only the derived navigation
                    # map. Tall original GICP geometry and saved files remain.
                    cloud = apply(point_array(directory / 'map.pcd'), np.linalg.inv(record['lane']))
                    self.assertTrue(np.any(cloud[:, 2] > 14.))
                    self.assertEqual(prepare(record['version'], root / 'cache'), directory)
                    self.assertEqual(digest_tree(record['version']), original)
            self.assertNotEqual(origins[0], origins[1])


if __name__ == '__main__':
    unittest.main()
