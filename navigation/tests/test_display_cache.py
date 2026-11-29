"""Full-map visualization cache is reusable and independent of ROS/map names."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

GO2 = Path(__file__).resolve().parents[1]/'original_go2/go2_3d'
sys.path.insert(0, str(GO2))
import display_cache
import display_cloud


def bundle(directory, floor):
    directory.mkdir()
    points = np.array([[.001, 0, floor], [.001,0,floor+.2], [.005,0,floor+.2],
                       [600.,-400.,floor+40.], [-600.,400.,floor+.4]], dtype='<f4')
    path = directory/'map.pcd'
    path.write_bytes(b'PCD source fixture\n'+points.tobytes())
    (directory/'metadata.yaml').write_text(json.dumps(
        dict(frame_id='map', ground_model=dict(plane=[0.,0.,1.,-floor]))))
    return points


class DisplayCache(unittest.TestCase):
    def test_two_map_origins_cache_hit_and_unchanged_source_geometry(self):
        with tempfile.TemporaryDirectory() as temporary:
            for name, floor in [('field_ground', 0.), ('yard_body_origin', -.327)]:
                with self.subTest(map=name):
                    directory = Path(temporary)/name
                    points = bundle(directory, floor)
                    source = (directory/'map.pcd').read_bytes()
                    original = points.copy()
                    report = display_cache.prepare_display_assets(points, directory)
                    self.assertFalse(report['cached'])
                    self.assertEqual(report['voxel'], .1)
                    preview = display_cache.load_display_assets(directory)
                    np.testing.assert_array_equal(preview, points[[1,3,4]])
                    self.assertFalse(preview.flags.writeable)
                    # A cache hit must not parse/classify the nine-million-point
                    # source or change its bounds, density, or height model.
                    with patch.object(display_cloud, 'static_display_mask', side_effect=AssertionError('reclassified')):
                        repeated = display_cache.prepare_display_assets(None, directory)
                    self.assertTrue(repeated['cached'])
                    self.assertEqual(repeated['points'], 3)
                    self.assertEqual((directory/'map.pcd').read_bytes(), source)
                    np.testing.assert_array_equal(points, original)

    def test_metadata_source_and_asset_changes_invalidate_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)/'selected'
            points = bundle(directory, 0.)
            display_cache.prepare_display_assets(points, directory)
            metadata = directory/'metadata.yaml'
            metadata.write_text(metadata.read_text()+'\n')
            self.assertIsNone(display_cache.load_display_assets(directory))
            self.assertFalse(display_cache.prepare_display_assets(points, directory)['cached'])
            pcd = directory/'map.pcd'
            pcd.write_bytes(pcd.read_bytes()+b'changed')
            self.assertIsNone(display_cache.load_display_assets(directory))
            display_cache.prepare_display_assets(points, directory)
            array = directory/'runtime_assets/display_preview.npy'
            array.write_bytes(array.read_bytes()[:-1])
            self.assertIsNone(display_cache.load_display_assets(directory))
            self.assertFalse(display_cache.prepare_display_assets(points, directory)['cached'])

    def test_voxel_points_are_measured_have_no_extent_or_height_cap(self):
        points = np.array([[.001,0,.2],[.002,0,.2],[0.,0.,500.],
                           [-20000.,0,.2],[20000.,0,.2],[-.001,0,.2]], dtype='<f4')
        result = display_cache.voxel_representatives(points)
        np.testing.assert_array_equal(result, points[[0,2,3,4,5]])
        self.assertEqual(display_cache.voxel_representatives(np.empty((0,3))).shape, (0,3))
        with self.assertRaises(ValueError):
            display_cache.voxel_representatives([[0,0,np.nan]])

    def test_cached_runtime_publishes_without_full_map_dds_or_filtering(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)/'any_selected_map'
            points = bundle(directory, 0.)
            display_cache.prepare_display_assets(points, directory)

            class Publisher:
                def __init__(self):
                    self.messages = []
                def publish(self, value):
                    self.messages.append(value)

            class Node:
                def __init__(self, name):
                    self.subscriptions, self.publishers, self.timers = {}, {}, []
                def declare_parameter(self, *args):
                    pass
                def get_parameter(self, name):
                    return NS(value=str(directory))
                def create_publisher(self, kind, topic, qos):
                    publisher = self.publishers[topic] = Publisher()
                    return publisher
                def create_subscription(self, kind, topic, callback, qos):
                    self.subscriptions[topic] = callback
                def create_timer(self, period, callback):
                    self.timers.append(callback)
                def get_clock(self):
                    return NS(now=lambda: NS(nanoseconds=10**9, to_msg=lambda: NS(sec=1,nanosec=0)))
                def get_logger(self):
                    return NS(info=lambda *a,**k:None, warning=lambda *a,**k:None)
                def destroy_node(self):
                    pass

            def spin(node):
                self.assertNotIn('/map_cloud', node.subscriptions)
                self.assertIn(display_cloud.OBSTACLE_TOPIC, node.subscriptions)
                for _ in range(3):
                    node.timers[0]()
                messages = node.publishers[display_cloud.MAP_TOPIC].messages
                self.assertEqual(len(messages), 1)
                self.assertEqual(messages[0].header.frame_id, 'map')
                np.testing.assert_array_equal(messages[0].points, points[[1,3,4]])

            modules = {name:ModuleType(name) for name in
                       ('rclpy','rclpy.node','rclpy.qos','rclpy.time','sensor_msgs','sensor_msgs.msg',
                        'std_msgs','std_msgs.msg','nav_msgs','nav_msgs.msg','tf2_ros','ros_cloud')}
            modules['rclpy'].init = lambda:None
            modules['rclpy'].shutdown = lambda:None
            modules['rclpy'].ok = lambda:True
            modules['rclpy'].spin = spin
            modules['rclpy.node'].Node = Node
            modules['rclpy.time'].Time = NS()
            modules['rclpy.qos'].QoSProfile = lambda **kwargs:NS(**kwargs)
            modules['rclpy.qos'].ReliabilityPolicy = NS(RELIABLE=1)
            modules['rclpy.qos'].DurabilityPolicy = NS(TRANSIENT_LOCAL=1)
            modules['rclpy.qos'].qos_profile_sensor_data = NS()
            modules['sensor_msgs.msg'].PointCloud2 = NS
            modules['nav_msgs.msg'].OccupancyGrid = NS
            modules['std_msgs.msg'].Bool = NS
            modules['std_msgs.msg'].Header = NS
            modules['tf2_ros'].Buffer = NS
            modules['tf2_ros'].TransformListener = lambda *a:None
            modules['tf2_ros'].TransformException = RuntimeError
            modules['ros_cloud'].xyz_message = lambda header,points:NS(header=copy.deepcopy(header), points=points.copy())
            with patch.dict(sys.modules, modules), patch.object(display_cloud, 'display_points', side_effect=AssertionError('full map classified')):
                display_cloud.main()


if __name__ == '__main__':
    unittest.main()
