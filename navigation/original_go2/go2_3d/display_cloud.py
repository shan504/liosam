#!/usr/bin/env python3
"""Ground-free display clouds; never used as GICP or collision inputs."""
import copy
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import yaml

# The launch mounts this source tree at /opt/go2_project and the complete repo
# at /repo. Local tests use the same sibling repository helper.
NAVIGATION = Path(__file__).resolve().parents[2]
if not (NAVIGATION / 'obstacle_view.py').is_file():
    NAVIGATION = Path('/repo/navigation')
sys.path.insert(0, str(NAVIGATION))
from obstacle_view import obstacle_mask
from ground import heights
from terrain import load_terrain
from geometry import pose_matrix, transform_points

NOETIC = NAVIGATION.parent / 'noetic'
sys.path.insert(0, str(NOETIC))
from surveyed_corridor import index_from_document, read_document, rigid_matrix
from costmap_preview import SnapshotRelay, GLOBAL_TOPIC, SOURCE_TOPIC
from grid_io import read_pgm

MAP_TOPIC = '/navigation/display/map_obstacles'
SCAN_TOPIC = '/navigation/display/scan_obstacles'
OBSTACLE_TOPIC = '/navigation/measured_scan_obstacles'


def scan_is_current(stamp_ns, now_ns, valid, valid_received, monotonic_now):
    """Do not present a frozen registration as a current obstacle observation."""
    return (valid and valid_received is not None and
            0. <= monotonic_now - valid_received <= .5 and
            stamp_ns > 0 and -.1e9 <= now_ns - stamp_ns <= 1.e9)


def local_bundle_path(directory, name):
    directory = Path(directory).resolve()
    if (not isinstance(name, str) or not name or Path(name).name != name or
            name in ('.', '..')):
        raise ValueError('Display source must be local to the selected map bundle')
    path = (directory/name).resolve(strict=True)
    if path.parent != directory:
        raise ValueError('Display source must be local to the selected map bundle')
    return path


class DisplayBoundary:
    """Query confirmed road core, including turns/body caps but not shoulders."""
    def __init__(self, pixels, resolution, origin):
        self.pixels = pixels
        self.resolution = resolution
        self.origin = np.asarray(origin, dtype=float)
        self.height, self.width = pixels.shape

    def contains(self, points):
        points = np.asarray(points)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError('Display corridor queries require Nx3 points')
        local = (points[:, :2]-self.origin)/self.resolution
        inside = (np.isfinite(points[:,:3]).all(axis=1) & (local[:,0]>=0) & (local[:,1]>=0) &
                  (local[:,0]<self.width) & (local[:,1]<self.height))
        result = np.zeros(len(points), dtype=bool)
        cells = np.floor(local[inside]).astype(np.int64)
        # PGM rows are top-to-bottom; ROS occupancy rows start at the origin.
        result[inside] = self.pixels[self.height-1-cells[:,1], cells[:,0]] == 0
        return result


def load_display_corridor(directory, metadata):
    """Clear only confirmed road core; a navigable shoulder is still visible.

    Older bundles without a separate shoulder use their original permission
    mask, or their surveyed union if no raster mask was recorded.
    """
    boundary = metadata.get('corridor_boundary')
    if boundary is not None:
        if (boundary.get('frame_id') != 'map' or
                boundary.get('mode') != 'surveyed_corridor_only'):
            raise ValueError('Display corridor mask must describe map-frame surveyed permission')
        core_keys = ('core_mask_yaml', 'core_mask_image', 'core_mask_sha256')
        use_core = any(key in boundary for key in core_keys)
        if use_core and not all(key in boundary for key in core_keys):
            raise ValueError('Display road core descriptor is incomplete')
        prefix = 'core_mask_' if use_core else 'mask_'
        config_path = local_bundle_path(directory, boundary.get(prefix+'yaml'))
        image_path = local_bundle_path(directory, boundary.get(prefix+'image'))
        config = yaml.safe_load(config_path.read_text())
        resolution = config.get('resolution')
        origin = np.asarray(config.get('origin'), dtype=float)
        if (config.get('image') != image_path.name or config.get('mode') != 'raw' or
                config.get('negate') != 0 or origin.shape != (3,) or
                not np.isfinite(origin).all() or origin[2] != 0 or
                not isinstance(resolution, (int,float)) or
                not np.isfinite(resolution) or resolution <= 0):
            raise ValueError('Display corridor mask has invalid grid geometry')
        digest = hashlib.sha256()
        with image_path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != boundary.get(prefix+'sha256'):
            raise ValueError('Display corridor mask does not match selected map metadata')
        pixels = read_pgm(image_path)
        if not np.isin(pixels, [0,100]).all():
            pixels._mmap.close()
            raise ValueError('Display corridor mask must contain raw 0/100 cells')
        return DisplayBoundary(pixels, float(resolution), origin[:2])
    descriptor = metadata.get('surveyed_corridor')
    if descriptor is None:
        return None
    name = descriptor.get('file')
    if (not isinstance(name, str) or not name or Path(name).name != name or
            name in ('.', '..')):
        raise ValueError('Display corridor must be local to the selected map bundle')
    path = local_bundle_path(directory, name)
    document = read_document(path, expected_frame=metadata['source_frame'])
    return index_from_document(document, metadata['map_from_source_map'])


def ground_model(metadata):
    """Require the selected map's physical height model, never guess Z=0."""
    if metadata.get('frame_id', '').lstrip('/') != 'map':
        raise ValueError('Display metadata must describe the selected map frame')
    model = metadata['ground_model']
    plane = np.asarray(model['plane'], dtype=float)
    if (plane.shape != (4,) or not np.isfinite(plane).all() or plane[2] <= 0 or
            not np.isclose(np.linalg.norm(plane[:3]), 1., atol=1e-5)):
        raise ValueError('Display needs a finite, normalized upward saved ground plane')
    return dict(model, plane=plane.tolist())


def xyz_blocks(message, block_size=65536):
    """Parse PointCloud2 in bounded blocks, including row padding/endian fields.

    block_size only bounds temporary arrays. It does not truncate map extents,
    point counts or height. The original message buffer is never modified.
    """
    if type(block_size) is not int or block_size <= 0:
        raise ValueError('Display block size must be a positive integer')
    width, height = int(message.width), int(message.height)
    point_step, row_step = int(message.point_step), int(message.row_step)
    if (min(width, height, point_step, row_step) < 0 or point_step == 0 or
            row_step < width * point_step or len(message.data) != row_step * height):
        raise ValueError('Invalid display PointCloud2 dimensions/data')
    fields = {field.name: field for field in message.fields}
    sizes = {7: ('f4', 4), 8: ('f8', 8)}
    endian = '>' if message.is_bigendian else '<'
    formats, offsets = [], []
    for name in ('x', 'y', 'z'):
        field = fields.get(name)
        if field is None or field.datatype not in sizes or field.count != 1:
            raise ValueError('Display needs scalar FLOAT32/FLOAT64 XYZ fields')
        kind, size = sizes[field.datatype]
        if field.offset < 0 or field.offset + size > point_step:
            raise ValueError('Display XYZ field outside point stride')
        formats.append(endian + kind)
        offsets.append(field.offset)
    dtype = np.dtype(dict(names=['x', 'y', 'z'], formats=formats,
                         offsets=offsets, itemsize=point_step))
    data = np.ndarray((height, width), dtype=dtype, buffer=message.data,
                      strides=(row_step, point_step))
    for row in data:
        for start in range(0, width, block_size):
            chunk = row[start:start + block_size]
            yield np.column_stack([chunk[name] for name in ('x', 'y', 'z')])


def static_display_mask(block, model, terrain=None, corridor=None):
    """One shared classifier for cached previews and legacy full-map display."""
    finite = np.isfinite(block).all(axis=1)
    result = np.zeros(len(block), dtype=bool)
    if terrain is None:
        result[finite] = obstacle_mask(heights(block[finite], model))
    else:
        relative, supported = terrain.evaluate(block[finite])
        # Unsupported terrain is never hidden as if it were known ground.
        # Keep genuine obstacles at every height, plus low/drop returns.
        result[finite] = ~supported | obstacle_mask(relative) | (relative <= -.10)
    if corridor is not None:
        # Only static presentation omits surveyed road returns. Full map
        # geometry and live sensing keep their points.
        result[finite] &= ~corridor.contains(block[finite])
    return result


def display_points(message, model, block_size=65536, terrain=None, corridor=None):
    """Select only display obstacles in map coordinates at all retained heights."""
    if message.header.frame_id.lstrip('/') != 'map':
        raise ValueError('Display input must already be registered in map; refusing to relabel coordinates')

    def selected(block):
        return static_display_mask(block, model, terrain, corridor)

    # Two bounded passes allocate exactly one final XYZ array, rather than a
    # full source XYZ array, full-map mask and multiple retained-cloud copies.
    count = sum(int(np.count_nonzero(selected(block)))
                for block in xyz_blocks(message, block_size))
    output = np.empty((count, 3), dtype='<f4')
    offset = 0
    for block in xyz_blocks(message, block_size):
        kept = block[selected(block)]
        output[offset:offset + len(kept)] = kept
        offset += len(kept)
    return output


def live_display_points(message, map_from_body):
    """Display the Nav2 ground classifier's all-height companion without refiltering."""
    if message.header.frame_id != 'base_link':
        raise ValueError('Live obstacle display requires base_link input')
    matrix = rigid_matrix(map_from_body)
    blocks = [block[np.isfinite(block).all(axis=1)] for block in xyz_blocks(message)]
    points = np.concatenate(blocks) if blocks else np.empty((0, 3), dtype='<f4')
    return transform_points(points, matrix).astype('<f4')


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from nav_msgs.msg import OccupancyGrid
    from std_msgs.msg import Bool, Header
    from tf2_ros import Buffer, TransformListener, TransformException
    from ros_cloud import xyz_message
    from display_cache import load_display_assets

    class DisplayCloud(Node):
        def __init__(self):
            super().__init__('go2_navigation_display')
            self.declare_parameter('map_directory', '/runtime/navigation_map')
            directory = Path(self.get_parameter('map_directory').value)
            metadata = yaml.safe_load((directory / 'metadata.yaml').read_text())
            self.model = ground_model(metadata)
            # Prepared directly from the selected PCD, without transferring a
            # hundred-megabyte /map_cloud through DDS and filtering it twice
            # inside this single-threaded live-scan callback executor.
            cache_error = '显示缓存缺失或已过期'
            try:
                self.preview = load_display_assets(directory)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.preview = None
                cache_error = str(error)
            if self.preview is None:
                self.get_logger().warning(f'导航显示缓存不可用：{cache_error}；兼容模式将接收完整 /map_cloud，'
                                          '准备较慢。请用 navigation/start.sh 重新启动以生成显示缓存。')
            self.terrain = load_terrain(directory, metadata) if self.preview is None else None
            self.corridor = load_display_corridor(directory, metadata) if self.preview is None else None
            retained = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                  durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.map_output = self.create_publisher(PointCloud2, MAP_TOPIC, retained)
            self.scan_output = self.create_publisher(PointCloud2, SCAN_TOPIC, qos_profile_sensor_data)
            self.grid_output = self.create_publisher(OccupancyGrid, GLOBAL_TOPIC, retained)
            self.grid_relay = SnapshotRelay(self.grid_output.publish)
            self.pending_map = self.pending_scan = None
            self.map_published = False
            self.last_scan_stamp = -1
            self.valid, self.valid_received = False, None
            self.scan_header = None
            self.last_clock_ns = None
            self.buffer = Buffer()
            self.listener = TransformListener(self.buffer, self)
            if self.preview is None:
                self.create_subscription(PointCloud2, '/map_cloud', self.receive_map, retained)
            self.create_subscription(PointCloud2, OBSTACLE_TOPIC, self.receive_scan, qos_profile_sensor_data)
            self.create_subscription(Bool, '/localization/valid', self.receive_valid, 1)
            self.create_subscription(OccupancyGrid, SOURCE_TOPIC,
                                     lambda message: self.grid_relay.offer(message, time.monotonic()), retained)
            self.create_timer(.2, self.process)
            if self.preview is None and self.terrain is None:
                self.get_logger().warning('旧地图缓存没有局部地形模型，显示仍使用保存的地面平面；请重新准备导航地图以支持起伏路面。')
            self.get_logger().info('导航显示：静态地图按保存的地形和通行区显示；实时扫描使用 Nav2 同源地面分类的全高度显示点云，按源时间戳变换。')
            self.get_logger().info('Foxglove 已导入的旧布局不会随代码自动更新：请在两个三维面板关闭 /map_cloud，'
                                   '启用 /navigation/display/map_obstacles；保留 /map 和当前扫描。')

        def receive_map(self, message):
            if not self.map_published:
                self.pending_map = message

        def receive_scan(self, message):
            stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
            if stamp > self.last_scan_stamp:
                self.last_scan_stamp = stamp
                self.pending_scan = message  # Newest classified scan only; no growing queue.

        def receive_valid(self, message):
            self.valid, self.valid_received = bool(message.data), time.monotonic()
            if not self.valid:
                self.pending_scan = None
                self.clear_scan()

        def clear_scan(self):
            # This is visualization only: never clear a costmap or claim that
            # the physical space is empty when localization is unavailable.
            if self.scan_header is not None:
                header = copy.deepcopy(self.scan_header)
                header.stamp = self.get_clock().now().to_msg()
                self.scan_output.publish(xyz_message(header, np.empty((0, 3), dtype='<f4')))
                self.scan_header = None

        def publish(self, message, publisher, *, static=False):
            points = display_points(message, self.model, terrain=self.terrain,
                                    corridor=self.corridor if static else None)
            header = copy.deepcopy(message.header)
            header.frame_id = 'map'
            publisher.publish(xyz_message(header, points))
            return len(points)

        def publish_scan(self, message):
            if message.header.frame_id != 'base_link':
                raise ValueError('Live obstacle display requires base_link input')
            transform = self.buffer.lookup_transform('map', 'base_link', Time.from_msg(message.header.stamp))
            t, q = transform.transform.translation, transform.transform.rotation
            matrix = pose_matrix([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
            points = live_display_points(message, matrix)
            header = copy.deepcopy(message.header)
            header.frame_id = 'map'
            self.scan_output.publish(xyz_message(header, points))
            self.scan_header = header

        def process(self):
            self.grid_relay.tick(time.monotonic())
            now_ns = self.get_clock().now().nanoseconds
            if self.last_clock_ns is not None and now_ns < self.last_clock_ns:
                # A replay restart must not retain points from the previous lap.
                self.last_scan_stamp = -1
                self.pending_scan = None
                self.valid, self.valid_received = False, None
                self.clear_scan()
            self.last_clock_ns = now_ns
            if self.preview is not None and not self.map_published:
                header = Header()
                header.frame_id = 'map'
                header.stamp = self.get_clock().now().to_msg()
                count = len(self.preview)
                self.map_output.publish(xyz_message(header, self.preview))
                self.preview = None
                self.map_published = True
                self.get_logger().info(f'已发布缓存三维显示图：{count:,} 点，10cm 显示体素、全范围全高度；定位原始点云保持不变。')
            if self.pending_map is not None and not self.map_published:
                message, self.pending_map = self.pending_map, None
                try:
                    count = self.publish(message, self.map_output, static=True)
                    self.map_published = True
                    self.get_logger().info(f'已发布导航障碍显示图：{count} 点；原始完整地图保留供定位。')
                except (ValueError, TypeError, KeyError, OverflowError) as error:
                    self.get_logger().warning(f'导航地图显示失败：{error}', throttle_duration_sec=5.)
            if self.pending_scan is not None:
                message, self.pending_scan = self.pending_scan, None
                stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
                if not scan_is_current(stamp, self.get_clock().now().nanoseconds,
                                       self.valid, self.valid_received, time.monotonic()):
                    self.clear_scan()
                    return
                try:
                    # An empty result is published too, clearing old obstacles
                    # from the display when the current scan is all ground.
                    self.publish_scan(message)
                except TransformException as error:
                    # Retry the newest still-fresh packet when its exact TF
                    # reaches this subscriber. Never substitute latest TF.
                    self.pending_scan = message
                    self.clear_scan()
                    self.get_logger().warning(f'实时障碍显示等待源时间戳 TF：{error}', throttle_duration_sec=5.)
                except (ValueError, TypeError, KeyError, OverflowError) as error:
                    self.get_logger().warning(f'导航实时显示失败：{error}', throttle_duration_sec=5.)
                    self.clear_scan()
            elif self.scan_header is not None:
                stamp = self.scan_header.stamp.sec * 10**9 + self.scan_header.stamp.nanosec
                if not scan_is_current(stamp, self.get_clock().now().nanoseconds,
                                       self.valid, self.valid_received, time.monotonic()):
                    self.clear_scan()

    rclpy.init()
    node = DisplayCloud()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
