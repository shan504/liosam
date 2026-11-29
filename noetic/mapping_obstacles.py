#!/usr/bin/env python3
"""Publish floor-filtered copies of levelled mapping clouds for Foxglove."""
from copy import copy
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'navigation'))
from obstacle_view import obstacle_mask
from corridor_recorder import pose_matrix
from surveyed_corridor import index_from_document, rigid_matrix, validate_document
from mapping_ground import (body_positions, fit_snapshot, measured_ground,
                            obstacle_selection, standing_height)


def cloud_coordinates(msg):
    """Read XYZ without changing records, including padded/organized messages."""
    width, height, step = msg.width, msg.height, msg.point_step
    if (step <= 0 or msg.row_step < width * step or
            len(msg.data) < height * msg.row_step):
        raise ValueError('PointCloud2 行长或数据长度异常')
    fields = {f.name: f for f in msg.fields}
    endian = '>' if msg.is_bigendian else '<'
    coordinates = []
    for name in ('x', 'y', 'z'):
        f = fields.get(name)
        if f is None or f.count != 1 or f.datatype not in (7, 8):
            raise ValueError('PointCloud2 缺少浮点坐标 ' + name)
        dtype = np.dtype(endian + ('f4' if f.datatype == 7 else 'f8'))
        if not 0 <= f.offset <= step - dtype.itemsize:
            raise ValueError('PointCloud2 坐标偏移越界')
        coordinates.append(np.ndarray((height, width), dtype=dtype, buffer=msg.data,
            offset=f.offset, strides=(msg.row_step, step)).reshape(-1))
    return np.column_stack(coordinates)


def filtered_cloud(msg, corridor=None, ground=None, *, require_measured=False, points=None):
    """Compact complete point records, preserving fields, timestamp and byte order."""
    if msg.header.frame_id.lstrip('/') != 'go2_ground':
        raise ValueError('等待地面标定，输入点云需要在 go2_ground 坐标系中')
    width, height, step = msg.width, msg.height, msg.point_step
    if msg.row_step < width * step or len(msg.data) < height * msg.row_step:
        raise ValueError('PointCloud2 行长或数据长度异常')
    out = copy(msg)
    out.height, out.width, out.row_step, out.data = 1, 0, 0, b''
    if not width or not height:
        return out

    xyz = cloud_coordinates(msg) if points is None else points
    if ground is not None or require_measured:
        keep = obstacle_selection(xyz, ground)
    else:
        # Compatibility helper only. Runtime always requires measured ground;
        # a failed fit must not silently revert to the initial Z=0 plane.
        keep = np.isfinite(xyz).all(axis=1) & obstacle_mask(xyz[:, 2])
    if corridor is not None and keep.any():
        # Only the membership test uses XYZ arrays. Publish original records,
        # including all extra fields and the original timestamp/byte order.
        keep[keep] &= ~corridor.contains(xyz[keep])
    keep = keep.reshape(height, width)
    records = np.ndarray((height, width), dtype='V%d' % step, buffer=msg.data,
                         strides=(msg.row_step, step))
    selected = records[keep]
    out.width, out.row_step, out.data = len(selected), selected.nbytes, selected.tobytes()
    return out


class CorridorView:
    """A mapping-session descriptor, evaluated in the levelled display frame."""
    def __init__(self):
        self.lock = threading.RLock()
        self.document = None
        self.cached = None

    def update(self, payload):
        # Validate fully before replacing the working snapshot. An incomplete
        # message must never turn into a blanket 'clear all' rectangle.
        document = validate_document(json.loads(payload))
        with self.lock:
            self.document, self.cached = document, None

    def index(self, ground_from_source):
        with self.lock:
            document = self.document
            if document is None or not document['poses']:
                return None
            matrix = rigid_matrix(ground_from_source)
            if self.cached is not None and np.array_equal(self.cached[0], matrix):
                return self.cached[1]
            index = index_from_document(document, matrix)
            self.cached = (matrix, index)
            return index

    def for_message(self, msg, buffer, rospy):
        # Keep descriptor, transform and index from one version, even if the
        # recorder publishes an optimized path while this callback runs.
        with self.lock:
            document = self.document
        if document is None or not document['poses']:
            return None
        if not msg.header.stamp.to_nsec():
            raise ValueError('通行区显示需要点云的有效源时间戳')
        source = document['frame_id']
        if source == 'go2_ground':
            matrix = np.eye(4)
        else:
            tf = buffer.lookup_transform('go2_ground', source, msg.header.stamp,
                                         rospy.Duration(.05)).transform
            t, q = tf.translation, tf.rotation
            matrix = pose_matrix([t.x, t.y, t.z, q.x, q.y, q.z, q.w])
        with self.lock:
            if self.document is not document:
                raise ValueError('通行区优化版本正在更新，保留本帧原始障碍显示')
            return self.index(matrix)

    def body_anchors(self, msg, ground_from_source, source):
        """Historical optimized body positions, never today's height everywhere."""
        with self.lock:
            document = self.document
        if document is None or document['frame_id'] != source:
            return np.empty((0, 3))
        stamp = msg.header.stamp.to_nsec()
        events = {event['stamp_ns']: event for event in document['poses']}
        for path in document.get('paths', []):
            events.update((event['stamp_ns'], event) for event in path)
        return np.asarray([(ground_from_source @ np.asarray(event['body_pose']))[:3, 3]
            for event in events.values() if event['stamp_ns'] <= stamp], dtype=float).reshape(-1, 3)


class GroundReference:
    """Read the calibrated first-body height without moving the floor frame."""
    def __init__(self):
        self.lock = threading.RLock()
        self.first = None

    def update(self, msg):
        if not msg.poses or not msg.header.frame_id:
            return
        first = msg.poses[0]
        p, q = first.pose.position, first.pose.orientation
        matrix = pose_matrix([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        with self.lock:
            self.first = (msg.header.frame_id.lstrip('/'), matrix)

    def snapshot(self, msg, buffer, rospy, mount):
        with self.lock:
            first = self.first
        if first is None or not msg.header.stamp.to_nsec():
            raise ValueError('等待首帧建图位姿与有效扫描时间戳')
        source, first_pose = first
        tf = buffer.lookup_transform('go2_ground', source, msg.header.stamp,
                                     rospy.Duration(.05)).transform
        p, q = tf.translation, tf.rotation
        ground = pose_matrix([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        height = standing_height(ground, first_pose, mount)
        initial_body = body_positions(ground, [first_pose], mount)[0]
        return source, ground, height, initial_body


def main():
    import rospy
    import tf2_ros
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String
    from nav_msgs.msg import Path as PathMessage

    rospy.init_node('go2_mapping_obstacles')
    view = CorridorView()
    reference = GroundReference()
    buffer = tf2_ros.Buffer()
    listener = tf2_ros.TransformListener(buffer)
    status_pub = rospy.Publisher('/go2_mapping/ground_status', String, queue_size=1, latch=True)
    tf_errors = (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                 tf2_ros.ExtrapolationException)

    def surveyed(msg):
        try:
            view.update(msg.data)
        except (ValueError, TypeError, KeyError) as exc:
            rospy.logwarn_throttle(5., '建图通行区记录不可用，保留现有筛选：%s', exc)

    def publish(msg, target):
        started = time.monotonic()
        publisher, name = target
        index = None
        try:
            index = view.for_message(msg, buffer, rospy)
        except (ValueError,) + tf_errors as exc:
            rospy.logwarn_throttle(5., '通行区显示变换暂不可用，保留障碍显示：%s', exc)
        model = None
        state, height, current_ground_z = 'waiting_for_geometry', None, None
        try:
            points = cloud_coordinates(msg)
        except ValueError as exc:
            rospy.logwarn_throttle(5., '贴地点云筛选失败：%s', exc)
            return
        try:
            mount = rospy.get_param('/go2_mapping_front_filter/mount', None)
            source, ground, height, initial_body = reference.snapshot(msg, buffer, rospy, mount)
            if name == 'dense_map':
                bodies = view.body_anchors(msg, ground, source)
                bodies = np.vstack((initial_body, bodies))
                model = fit_snapshot(points, bodies, height)
            else:
                tf = buffer.lookup_transform('go2_ground', 'go2_visual/live_body',
                    msg.header.stamp, rospy.Duration(.05)).transform
                body = np.array([tf.translation.x, tf.translation.y, tf.translation.z])
                model = measured_ground(points, body, height)
                if model is not None:
                    z, support = model.height_at(body[None, :2])
                    if support[0]:
                        current_ground_z = float(z[0])
            state = 'measured_local_ground' if model is not None else 'no_supported_ground'
            supported = 0 if model is None else len(model.cells)
            rospy.loginfo_throttle(8., '随行地面 %s：实测支持 %d 格，初始机身离地 %.3f m；点云坐标不变',
                                  name, supported, height)
            if model is None:
                rospy.logwarn_throttle(5., '随行地面 %s 暂无可靠支持，保留未确认回波，不回退到起点高度', name)
        except (ValueError, TypeError, KeyError) + tf_errors as exc:
            state = 'waiting_for_geometry: ' + str(exc)
            rospy.logwarn_throttle(5., '随行地面 %s 等待标定/同戳位姿：%s；保留未确认回波', name, exc)
        out = filtered_cloud(msg, index, model, require_measured=True, points=points)
        publisher.publish(out)
        status_pub.publish(String(data=json.dumps(dict(state=state, source=name,
            source_stamp_ns=msg.header.stamp.to_nsec(), supported_cells=0 if model is None else len(model.cells),
            body_height=height, measured_ground_z=current_ground_z, input_points=len(points),
            ground_z_min=None if model is None else model.statistics.get('ground_z_min'),
            ground_z_max=None if model is None else model.statistics.get('ground_z_max'),
            display_points=out.width, processing_s=time.monotonic()-started), allow_nan=False)))

    subscriptions = [rospy.Subscriber('/go2_mapping/surveyed_corridor', String,
                                     surveyed, queue_size=1),
                     rospy.Subscriber('/lio_sam/mapping/path', PathMessage,
                                      reference.update, queue_size=1)]
    for name in ('scan', 'dense_map'):
        publisher = rospy.Publisher('/go2_visual/ground/' + name, PointCloud2,
                                    queue_size=1, latch=name == 'dense_map')
        subscriptions.append(rospy.Subscriber('/go2_visual/ground_full/' + name, PointCloud2, publish,
                                               callback_args=(publisher, name), queue_size=1, buff_size=32*1024*1024))
    rospy.spin()


if __name__ == '__main__':
    main()

