#!/usr/bin/env python3
"""Reuse DDS adapter, adding a mandatory live-localization gate for motion."""
import sys
import time
import math
import json
from collections import OrderedDict
sys.path.insert(0, '/opt/go2_project/patches/dds')
import rclpy
from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, String
from unitree_api.msg import Response
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
from rcl_interfaces.msg import ParameterDescriptor
from go2_edu_dds_bridge import Go2EduBridge
from motion_profile import LINEAR_SPEED, YAW_SPEED
from corridor_motion_guard import MotionCorridorGuard, bounded_command, load_footprint
import signal


class LocalizedBridge(Go2EduBridge):
    def __init__(self):
        self.localization_valid = False
        self.localization_received = None
        self.localization_state = 'state not received'
        self.localization_state_received = None
        self.motion_allowed = False
        self.move_requests = self.nonzero_move_requests = self.stop_requests = 0
        self.last_move = None
        self.own_requests = OrderedDict()
        self.last_response = None
        # Keep counters and one sample, rather than an unbounded command log.
        self.cmd_received = self.cmd_nonzero = self.cmd_gate_accepted = 0
        self.cmd_dropped = dict.fromkeys(('motion_not_allowed','motion_disabled',
            'localization_invalid_or_stale','odometry_or_cloud_stale','corridor_boundary','nonfinite'),0)
        self.last_raw_cmd = None
        self.last_control_tick = None
        self.control_tick_gap = self.max_control_tick_gap = 0.0
        self.corridor_check_s = self.max_corridor_check_s = 0.0
        self.corridor_pose_age_s = None
        super().__init__()
        # Override only the 3D route's envelope. The standalone EDU patch keeps
        # its original limit; neither route amplifies a small command.
        self.declare_parameter('max_linear_speed',LINEAR_SPEED,ParameterDescriptor(read_only=True))
        self.declare_parameter('max_yaw_speed',YAW_SPEED,ParameterDescriptor(read_only=True))
        self.gate.max_linear = self.get_parameter('max_linear_speed').value
        self.gate.max_yaw = self.get_parameter('max_yaw_speed').value
        self.declare_parameter('allow_motion',False,ParameterDescriptor(read_only=True))
        self.motion_allowed = self.get_parameter('allow_motion').value
        self.create_subscription(Bool, '/localization/valid', self.on_validity, 1)
        self.create_subscription(String, '/localization/state', self.on_localization_state, 1)
        self.create_subscription(Response, '/api/sport/response', self.on_response, qos_profile_sensor_data)
        retained = QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.corridor = None
        if self.motion_allowed:
            from nav_msgs.msg import OccupancyGrid
            from nav2_msgs.msg import CostmapFilterInfo
            from rclpy.time import Time
            import tf2_ros
            self.corridor = MotionCorridorGuard(load_footprint('/runtime/config/nav2_3d.yaml'),
                                               horizon=max(.6, self.gate.timeout))
            self.corridor_tf = tf2_ros.Buffer()
            self.corridor_listener = tf2_ros.TransformListener(self.corridor_tf, self)
            self.corridor_latest = Time()
            self.corridor_tf_errors = (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                                       tf2_ros.ExtrapolationException)
            self.create_subscription(OccupancyGrid, MotionCorridorGuard.MASK_TOPIC,
                                     self.on_corridor_mask, retained)
            self.create_subscription(CostmapFilterInfo, '/navigation/corridor_filter_info',
                                     self.corridor.accept_info, retained)
        self.motion_status = self.create_publisher(String, '/control/status', retained)
        self.create_timer(0.5, self.publish_motion_status)
        self.get_logger().info(f'3D navigation limits: linear={self.gate.max_linear}m/s yaw={self.gate.max_yaw}rad/s')

    def on_validity(self, message):
        self.localization_valid = message.data
        self.localization_received = time.monotonic()

    def on_localization_state(self, message):
        self.localization_state, self.localization_state_received = message.data, time.monotonic()

    def on_corridor_mask(self, message):
        from corridor_boundary import BoundaryGrid
        try:
            self.corridor.grid = BoundaryGrid.from_message(message)
        except (ValueError, TypeError, KeyError) as error:
            self.corridor.grid = None
            self.corridor.reason = 'corridor_invalid_mask: ' + str(error)
            self.get_logger().error(self.corridor.reason, throttle_duration_sec=3.)

    def corridor_command_allowed(self, command):
        if self.corridor is None:
            return not self.motion_allowed
        if not any(abs(v) > 1e-9 for v in command):
            return True
        started = time.monotonic()
        pose, age = None, float('inf')
        try:
            transform = self.corridor_tf.lookup_transform('map', 'base_footprint', self.corridor_latest)
            t, q = transform.transform.translation, transform.transform.rotation
            if not .99 <= math.hypot(q.x, q.y, q.z, q.w) <= 1.01:
                raise ValueError('Invalid footprint quaternion')
            yaw = math.atan2(2. * (q.w*q.z + q.x*q.y), 1. - 2. * (q.y*q.y + q.z*q.z))
            pose = (t.x, t.y, yaw)
            stamp = transform.header.stamp.sec*1_000_000_000 + transform.header.stamp.nanosec
            age = (self.get_clock().now().nanoseconds-stamp)/1e9
        except self.corridor_tf_errors + (ValueError,):
            pass
        allowed = self.corridor.check(pose, bounded_command(command, self.gate.max_linear,
                                                            self.gate.max_yaw), age)
        self.corridor_pose_age_s = age if math.isfinite(age) else None
        self.corridor_check_s = time.monotonic()-started
        self.max_corridor_check_s = max(self.max_corridor_check_s, self.corridor_check_s)
        return allowed

    def control_timing(self):
        """Read each TF edge separately to distinguish source lag from queue lag."""
        ages = {}
        if self.corridor is not None:
            for parent, child in (('map', 'odom'), ('odom', 'base_link'),
                                  ('base_link', 'base_footprint')):
                try:
                    transform = self.corridor_tf.lookup_transform(parent, child, self.corridor_latest)
                    stamp = transform.header.stamp
                    ages[parent+'->'+child] = round((self.get_clock().now().nanoseconds-
                        (stamp.sec*1_000_000_000+stamp.nanosec))/1e9, 4)
                except self.corridor_tf_errors:
                    ages[parent+'->'+child] = None
        return {'tick_gap_s': round(self.control_tick_gap, 4),
                'max_tick_gap_s': round(self.max_control_tick_gap, 4),
                'corridor_check_s': round(self.corridor_check_s, 5),
                'max_corridor_check_s': round(self.max_corridor_check_s, 5),
                'checked_pose_age_s': self.corridor_pose_age_s,
                'tf_edge_ages_s': ages}

    def motion_inputs_fresh(self, now):
        return (self.motion_allowed and self.localization_valid and
                self.localization_received is not None and 0 <= now-self.localization_received < 0.5 and
                all(t is not None and 0 <= now-t < 1.0 for t in (self.odom_received,self.cloud_received)))

    def on_cmd(self, message):
        now = time.monotonic()
        command = (message.linear.x,message.linear.y,message.angular.z)
        self.cmd_received += 1
        self.last_raw_cmd = (now,command)
        finite = all(math.isfinite(value) for value in command)
        self.cmd_nonzero += int(finite and any(abs(value)>0.001 for value in command))
        if not finite:
            reason = 'nonfinite'
            # Match CommandGate's invalid-command behavior: do not keep an
            # earlier velocity alive after an invalid command arrives.
            self.gate.command = self.gate.received_at = None
        elif not self.motion_allowed:
            reason = 'motion_not_allowed'
        elif not self.gate.enabled:
            reason = 'motion_disabled'
        elif (not self.localization_valid or self.localization_received is None or
              not 0 <= now-self.localization_received < 0.5):
            reason = 'localization_invalid_or_stale'
        elif not all(t is not None and 0 <= now-t < 1.0
                     for t in (self.odom_received,self.cloud_received)):
            reason = 'odometry_or_cloud_stale'
        elif not self.corridor_command_allowed(command):
            reason = 'corridor_boundary'
        else:
            reason = None
        # Commands arriving during a localization/sensor outage are discarded,
        # so recovery requires a new velocity rather than replaying that backlog.
        if reason is None:
            self.cmd_gate_accepted += 1
            super().on_cmd(message)
        else:
            self.cmd_dropped[reason] += 1
            if reason == 'corridor_boundary':
                # Never keep forwarding an earlier accepted command after a
                # fresh command or updated localization crosses the boundary.
                action, _ = self.gate.poll(now, False)
                self.gate.command = self.gate.received_at = None
                if action == 'stop':
                    self.send_stop()

    def remember_request(self, request_id, api_id):
        self.own_requests[request_id] = api_id
        while len(self.own_requests) > 256:
            self.own_requests.popitem(last=False)

    def send_move(self, command):
        request_id = super().send_move(command)
        self.remember_request(request_id,1008)
        self.move_requests += 1
        self.nonzero_move_requests += int(any(abs(v)>0.001 for v in command))
        self.last_move = (time.monotonic(),command)
        return request_id

    def send_stop(self):
        request_id = super().send_stop()
        self.remember_request(request_id,1003)
        self.stop_requests += 1
        return request_id

    def on_response(self, message):
        identity = message.header.identity
        # Other SDK clients can share /api/sport/response. Only report our IDs.
        if self.own_requests.get(identity.id) != identity.api_id:
            return
        self.own_requests.pop(identity.id)
        self.last_response = (time.monotonic(),identity.api_id,message.header.status.code)

    def publish_motion_status(self):
        now = time.monotonic()
        def age(received):
            return now-received if received is not None else float('inf')
        odom_age,cloud_age = age(self.odom_received),age(self.cloud_received)
        localization_age,command_age = age(self.localization_received),age(self.gate.received_at)
        if not self.motion_allowed:
            reason = 'navigation motion not allowed'
        elif not self.gate.enabled:
            reason = 'motion disabled'
        elif not 0 <= localization_age < 0.5:
            reason = 'localization_heartbeat_timeout'
        elif not self.localization_valid:
            reason = 'localization_reported_invalid'
        elif not (0 <= odom_age < 1.0 and 0 <= cloud_age < 1.0):
            reason = 'odometry or cloud stale'
        elif self.gate.command is None or not 0 <= command_age <= self.gate.timeout:
            reason = 'waiting for fresh /cmd_vel'
        elif not any(abs(v)>0.001 for v in self.gate.command):
            reason = 'received zero /cmd_vel'
        else:
            reason = 'forwarding Move requests'
        command = list(self.gate.command) if self.gate.command is not None else None
        text = (f'gate={reason}; enable_control={self.gate.enabled}; '
                f'max_linear_speed={self.gate.max_linear:.2f} max_yaw_speed={self.gate.max_yaw:.2f}; '
                f'localization_age={localization_age:.2f}s odom_age={odom_age:.2f}s '
                f'cloud_age={cloud_age:.2f}s cmd_age={command_age:.2f}s cmd={command}; '
                f'Move_requests={self.move_requests} nonzero_Move_requests={self.nonzero_move_requests} '
                f'Stop_requests={self.stop_requests}')
        text += (f'; latest_state_age={age(self.localization_state_received):.2f}s '
                 f'latest_mapper_{self.localization_state}')
        if self.corridor is not None:
            text += '; corridor=' + self.corridor.reason
            # A success between status ticks must not hide the rejection that
            # just triggered StopMove. The guard keeps bounded geometric proof.
            text += '; corridor_diagnostics=' + json.dumps(
                self.corridor.diagnostics(now), separators=(',', ':'), allow_nan=False)
        text += '; control_timing=' + json.dumps(
            self.control_timing(), separators=(',', ':'), allow_nan=False)
        # Receipt ages above are not acquisition/header ages. Keep both plus
        # raw/converted stamps so clock bias cannot masquerade as stale data.
        text += '; sensor_clock='+json.dumps(self.clock_map.status(), separators=(',', ':'))
        text += '; sensor_timing='+json.dumps(self.sensor_timing, separators=(',', ':'))
        text += (f'; cmd_received={self.cmd_received} cmd_nonzero={self.cmd_nonzero} '
                 f'cmd_gate_accepted={self.cmd_gate_accepted} cmd_dropped={self.cmd_dropped}')
        if self.last_raw_cmd is not None:
            received,velocity = self.last_raw_cmd
            text += f'; last_raw_cmd_age={age(received):.2f}s last_raw_cmd={list(velocity)}'
        if self.last_move is not None:
            received,velocity = self.last_move
            text += f'; last_Move_age={age(received):.2f}s last_Move={list(velocity)}'
        if self.last_response is None:
            text += '; own_Sport_response=NONE (not proof of failure)'
        else:
            received,api_id,code = self.last_response
            text += f'; own_Sport_response api={api_id} code={code} age={age(received):.2f}s'
        self.motion_status.publish(String(data=text))

    def control_tick(self):
        now = time.monotonic()
        if self.last_control_tick is not None:
            self.control_tick_gap = now-self.last_control_tick
            self.max_control_tick_gap = max(self.max_control_tick_gap, self.control_tick_gap)
        self.last_control_tick = now
        valid = self.motion_inputs_fresh(now)
        if valid and self.gate.command is not None:
            valid = self.corridor_command_allowed(self.gate.command)
        if not valid:
            action, _ = self.gate.poll(now, False)
            self.gate.command = self.gate.received_at = None
            if action == 'stop':
                self.send_stop()
            return
        super().control_tick()


def main(bridge_type=LocalizedBridge):
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,terminate)
    node = bridge_type()
    # TF's listener uses a ReentrantCallbackGroup. With rclpy.spin's single
    # thread its queue waits behind every full footprint/sweep check. Give TF
    # a second worker; commands, validity, sensors and the 20Hz timer remain
    # serialized in the default MutuallyExclusiveCallbackGroup, so a stop
    # cannot race a cached Move. tf2 Buffer handles concurrent inserts/lookups.
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        if node.gate.set_enabled(False) and rclpy.ok():
            node.send_stop()
            time.sleep(0.05)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
