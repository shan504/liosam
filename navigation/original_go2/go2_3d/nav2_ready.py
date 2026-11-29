#!/usr/bin/env python3
"""Start Nav2 lifecycle nodes only after live GICP and timestamped TF are ready."""
import time
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from std_msgs.msg import Bool,String
from nav2_msgs.srv import ManageLifecycleNodes
from nav2_msgs.msg import CostmapFilterInfo
from nav_msgs.msg import OccupancyGrid
from tf2_ros import Buffer,TransformListener,TransformException
from corridor_boundary import (BoundaryGrid,validate_filter_info,validate_preference_message,
    MASK_TOPIC,INFO_TOPIC,PREFERENCE_TOPIC,PREFERENCE_INFO_TOPIC)


class Nav2Ready(Node):
    def __init__(self):
        super().__init__('go2_nav2_ready')
        self.valid,self.received,self.ready_since = False,None,None
        self.localization_status,self.status_received = None,None
        self.attempted,self.started = False,False
        self.wait_reason,self.wait_reported = None,0.0
        self.corridor,self.corridor_info = None,False
        self.corridor_error = 'waiting for corridor mask and keepout filter info'
        self.preference_message,self.preference_info = None,False
        self.preference_ready = False
        self.preference_error = 'waiting for global road preference mask and filter info'
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer,self)
        self.client = self.create_client(ManageLifecycleNodes,'/lifecycle_manager_navigation/manage_nodes')
        self.status = self.create_publisher(String,'/navigation/startup_status',
            QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Bool,'/localization/valid',self.on_valid,1)
        self.create_subscription(String,'/localization/status',self.on_localization_status,qos_profile_sensor_data)
        retained = QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid,MASK_TOPIC,self.on_corridor,retained)
        self.create_subscription(CostmapFilterInfo,INFO_TOPIC,self.on_corridor_info,retained)
        self.create_subscription(OccupancyGrid,PREFERENCE_TOPIC,self.on_preference,retained)
        self.create_subscription(CostmapFilterInfo,PREFERENCE_INFO_TOPIC,self.on_preference_info,retained)
        self.create_timer(0.1,self.tick)
        self.report('Waiting for accepted GICP and map TF; Nav2 lifecycle startup deferred')

    def report(self,text):
        self.status.publish(String(data=text))
        self.get_logger().info(text)

    def on_valid(self,msg):
        self.valid,self.received = msg.data,time.monotonic()

    def on_localization_status(self,msg):
        self.localization_status,self.status_received = msg.data,time.monotonic()

    def on_corridor(self,msg):
        try:
            self.corridor = BoundaryGrid.from_message(msg)
        except (ValueError,TypeError) as error:
            self.corridor = None
            self.corridor_error = str(error)
        self.check_preference()

    def on_corridor_info(self,msg):
        try:
            self.corridor_info = validate_filter_info(msg)
        except (ValueError,TypeError) as error:
            self.corridor_info = False
            self.corridor_error = str(error)

    def check_preference(self):
        self.preference_ready = False
        if self.corridor is None or self.preference_message is None:
            return
        try:
            self.preference_ready = validate_preference_message(self.preference_message,self.corridor)
        except (ValueError,TypeError) as error:
            self.preference_error = str(error)

    def on_preference(self,msg):
        self.preference_message = msg
        self.check_preference()

    def on_preference_info(self,msg):
        try:
            self.preference_info = validate_filter_info(msg,PREFERENCE_TOPIC)
        except (ValueError,TypeError) as error:
            self.preference_info = False
            self.preference_error = str(error)

    def localization_wait(self,now):
        if self.received is None:
            reason,validity = 'localization_missing','/localization/valid: no messages'
        elif now-self.received >= 0.5:
            reason = 'localization_stale'
            validity = f'/localization/valid: stale; last={self.valid} receipt_age={now-self.received:.2f}s'
        else:
            reason = 'localization_false'
            validity = f'/localization/valid={self.valid} receipt_age={now-self.received:.2f}s'
        if self.status_received is None:
            detail = '/localization/status: no messages'
        else:
            age = now-self.status_received
            state = 'stale; last reason' if age > 5.0 else 'latest reason'
            detail = f'/localization/status receipt_age={age:.2f}s; {state}: {self.localization_status}'
        return reason,f'Nav2 waiting: live accepted GICP localization required; {validity}; {detail}'

    def waiting(self,reason,text):
        now = time.monotonic()
        if reason != self.wait_reason or now-self.wait_reported >= 5.0:
            self.wait_reason,self.wait_reported = reason,now
            self.report(text)

    def tick(self):
        if self.attempted:
            return
        now = time.monotonic()
        if self.corridor is None or not self.corridor_info:
            self.ready_since = None
            self.waiting('corridor_boundary','Nav2 waiting: '+self.corridor_error)
            return
        if not self.preference_ready or not self.preference_info:
            self.ready_since = None
            self.waiting('corridor_preference','Nav2 waiting: '+self.preference_error)
            return
        ready = self.valid and self.received is not None and now-self.received<0.5
        reason,text = self.localization_wait(now)
        if ready:
            try:
                pose = self.buffer.lookup_transform('map','base_footprint',Time())
                stamp = Time.from_msg(pose.header.stamp)
                age = (self.get_clock().now()-stamp).nanoseconds/1e9
                # Match the existing 100ms future tolerance used by Mapper,
                # goal validation and pose capture. Small sensor/host skew
                # must not reset every 0.5s settling interval. Keep the
                # shared 600ms odometry deadline and real sensor timestamp.
                ready = -0.1 <= age <= 0.6
                reason,text = 'tf_age',f'Nav2 waiting: map -> base_footprint TF age={age:.3f}s; requires -0.1..0.6s'
            except TransformException as error:
                ready = False
                reason,text = 'tf_missing',f'Nav2 waiting: map -> base_footprint TF unavailable: {error}'
        if not ready:
            self.ready_since = None
            self.waiting(reason,text)
            return
        if self.ready_since is None:
            self.ready_since = now
        if now-self.ready_since<0.5:
            self.waiting('settling','Nav2 waiting: GICP/TF must remain ready for 0.5s')
            return
        if not self.client.service_is_ready():
            self.waiting('manager','Nav2 waiting: /lifecycle_manager_navigation/manage_nodes service unavailable')
            return
        self.attempted = True
        request = ManageLifecycleNodes.Request()
        request.command = ManageLifecycleNodes.Request.STARTUP
        self.report('GICP/TF ready; starting Nav2 lifecycle nodes')
        self.client.call_async(request).add_done_callback(self.completed)

    def completed(self,future):
        try:
            self.started = future.result().success
            self.report('Nav2 active; motion remains disabled' if self.started else 'Nav2 lifecycle startup failed; inspect node errors')
        except Exception as error:
            self.report(f'Nav2 lifecycle startup failed: {error}')


if __name__ == '__main__':
    rclpy.init()
    node = Nav2Ready()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
