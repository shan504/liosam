#!/usr/bin/env python3
"""Foxglove publish-panel operations and /goal_pose -> Nav2 action gateway."""
import copy
import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path
from uuid import UUID
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rcl_interfaces.srv import SetParameters, GetParameters
from rclpy.action import ActionClient
from std_msgs.msg import Bool, Empty, String
from std_srvs.srv import Trigger
from geometry_msgs.msg import PoseStamped, PointStamped, PoseWithCovarianceStamped
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener, TransformException
from geometry import pose_matrix, grid_cell, quaternion_from_matrix, planar_pose
from motion_profile import ARRIVAL_RADIUS
from route_store import map_identity, validate_route
from goal_frames import (GOAL_TF_WAIT_SECONDS, goal_frame,
                         odom_goal_to_map, validate_odom_goal_time)
from corridor_boundary import BoundaryGrid,MASK_TOPIC


class DispatchNotReady(ValueError):
    """A temporary dependency failure; the queued target is still intact."""


class Operator(Node):
    def __init__(self):
        super().__init__('go2_operator')
        self.declare_parameter('mode','mapping')
        self.mode = self.get_parameter('mode').value
        self.declare_parameter('route_map_directory', '/runtime/navigation_map')
        # Hash the prepared map once, before subscriptions/control callbacks.
        # A missing map only disables route-file operations (e.g. old fixtures).
        self.route_map = None
        self.route_map_error = ''
        if self.mode == 'navigation':
            try:
                self.route_map = map_identity(Path(self.get_parameter('route_map_directory').value))
            except Exception as error:
                self.route_map_error = str(error)
        self.declare_parameter('auto_resume_localization', True)
        self.declare_parameter('auto_resume_stable_seconds', 1.0)
        self.declare_parameter('auto_resume_timeout', 60.0)
        self.auto_resume_enabled = self.get_parameter('auto_resume_localization').value
        self.auto_resume_stable = float(self.get_parameter('auto_resume_stable_seconds').value)
        self.auto_resume_timeout = float(self.get_parameter('auto_resume_timeout').value)
        if (not math.isfinite(self.auto_resume_stable) or self.auto_resume_stable < 1.0 or
                not math.isfinite(self.auto_resume_timeout) or self.auto_resume_timeout <= 0):
            raise ValueError('automatic resume needs stable_seconds >= 1 and a positive timeout')
        self.auto_resume = None
        self.last_auto_resume_revocation = ''
        self.recovery_epoch = -1
        self.recovery_state = 'idle'
        self.recovery_detail = ''
        self.pause_disable_confirmed = False
        self.costmap_clear = {}
        self.valid = False
        self.valid_received = None
        self.localization_state = 'state not received'
        self.localization_state_received = None
        self.localization_pause_detail = ''
        self.goal_handle = None
        self.goal_pending = False
        self.cancel_requested = False
        self.cancelling = False
        self.last_goal_status = None
        self.waypoints = deque()
        # Preserve click order while a stamped odom click waits briefly for
        # TF callbacks. These inputs are not executable waypoints yet.
        self.goal_inputs = deque()
        self.waypoint_edit = None
        # Track SetParameters acknowledgements separately from GetParameters.
        # A pending enable may otherwise arrive after an edit was armed.
        self.motion_requests = []
        # Reusable plan history is separate from the execution queue. It can
        # be saved after completion/cancel, but never authorizes resuming it.
        self.planned_route = []
        self.planned_route_overflow = False
        self.route_requests = {}
        self.inflight_waypoint = None
        self.route_paused = False
        self.route_pause_reason = None
        self.route_started = False
        self.waypoint_number = 0
        self.completed_waypoints = 0
        self.goal_generation = 0
        self.motion_generation = 0
        self.enable_query = None
        self.dispatch_retry_at = 0.0
        self.dispatch_wait_reason = ''
        self.active_dispatch = None
        self.pause_disable_future = None
        self.startup_status = 'startup status not received'
        self.grids = {}
        self.corridor = None
        self.corridor_error = '等待本地图通行带边界'
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer,self)
        self.action = None
        if self.mode == 'navigation':
            from nav2_msgs.action import NavigateToPose
            from nav2_msgs.srv import ClearEntireCostmap
            self.goal_type = NavigateToPose
            self.action = ActionClient(self,NavigateToPose,'/navigate_to_pose')
            self.clear_type = ClearEntireCostmap
            for name in ('global', 'local'):
                self.costmap_clear[name] = self.create_client(ClearEntireCostmap,
                    f'/{name}_costmap/clear_entirely_{name}_costmap')
        self.save = self.create_client(Trigger,'/save_3d_map')
        self.parameters = self.create_client(SetParameters,'/go2_edu_dds_bridge/set_parameters')
        self.motion_state = self.create_client(GetParameters,'/go2_edu_dds_bridge/get_parameters')
        retained = QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status = self.create_publisher(String,'/operator/status',retained)
        self.recover_localization = self.create_publisher(Empty,'/localization/recover',1)
        self.waypoint_markers = self.create_publisher(MarkerArray,'/navigation/waypoints',retained)
        self.route_results = self.create_publisher(String,'/navigation/route/result',10)
        self.create_subscription(String,'/navigation/route/command',self.on_route_command,10)
        if self.mode == 'navigation':
            self.create_subscription(OccupancyGrid,MASK_TOPIC,self.on_corridor,retained)
            self.create_subscription(String,'/navigation/startup_status',
                lambda msg: setattr(self,'startup_status',msg.data),retained)
            for topic in ('/map','/global_costmap/costmap','/local_costmap/costmap'):
                self.create_subscription(OccupancyGrid,topic,
                    lambda msg,topic=topic: self.grids.__setitem__(topic,(msg,time.monotonic())),retained)
        self.create_subscription(Bool,'/localization/valid',self.on_validity,1)
        self.create_subscription(String,'/localization/state',self.on_localization_state,1)
        self.create_subscription(String,'/localization/recovery',self.on_recovery,retained)
        self.create_subscription(PoseWithCovarianceStamped,'/initialpose',
            self.on_initial_pose,1)
        self.create_subscription(Empty,'/mapping/save',self.on_save,1)
        self.create_subscription(Bool,'/control/enable',self.on_enable,1)
        self.create_subscription(Empty,'/navigation/cancel',self.on_cancel,1)
        self.create_subscription(Empty,'/navigation/resume',self.on_resume,1)
        self.create_subscription(PoseStamped,'/goal_pose',self.on_goal,100)
        # Retain the explicit single-click waypoint input used by older saved
        # layouts. The unrelated /clicked_point measuring tool stays separate.
        self.create_subscription(PointStamped,'/navigation/waypoint',self.on_waypoint,100)
        self.create_timer(0.1,self.watchdog)
        # Full snapshots also recover the numbered route after a panel
        # reconnects with a volatile subscription, without changing motion.
        if self.mode == 'navigation':
            self.create_timer(1.0,self.publish_waypoints)
        self.report(f'Operator ready: mode={self.mode}; collect /goal_pose waypoints then enable motion; execution requires live localization and free costmap cells')

    def report(self,text):
        if self.mode == 'navigation':
            current = self.inflight_waypoint[0] if self.inflight_waypoint else '-'
            text += f'; route current={current} queued={len(self.waypoints)} completed={self.completed_waypoints} paused={self.route_paused}'
            text += f' started={self.route_started}'
            if self.route_paused and self.auto_resume is None and self.last_auto_resume_revocation:
                text += f'; auto_resume_revoked={self.last_auto_resume_revocation}'
            self.publish_waypoints()
        self.status.publish(String(data=text))
        self.get_logger().info(text)

    @property
    def waiting_goal(self):
        return self.waypoints[0][1] if self.waypoints else None

    def publish_waypoints(self):
        clear = Marker(action=Marker.DELETEALL)
        clear.header.frame_id = 'map'
        markers = [clear]
        entries = ([self.inflight_waypoint] if self.inflight_waypoint else []) + list(self.waypoints)
        for number,pose in entries:
            active = self.inflight_waypoint is not None and number == self.inflight_waypoint[0]
            status = self.map_waypoint_info(number,pose,active)
            marker = Marker(id=number,ns='waypoints',type=Marker.SPHERE,action=Marker.ADD)
            marker.header.frame_id = 'map'
            marker.pose = copy.deepcopy(pose.pose)
            marker.pose.position.z = 0.12
            marker.pose.orientation.x = marker.pose.orientation.y = marker.pose.orientation.z = 0.0
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = marker.scale.z = 0.12
            marker.color.a = 1.0
            color = ((1.0,0.5,0.1) if active else
                     (0.9,0.1,0.1) if status['status'] in ('occupied','clearance') else
                     (0.1,0.9,0.1) if status['status'] == 'free' else (0.55,0.55,0.55))
            marker.color.r,marker.color.g,marker.color.b = color
            markers.append(marker)
            label = copy.deepcopy(marker)
            suffix = (' EDIT' if self.waypoint_edit == number else
                      ' BLOCKED' if status['status'] in ('occupied','clearance') else
                      ' ?' if status['status'] != 'free' else '')
            label.ns, label.type, label.text = 'waypoint_numbers',Marker.TEXT_VIEW_FACING,str(number)+suffix
            label.pose.position.z = 0.32
            label.scale.z = 0.18
            markers.append(label)
        self.waypoint_markers.publish(MarkerArray(markers=markers))

    def localized(self):
        return self.valid and self.valid_received is not None and time.monotonic()-self.valid_received < 0.5

    def on_corridor(self,message):
        try:
            self.corridor = BoundaryGrid.from_message(message)
            self.corridor_error = ''
        except (ValueError,TypeError) as error:
            self.corridor = None
            self.corridor_error = str(error)

    def validate_corridor_goal(self,message):
        if self.corridor is None:
            raise DispatchNotReady('通行带边界未就绪：'+self.corridor_error)
        p = message.pose.position
        if not self.corridor.contains([[p.x,p.y]])[0]:
            raise ValueError('目标在已记录通行带之外；请把目标点放到白色通行带内')
        q = message.pose.orientation
        pose = pose_matrix([p.x,p.y,p.z],[q.x,q.y,q.z,q.w])
        yaw = math.atan2(pose[1,0],pose[0,0])
        if not self.corridor.footprint_allowed(p.x,p.y,yaw):
            raise ValueError('目标的机身足迹超出已记录通行带；请将目标和朝向放到道路中间')

    def on_validity(self,message):
        self.valid, self.valid_received = message.data,time.monotonic()
        if not message.data and self.auto_resume is not None:
            self.auto_resume['stable_since'] = None

    def clear_auto_resume(self, reason=None):
        """Manual/new route intent supersedes the previous recovery authority."""
        previous = self.auto_resume
        self.auto_resume = None
        if previous is not None:
            self.last_auto_resume_revocation = reason or 'automatic recovery authorization cleared'
        if (previous is not None and previous['stage'] == 'enabling' and
                self.parameters.service_is_ready()):
            request = SetParameters.Request()
            request.parameters = [Parameter('enable_control',value=False).to_parameter_msg()]
            try:
                self.parameters.call_async(request)
            except Exception as error:
                self.get_logger().error(f'Automatic enable revoked; bridge disable request failed: {error}')
        if previous is not None and reason:
            self.report('Automatic resume authorization revoked: '+reason)

    def report_auto_wait(self, reason, detail=''):
        """Expose the actual gate without flooding status at watchdog rate."""
        intent = self.auto_resume
        if intent is None:
            return
        now = time.monotonic()
        key = (reason, intent['stage'])
        if intent.get('wait_report_key') == key and now-intent.get('wait_report_time', 0.) < 5.:
            return
        intent['wait_report_key'], intent['wait_report_time'] = key, now
        remaining = max(0., self.auto_resume_timeout-(now-intent['started']))
        self.report(f'Automatic resume waiting: reason={reason} stage={intent["stage"]} '
            f'baseline_epoch={intent["baseline_epoch"]} proof_epoch={intent["proof_epoch"]} '
            f'recovery_epoch={self.recovery_epoch} recovery_state={self.recovery_state} '
            f'remaining={remaining:.1f}s; {detail}')

    def request_queued_revalidation(self, intent):
        """Coalesce stale proof retries; repeated DDS samples send no flood."""
        epoch = intent.get('pending_revalidation_epoch')
        now = time.monotonic()
        if (self.auto_resume is not intent or epoch is None or
                now-intent.get('last_revalidation_at', float('-inf')) < 2.):
            return
        self.recover_localization.publish(Empty())
        intent['last_revalidation_at'] = now
        intent['last_stale_request_epoch'] = epoch
        intent['pending_revalidation_epoch'] = None

    def reject_stale_recovery(self, intent, epoch, age):
        # A recovered event ends the mapper's episode. Merely ignoring its
        # old scan timestamp would leave tracking=True with no future proof.
        # Keep the age gate and ask for NEW scans, within the original window.
        if intent['stage'] == 'enabling':
            # Invalidate the old parameter callback by identity before its
            # response can dispatch an action, and confirm a new disable.
            intent = dict(intent)
            self.auto_resume = intent
            self.disable_paused_bridge()
        intent.update(proof_epoch=None, stable_since=None, stage='waiting',
                      clears={}, cleared_at=None, baseline_epoch=epoch,
                      proof_rejection=f'recovered epoch={epoch} source_age={age:.3f}s rejected as stale')
        if epoch > intent.get('last_stale_request_epoch', -1):
            intent['pending_revalidation_epoch'] = epoch
        self.report_auto_wait('stale_recovery_proof', intent['proof_rejection']+'; requesting fresh mapper proof')

    def on_recovery(self, message):
        try:
            event = json.loads(message.data)
            epoch, state = event['epoch'], event['state']
            if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < self.recovery_epoch:
                return
            if state not in ('idle', 'searching', 'confirming', 'recovered', 'failed', 'manual_initialization'):
                return
        except (ValueError, KeyError, TypeError):
            return
        previous_epoch, previous_state = self.recovery_epoch, self.recovery_state
        self.recovery_epoch, self.recovery_state = epoch, state
        self.recovery_detail = str(event.get('reason', ''))
        if state == 'manual_initialization':
            # Pose and validity use independent DDS topics. Revoke authority
            # even if this event precedes Bool(false) and no pause intent yet
            # exists. Repeated delivery of the same event cannot veto a later
            # explicit user enable a second time.
            if epoch > previous_epoch or previous_state != state:
                self.on_initial_pose(None)
            return
        intent = self.auto_resume
        if intent is None:
            return
        if state == 'failed':
            self.clear_auto_resume(state)
            self.report('Automatic route recovery stopped: '+state+'; route retained; explicit enable required')
        elif state in ('searching', 'confirming'):
            if intent['stage'] == 'enabling':
                self.clear_auto_resume(state)
                return
            intent.update(proof_epoch=None, stable_since=None, stage='waiting', clears={}, cleared_at=None)
            pending = intent.get('pending_revalidation_epoch')
            if pending is not None and epoch > pending:
                intent['pending_revalidation_epoch'] = None
        elif (state == 'recovered' and epoch > intent['baseline_epoch'] and
              isinstance(event.get('confirmations'), int) and event['confirmations'] >= 3 and
              event.get('source_stamp') is not None and epoch != intent['proof_epoch']):
            try:
                stamp = float(event['source_stamp'])
                age = self.get_clock().now().nanoseconds/1e9-stamp
                if not math.isfinite(stamp) or not -.1 <= age <= 1.0:
                    if math.isfinite(stamp) and age > 1.0:
                        self.reject_stale_recovery(intent, epoch, age)
                    return
            except (ValueError, TypeError):
                return
            intent['proof_epoch'] = epoch
            intent['stable_since'] = None
            intent['pending_revalidation_epoch'] = None
            intent['proof_rejection'] = ''

    def on_initial_pose(self, message):
        if self.mode != 'navigation':
            return
        self.clear_auto_resume('manual initial pose')
        self.discard_goal_inputs('手动设置初始位姿')
        # Remove the prior user's executing-route authority BEFORE invoking
        # the shared pause path, so it cannot create automatic resume intent.
        self.route_started = False
        self.pause_for_localization()
        self.route_pause_reason = 'manual_initialization'
        self.report('Route paused: manual initial pose; waypoints retained; explicit enable required after localization recovers')

    def on_localization_state(self, message):
        self.localization_state, self.localization_state_received = message.data, time.monotonic()

    def localization_loss_detail(self):
        now = time.monotonic()
        age = now-self.valid_received if self.valid_received is not None else float('inf')
        reason = 'localization_heartbeat_timeout' if not 0 <= age < 0.5 else 'localization_reported_invalid'
        state_age = now-self.localization_state_received if self.localization_state_received is not None else float('inf')
        return (f'reason={reason} validity_age={age:.2f}s; latest_state_age={state_age:.2f}s '
                f'latest_mapper_{self.localization_state}')

    def watchdog(self):
        self.process_goal_inputs()
        if not self.localized() and (self.goal_handle is not None or self.goal_pending or self.waiting_goal is not None):
            if not self.route_paused:
                self.pause_for_localization()
        self.try_automatic_resume()
        if self.enable_query is not None and time.monotonic()-self.enable_query[2] > 2.0:
            future,_,_ = self.enable_query
            self.enable_query = None
            self.motion_state.remove_pending_request(future)
            self.defer_dispatch('motion bridge state query timed out')
        # Like Nav2's waypoint follower, drive the authorized queue in a loop.
        # A single result callback must not be the only chance to send a tail.
        self.check_motion_state()

    def reset_dispatch_wait(self):
        self.dispatch_retry_at = 0.0
        self.dispatch_wait_reason = ''

    def defer_dispatch(self, reason):
        self.dispatch_retry_at = time.monotonic()+0.5
        if reason != self.dispatch_wait_reason:
            self.dispatch_wait_reason = reason
            self.report(f'Waypoint dispatch waiting: {reason}; route retained; automatic retry')

    def pause_for_localization(self):
        # Only an already executing, explicitly enabled route grants recovery
        # authority. A collected route or bootstrap can never start itself.
        recover_running = (self.auto_resume_enabled and self.mode == 'navigation' and
                           self.route_started and not self.route_paused and
                           (self.goal_handle is not None or self.goal_pending or
                            self.inflight_waypoint is not None or self.enable_query is not None or
                            (self.completed_waypoints > 0 and self.waiting_goal is not None)))
        self.reset_dispatch_wait()
        self.goal_generation += 1
        self.route_started = False
        self.route_paused = True
        self.route_pause_reason = 'localization'
        self.pause_disable_confirmed = False
        self.auto_resume = (dict(generation=self.goal_generation, motion_generation=self.motion_generation,
            started=time.monotonic(), baseline_epoch=self.recovery_epoch, proof_epoch=None,
            stable_since=None, stage='waiting', clears={}, cleared_at=None,
            pending_revalidation_epoch=None, last_stale_request_epoch=-1,
            last_revalidation_at=float('-inf'), proof_rejection='')
            if recover_running else None)
        if self.auto_resume is not None:
            self.last_auto_resume_revocation = ''
        self.localization_pause_detail = self.localization_loss_detail()
        if self.inflight_waypoint is not None:
            self.waypoints.appendleft(self.inflight_waypoint)
            self.inflight_waypoint = None
        if self.enable_query is not None:
            future,_,_ = self.enable_query
            self.enable_query = None
            self.motion_state.remove_pending_request(future)
        if self.goal_pending:
            self.cancel_requested = True
        self.disable_paused_bridge()
        self.cancel_active_goal()
        if self.auto_resume is not None:
            self.recover_localization.publish(Empty())
            self.auto_resume['last_revalidation_at'] = time.monotonic()
        self.report('Route paused: live localization lost; '+self.localization_pause_detail+
                    ('; waypoints retained; automatic resume awaits verified recovery, stable TF and cleared costmaps'
                     if self.auto_resume is not None else
                     '; waypoints retained; enable motion after localization recovers'))

    def disable_paused_bridge(self):
        # Canceling an action is asynchronous. Confirm that the real bridge
        # is disabled as well before any later recovery can authorize motion.
        self.pause_disable_confirmed = False
        if self.parameters.service_is_ready() and self.pause_disable_future is None:
            request = SetParameters.Request()
            request.parameters = [Parameter('enable_control',value=False).to_parameter_msg()]
            future = self.parameters.call_async(request)
            self.pause_disable_future = future
            generation = self.goal_generation
            def disabled(result):
                if self.pause_disable_future is result:
                    self.pause_disable_future = None
                if generation != self.goal_generation:
                    return
                try:
                    results = result.result().results
                    if len(results)!=1 or not results[0].successful:
                        self.report('Route paused; motion bridge disable rejected; action cancellation requested')
                    else:
                        self.pause_disable_confirmed = True
                except Exception as error:
                    self.report(f'Route paused; motion bridge disable failed: {error}; action cancellation requested')
            future.add_done_callback(disabled)

    def validate_recovered_route(self, require_costmaps=True):
        """Require both the retained target and the recovered body to be free."""
        if require_costmaps:
            self.validate_goal(self.waiting_goal)
        else:
            self.validate_map_goal(self.waiting_goal)
        topics = ('/map', '/global_costmap/costmap', '/local_costmap/costmap') if require_costmaps else ('/map',)
        for topic in topics:
            grid, _ = self.grids[topic]
            transform = self.buffer.lookup_transform(grid.header.frame_id,'base_footprint',Time())
            age = (self.get_clock().now()-Time.from_msg(transform.header.stamp)).nanoseconds/1e9
            if not -0.1 <= age <= .5:
                raise ValueError(f'{topic}: recovered robot TF stale age={age:.3f}s')
            xy = [transform.transform.translation.x, transform.transform.translation.y]
            cell = grid_cell(grid, xy)
            if cell is None:
                raise ValueError(f'{topic}: recovered robot XY=({xy[0]:.3f},{xy[1]:.3f}) outside grid')
            value = grid.data[cell[1]*grid.info.width+cell[0]]
            if value < 0 or value >= 99:
                raise ValueError(f'{topic}: recovered robot XY=({xy[0]:.3f},{xy[1]:.3f}) '
                                 f'cell={cell} value={value} is not free')

    def try_automatic_resume(self):
        intent = self.auto_resume
        if intent is None:
            return
        if (intent['generation'] != self.goal_generation or intent['motion_generation'] != self.motion_generation or
                not self.route_paused or self.route_pause_reason != 'localization' or not self.waypoints):
            self.clear_auto_resume()
            return
        now = time.monotonic()
        if now-intent['started'] > self.auto_resume_timeout:
            self.clear_auto_resume('recovery timeout')
            self.report('Automatic recovery wait expired; route retained; explicit enable required')
            return
        self.request_queued_revalidation(intent)
        if not self.localized():
            intent['stable_since'] = None
            if intent['stage'] == 'enabling':
                self.clear_auto_resume()
                self.report('Automatic resume stopped: localization lost during enable; explicit enable required')
            elif intent['proof_epoch'] is not None:
                # A second loss invalidates proof from the first recovery.
                # In particular a heartbeat gap needs a new mapper request
                # even when its own sensor validity never became false.
                intent.update(proof_epoch=None, baseline_epoch=self.recovery_epoch,
                              stage='waiting', clears={}, cleared_at=None)
                self.recover_localization.publish(Empty())
                intent['last_revalidation_at'] = now
            self.report_auto_wait('localization_unavailable', self.localization_loss_detail())
            return
        if intent['proof_epoch'] is None:
            self.report_auto_wait('recovery_proof',
                f'{intent.get("proof_rejection") or self.recovery_detail}; '
                f'queued_revalidation_epoch={intent.get("pending_revalidation_epoch")}')
            return
        if not self.pause_disable_confirmed or self.pause_disable_future is not None:
            self.report_auto_wait('bridge_disable', f'confirmed={self.pause_disable_confirmed} '
                f'pending={self.pause_disable_future is not None}')
            return
        if self.goal_handle is not None or self.goal_pending or self.cancelling:
            self.report_auto_wait('action_cancel', f'handle={self.goal_handle is not None} '
                f'goal_pending={self.goal_pending} cancelling={self.cancelling}')
            return
        if not self.action.server_is_ready():
            self.report_auto_wait('nav2_action_unavailable', self.startup_status)
            return
        try:
            # Old rolling grids can contain ghosts at the previous pose.
            # Clear them after the static map/TF gate, then validate all NEW
            # costmaps before restoring any movement authority.
            self.validate_recovered_route(require_costmaps=intent['stage'] in ('refreshing', 'enabling'))
        except (ValueError, TransformException, KeyError) as error:
            intent['stable_since'] = None
            text = str(error)
            topic = next((topic for topic in ('/global_costmap/costmap', '/local_costmap/costmap', '/map')
                          if topic in text), '')
            category = ('tf' if isinstance(error, TransformException) or 'TF' in text else
                        'body' if 'recovered robot' in text else 'goal_or_grid')
            self.report_auto_wait(f'validation:{category}:{topic}', text)
            return
        if intent['stable_since'] is None:
            intent['stable_since'] = now
            self.report_auto_wait('stabilizing', f'required={self.auto_resume_stable:.1f}s')
            return
        if now-intent['stable_since'] < self.auto_resume_stable:
            self.report_auto_wait('stabilizing', f'stable_age={now-intent["stable_since"]:.2f}s '
                                  f'required={self.auto_resume_stable:.1f}s')
            return
        if intent['stage'] == 'waiting':
            if not all(client.service_is_ready() for client in self.costmap_clear.values()):
                missing = [name for name,client in self.costmap_clear.items() if not client.service_is_ready()]
                self.report_auto_wait('clear_services', f'unavailable={missing}; explicit enable remains available')
                return
            intent['stage'] = 'clearing'
            try:
                for name, client in self.costmap_clear.items():
                    future = client.call_async(self.clear_type.Request())
                    intent['clears'][name] = future
            except Exception as error:
                self.clear_auto_resume()
                self.report(f'Automatic resume stopped: cannot clear costmaps: {error}; explicit enable required')
                return
            self.report('Verified localization recovery; clearing both Nav2 costmaps before route resume')
            return
        if intent['stage'] == 'clearing':
            if not all(future.done() for future in intent['clears'].values()):
                self.report_auto_wait('costmap_clear',
                    f'completed={[(name,future.done()) for name,future in intent["clears"].items()]}')
                return
            try:
                for future in intent['clears'].values():
                    if future.result() is None:
                        raise ValueError('missing costmap clear response')
            except Exception as error:
                self.clear_auto_resume()
                self.report(f'Automatic resume stopped: costmap clear failed: {error}; explicit enable required')
                return
            intent['stage'] = 'refreshing'
            intent['cleared_at'] = now
            intent['cleared_stamp'] = self.get_clock().now().nanoseconds
            return
        if intent['stage'] == 'refreshing':
            for topic in ('/global_costmap/costmap', '/local_costmap/costmap'):
                grid, received = self.grids[topic]
                if (received <= intent['cleared_at'] or
                        Time.from_msg(grid.header.stamp).nanoseconds < intent['cleared_stamp']):
                    grid_age = (self.get_clock().now()-Time.from_msg(grid.header.stamp)).nanoseconds/1e9
                    self.report_auto_wait('costmap_refresh:'+topic,
                        f'{topic} receipt_age={now-received:.3f}s header_age={grid_age:.3f}s; '
                        'waiting for a grid produced after both clear responses')
                    return
            intent['stage'] = 'enabling'
            self.on_enable(Bool(data=True), automatic=True)
        elif intent['stage'] == 'enabling':
            self.report_auto_wait('bridge_enable', 'waiting for parameter acknowledgment; route remains paused')

    def on_save(self,message):
        if self.mode != 'mapping':
            self.report('Save rejected: switch to mapping mode')
            return
        if not self.save.service_is_ready():
            self.report('3D map save service unavailable')
            return
        future = self.save.call_async(Trigger.Request())
        def done(result):
            try:
                response = result.result()
                self.report(f'Save success={response.success}: {response.message}')
            except Exception as error:
                self.report(f'Save failed: {error}')
        future.add_done_callback(done)

    def on_enable(self,message,automatic=False):
        intent = self.auto_resume if automatic else None
        if automatic and intent is None:
            return
        if message.data and self.goal_inputs:
            self.report('Enable deferred: 目标正在等待坐标转换，请等航点编号出现后再启用运动')
            return
        if message.data and self.waypoint_edit is not None:
            self.report(f'Enable rejected: 正在替换航点 #{self.waypoint_edit}，请先在 Foxglove 重新选点')
            return
        if not automatic:
            self.clear_auto_resume('manual enable' if message.data else 'manual disable')
            if message.data:
                self.last_auto_resume_revocation = ''
            self.motion_generation += 1
        generation = self.motion_generation
        route_generation = self.goal_generation
        enabled = bool(message.data)
        start_route = enabled and self.waiting_goal is not None
        if not enabled:
            # Cancellation must still work if the parameter service is down.
            self.on_cancel(Empty())
            route_generation = self.goal_generation
        if message.data and (self.mode != 'navigation' or not self.localized()):
            if automatic:
                self.clear_auto_resume()
            self.report('Enable rejected: navigation mode and live GICP localization required')
            return
        if enabled and self.pause_disable_future is not None:
            if automatic:
                self.clear_auto_resume()
            self.report('Enable deferred: waiting for paused motion to disable; enable again after it stops')
            return
        if enabled and not self.action.server_is_ready():
            if automatic:
                self.clear_auto_resume()
            self.report(f'Enable rejected: Nav2 NavigateToPose action unavailable; {self.startup_status}')
            return
        if enabled and start_route:
            try:
                self.preflight_waypoints()
            except ValueError as error:
                if automatic:
                    self.clear_auto_resume('static waypoint preflight failed')
                self.report(f'Enable rejected: {error}; 路线保留，使用 routes.sh check / replace 编号修正')
                return
        if not self.parameters.service_is_ready():
            if automatic:
                self.clear_auto_resume()
            self.report('Motion bridge parameter service unavailable')
            return
        request = SetParameters.Request()
        request.parameters = [Parameter('enable_control',value=bool(message.data)).to_parameter_msg()]
        future = self.parameters.call_async(request)
        self.motion_requests.append(future)
        def done(result):
            self.motion_requests[:] = [pending for pending in self.motion_requests if pending is not result]
            if generation != self.motion_generation or route_generation != self.goal_generation:
                return
            if automatic and self.auto_resume is not intent:
                return
            try:
                results = result.result().results
                accepted = len(results)==1 and results[0].successful
                text = 'Motion enable=%s; parameter accepted=%s' % (enabled,accepted)
                if not accepted:
                    if automatic:
                        self.clear_auto_resume()
                    text += '; '+('; '.join(r.reason for r in results) or 'missing parameter result')
                elif start_route and self.waiting_goal is not None:
                    if not self.localized():
                        self.pause_for_localization()
                        return
                    try:
                        self.preflight_waypoints()
                    except ValueError as error:
                        self.clear_auto_resume('static waypoint preflight failed')
                        self.route_started = False
                        self.route_paused = True
                        self.route_pause_reason = 'validation'
                        self.report(f'Route start rejected: {error}; 路线保留，请修正标红航点')
                        return
                    if automatic:
                        try:
                            self.validate_recovered_route()
                        except (ValueError, TransformException, KeyError) as error:
                            self.clear_auto_resume()
                            self.report(f'Automatic resume stopped: {error}; route retained; explicit enable required')
                            return
                    if self.route_paused and self.route_pause_reason not in ('localization', 'manual_initialization'):
                        self.report(text+'; previous goal failed; fix route and send a new goal after cancelling, or tools.sh resume to retry; route paused')
                        return
                    self.route_paused = False
                    self.route_pause_reason = None
                    self.route_started = True
                    self.reset_dispatch_wait()
                    if automatic:
                        self.auto_resume = None
                        text += '; verified automatic localization recovery; retrying retained waypoint'
                    self.report(text)
                    self.check_motion_state()
                    return
                elif enabled and self.goal_handle is None and not self.goal_pending:
                    text += ('; previous goal failed; fix route and send a new goal' if self.last_goal_status==6
                             else '; no active navigation goal; select /goal_pose waypoints then enable motion to start')
                self.report(text)
            except Exception as error:
                if automatic:
                    self.clear_auto_resume()
                self.report(f'Motion parameter failed: {error}')
        future.add_done_callback(done)

    def on_cancel(self,message):
        self.discard_goal_inputs('取消导航/停止运动')
        self.clear_auto_resume('manual cancel')
        self.reset_dispatch_wait()
        self.goal_generation += 1
        self.route_paused = False
        self.route_pause_reason = None
        self.route_started = False
        if self.waiting_goal is not None:
            self.waypoints.clear()
            self.report('Queued navigation goal cancelled')
        if self.enable_query is not None:
            future,_,_ = self.enable_query
            self.enable_query = None
            self.motion_state.remove_pending_request(future)
        if self.goal_pending:
            self.cancel_requested = True
        self.cancel_active_goal()
        self.publish_waypoints()

    def cancel_active_goal(self):
        if self.goal_handle is not None and not self.cancelling:
            handle = self.goal_handle
            self.cancelling = True
            future = handle.cancel_goal_async()
            self.report('Navigation cancellation requested')
            future.add_done_callback(lambda f: self.report('Navigation cancel response received'))

    def on_resume(self,message,request_enable=False):
        self.clear_auto_resume('manual resume')
        if self.waypoint_edit is not None or self.goal_inputs or self.motion_requests or self.pause_disable_future is not None:
            self.report('Resume rejected: 航点替换、坐标转换或运动控制回执尚未完成')
            return False
        if not self.route_paused or not self.waypoints:
            self.report('No paused waypoint route to resume')
            return False
        if not self.localized():
            self.report('Resume rejected: live GICP localization required')
            return False
        try:
            self.preflight_waypoints()
        except ValueError as error:
            self.report(f'Resume rejected: {error}; 路线保留，使用 routes.sh replace 编号重新选点')
            return False
        self.route_paused = False
        self.route_pause_reason = None
        # CLI resume must wait for the enable acknowledgment before even the
        # watchdog may query/dispatch. Otherwise an in-flight false readback
        # made before enabling could arrive afterwards and undo the start.
        self.route_started = not request_enable
        self.reset_dispatch_wait()
        self.report('Retrying paused waypoint; remaining order preserved')
        if request_enable:
            # CLI resume explicitly authorizes enabling the retained route.
            # Do not issue a GetParameters query before the enable request: a
            # delayed pre-enable false reply could otherwise undo the start.
            self.on_enable(Bool(data=True))
        else:
            self.check_motion_state()
        return True

    def start_current_route(self,resume=False):
        """Explicit local commands reuse the same enable/dispatch safety path."""
        if self.goal_inputs or self.waypoint_edit is not None:
            raise ValueError('目标坐标转换或点位替换尚未完成；请先 routes.sh check')
        if self.route_paused and not resume:
            raise ValueError('当前路线已暂停，点位和完成记录已保留；请先 routes.sh check，确认后 routes.sh resume；run 不会自动重试失败点')
        if self.cancelling or self.pause_disable_future is not None:
            raise ValueError('正在等待导航取消或运动禁用回执；停止完成后再操作')
        if self.route_started and not self.route_paused:
            return dict(start_requested=False,already_running=True,
                        message='当前路线正在执行，未重启、未重复排队，继续按原顺序导航')
        if (self.motion_requests or self.inflight_waypoint is not None or self.goal_handle is not None or
                self.goal_pending or self.cancelling or self.enable_query is not None or
                self.pause_disable_future is not None or self.active_dispatch is not None):
            raise ValueError('正在等待导航取消或运动控制回执；请稍后 routes.sh check，停止完成后再操作')
        if not self.waypoints:
            raise ValueError('当前没有待执行点位；请 routes.sh load 路线名，再 routes.sh start；或 routes.sh run 路线名')
        if resume and not self.route_paused:
            raise ValueError('当前路线没有暂停；未开始的队列请使用 routes.sh start')
        self.preflight_waypoints()
        if not self.localized():
            raise ValueError('启动需要有效的实时 GICP 定位；队列保留，请定位恢复后再操作')
        if not self.action.server_is_ready() or not self.parameters.service_is_ready():
            raise ValueError('启动需要 Nav2 action 和运动桥参数服务就绪；队列保留')
        if resume:
            if not self.on_resume(Empty(),request_enable=True):
                raise ValueError('暂停路线尚不能恢复；请 routes.sh check 并查看 /operator/status')
        else:
            self.on_enable(Bool(data=True))
        return dict(start_requested=True,already_running=False,
                    message='已请求启用并继续当前队列；仍需运动桥回执、定位及代价地图检查，这不是开始或到达确认')

    def import_saved_route(self,document,start=False):
        if self.goal_inputs or self.waypoint_edit is not None:
            raise ValueError('目标坐标转换或点位替换尚未完成；请稍后 routes.sh check')
        route = validate_route(document,expected_map=self.route_map)
        same = not self.planned_route_overflow and route['waypoints'] == self.planned_route
        retained = (self.waypoints or self.inflight_waypoint is not None or self.goal_handle is not None or
                    self.goal_pending or self.cancelling or self.route_paused or self.route_started or
                    self.enable_query is not None or self.pause_disable_future is not None or
                    self.motion_requests or self.auto_resume is not None or self.active_dispatch is not None)
        completed = self.completed_waypoints == len(route['waypoints'])
        if same and (retained or (completed and not start)):
            result = (self.start_current_route() if start else
                      dict(start_requested=False,already_running=bool(self.route_started and not self.route_paused),
                           message='保存路线与当前路线一致；已复用现有队列，保留当前点、已完成点及暂停状态，未启用运动'))
            return dict(result,points=len(route['waypoints']),reused=True,
                        completed=self.completed_waypoints,queued=len(self.waypoints))
        if retained:
            raise ValueError('当前已有不同路线或正在等待控制回执；未替换点位。请先 routes.sh check；确需更换时 routes.sh stop，确认停止完成后再 load/run 新路线名')
        # Validate the complete import before touching the queue or history.
        poses = []
        for point in route['waypoints']:
            pose = PoseStamped()
            pose.header.frame_id = 'map'
            pose.header.stamp = self.get_clock().now().to_msg()
            p,q = pose.pose.position,pose.pose.orientation
            p.x,p.y,p.z = map(float,point['position'])
            q.x,q.y,q.z,q.w = map(float,point['orientation'])
            self.validate_map_goal(pose,require_free=False)
            poses.append(pose)
        if start:
            self.preflight_waypoints(enumerate(poses,1))
            if not self.localized():
                raise ValueError('启动需要有效的实时 GICP 定位；可先 load 路线，定位恢复后 start')
            if not self.action.server_is_ready() or not self.parameters.service_is_ready():
                raise ValueError('启动需要 Nav2 action 和运动桥参数服务就绪')
        self.clear_auto_resume('saved route loaded')
        self.goal_generation += 1
        self.motion_generation += 1
        self.waypoints = deque(enumerate(poses,1))
        self.planned_route = copy.deepcopy(route['waypoints'])
        self.planned_route_overflow = False
        self.waypoint_number = len(poses)
        self.completed_waypoints = 0
        self.last_goal_status = None
        self.cancel_requested = False
        self.last_auto_resume_revocation = ''
        self.route_paused = self.route_started = False
        self.route_pause_reason = None
        self.reset_dispatch_wait()
        self.report(f'Saved route loaded: {len(poses)} points; explicit enable required')
        if start:
            self.on_enable(Bool(data=True))
        return dict(points=len(poses),reused=False,start_requested=start,already_running=False,
                    message=('路线已加载并请求启用；仍需运动桥回执、定位及代价地图检查'
                             if start else '路线已加载，未启用运动；确认后使用 routes.sh start'))

    def on_waypoint(self,message):
        pose = PoseStamped()
        pose.header = copy.deepcopy(message.header)
        pose.pose.position = copy.deepcopy(message.point)
        pose.pose.orientation.w = 1.0
        self.on_goal(pose)

    @staticmethod
    def stored_waypoint(message):
        p,q = message.pose.position,message.pose.orientation
        return dict(position=[p.x,p.y,p.z],orientation=[q.x,q.y,q.z,q.w])

    def map_waypoint_info(self,number,message,active=False):
        p = message.pose.position
        xyz = [float(p.x),float(p.y),float(p.z)]
        info = dict(number=number,x=xyz[0],y=xyz[1],z=xyz[2],active=bool(active),
                    status='unavailable',value=None,cell=None,message='/map 尚未收到')
        if not all(math.isfinite(value) for value in xyz):
            info.update(x=None,y=None,z=None,status='invalid',message='目标坐标无效')
            return info
        if self.corridor is not None and not self.corridor.contains([xyz[:2]])[0]:
            info.update(status='outside',message='目标在已记录通行带外，不能导航进入地里')
            return info
        sample = self.grids.get('/map')
        if sample is None:
            return info
        grid,_ = sample
        try:
            if (message.header.frame_id != 'map' or grid.header.frame_id != 'map' or
                    not math.isfinite(grid.info.resolution) or grid.info.resolution <= 0 or
                    grid.info.width <= 0 or grid.info.height <= 0 or
                    len(grid.data) != grid.info.width*grid.info.height):
                raise ValueError('/map 栅格或目标坐标系无效')
            index = grid_cell(grid,xyz[:2])
            if index is None:
                info.update(status='outside',message='目标在 /map 范围外')
                return info
            value = int(grid.data[index[1]*grid.info.width+index[0]])
            status = ('unknown' if value == -1 else 'occupied' if value == 100 else
                      'clearance' if value == 99 else 'free' if 0 <= value < 99 else 'invalid')
            info.update(status=status,value=value,cell=list(index),message={
                'unknown':'目标在未知格', 'occupied':'目标格被地图标为障碍',
                'clearance':'目标格在障碍安全边界内', 'free':'静态目标格可用，路径尚需 Nav2 规划',
                'invalid':'/map 格值无效'}[status])
        except (ValueError,TypeError,OverflowError) as error:
            info.update(status='invalid',message=str(error))
        return info

    def waypoint_queue_info(self):
        entries = ([self.inflight_waypoint] if self.inflight_waypoint else []) + list(self.waypoints)
        current = self.inflight_waypoint[0] if self.inflight_waypoint else None
        return dict(current=current,completed=self.completed_waypoints,queued=len(self.waypoints),
                    paused=self.route_paused,started=self.route_started,editing=self.waypoint_edit,
                    pause_reason=getattr(self,'route_pause_reason',None),
                    last_goal_status=getattr(self,'last_goal_status',None),
                    entries=[self.map_waypoint_info(number,pose,number==current) for number,pose in entries])

    def preflight_waypoints(self,entries=None):
        """Check every remaining static target before enabling, not just point 1.

        This does not prove path connectivity or replace dispatch-time checks
        of the live global/local costmaps and the robot footprint.
        """
        entries = list(self.waypoints) if entries is None else list(entries)
        checks = [self.map_waypoint_info(number,pose) for number,pose in entries]
        bad = [item for item in checks if item['status'] != 'free']
        if bad:
            details = []
            for item in bad:
                xy = ('invalid' if item['x'] is None else f'{item["x"]:.2f},{item["y"]:.2f}')
                details.append(f'#{item["number"]} ({xy}) {item["message"]}; '
                               f'/map value={item["value"]} cell={item["cell"]}')
            raise ValueError('路线静态目标检查失败：'+' | '.join(details))
        return checks

    def ensure_waypoint_editable(self):
        if (self.route_started or self.inflight_waypoint is not None or
                self.goal_handle is not None or self.goal_pending or self.cancelling or
                self.enable_query is not None or self.pause_disable_future is not None or
                self.motion_requests or self.auto_resume is not None or self.active_dispatch is not None):
            raise ValueError('路线仍在执行或等待控制回执；只可替换尚未开始或已暂停的待执行航点')

    def arm_waypoint_replace(self,number):
        if type(number) is not int or number <= 0:
            raise ValueError('replace number 必须是正整数航点编号')
        if self.goal_inputs:
            raise ValueError('已有目标正在等待坐标转换，请稍后再替换')
        self.ensure_waypoint_editable()
        if not any(existing == number for existing,_ in self.waypoints):
            raise ValueError(f'航点 #{number} 不在待执行队列；不能替换已完成或正在执行的点')
        if number > len(self.planned_route):
            raise ValueError('完整路线历史不可用，无法安全同步替换与保存')
        self.clear_auto_resume('manual waypoint replacement')
        self.goal_generation += 1
        self.motion_generation += 1
        self.waypoint_edit = number
        self.report(f'准备替换航点 #{number}：在 Foxglove 设置一个新目标；其余点位保留，替换后不会自动运动')

    def replace_queued_waypoint(self,number,message):
        if self.waypoint_edit != number:
            raise ValueError('航点替换已被撤销；本次点击不会追加到队列')
        self.ensure_waypoint_editable()
        self.preflight_waypoints([(number,message)])
        if not any(existing == number for existing,_ in self.waypoints) or number > len(self.planned_route):
            raise ValueError('待替换航点或完整历史已改变；请重新选择替换编号')
        updated = deque((existing,copy.deepcopy(message) if existing == number else pose)
                        for existing,pose in self.waypoints)
        history = copy.deepcopy(self.planned_route)
        history[number-1] = self.stored_waypoint(message)
        self.goal_generation += 1
        self.motion_generation += 1
        self.waypoints,self.planned_route = updated,history
        self.waypoint_edit = None
        self.reset_dispatch_wait()
        self.report(f'已原位替换航点 #{number}；其余点位和完成记录保留。'
                    '请先 routes.sh check，暂停路线点“重试暂停路线”，未开始路线点“启用运动”')

    def on_route_command(self,message):
        """Atomically import a local-file plan, or snapshot its full history.

        Commands are volatile and deduplicated so a client's retry cannot
        start the same route twice. File IO lives in the CLI, not this node.
        """
        request_id = ''
        fingerprint = None
        try:
            if len(message.data.encode('utf-8')) > 131072:
                raise ValueError('Route command exceeds 128 KiB')
            request = json.loads(message.data)
            if not isinstance(request,dict):
                raise ValueError('Route command must be a JSON object')
            raw_id = request.get('request_id','')
            # Error replies must remain serializable even for NaN/list IDs.
            request_id = raw_id if isinstance(raw_id,str) else ''
            if not request_id or str(UUID(request_id)) != request_id:
                raise ValueError('Route command needs a canonical UUID request_id')
            fingerprint = hashlib.sha256(json.dumps(request,sort_keys=True,
                separators=(',',':'),allow_nan=False).encode()).hexdigest()
            previous = self.route_requests.get(request_id)
            if previous is not None:
                if previous[0] != fingerprint:
                    raise ValueError('request_id was already used for a different command')
                self.route_results.publish(String(data=previous[1]))
                return
            command = request.get('command')
            if command not in ('snapshot','load','run','check','replace','start','stop','resume'):
                raise ValueError('Route command must be snapshot, load, run, check, replace, start, stop or resume')
            allowed = {'request_id','command'} | ({'route'} if command in ('load','run') else
                                                  {'number'} if command == 'replace' else set())
            if set(request) != allowed:
                raise ValueError('Unexpected or missing route command fields')
            if self.mode != 'navigation':
                raise ValueError('Route commands require navigation mode')
            if self.route_map is None and command in ('snapshot','load','run'):
                raise ValueError('Running map identity unavailable; restart navigation with a prepared map: '+self.route_map_error)
            if command == 'check':
                result = dict(request_id=request_id,success=True,queue=self.waypoint_queue_info(),
                              message='仅检查 /map 目标格；不代表路径可达，不改变队列和运动')
            elif command == 'replace':
                self.arm_waypoint_replace(request['number'])
                result = dict(request_id=request_id,success=True,editing=self.waypoint_edit,
                              message=f'请在 Foxglove 重新设置航点 #{self.waypoint_edit}；只替换该点，不自动开始')
            elif command == 'stop':
                self.on_enable(Bool(data=False))
                result = dict(request_id=request_id,success=True,stop_requested=True,
                              message='已请求禁用运动并取消当前队列；这是停止请求回执，请用 routes.sh check 核对，控制回执未完成前不能更换路线')
            elif command in ('start','resume'):
                result = dict(self.start_current_route(resume=command=='resume'),
                              request_id=request_id,success=True)
            elif command == 'snapshot':
                if self.goal_inputs or self.waypoint_edit is not None:
                    raise ValueError('目标坐标转换尚未完成，请稍后保存路线')
                if self.planned_route_overflow:
                    raise ValueError('Complete route exceeds the 100-point file limit; no partial route was saved')
                route = validate_route(dict(schema_version=1,map=self.route_map,
                    waypoints=self.planned_route),expected_map=self.route_map)
                result = dict(request_id=request_id,success=True,
                    message=f'Full route snapshot: {len(route["waypoints"])} points; motion unchanged',route=route)
            else:
                result = dict(self.import_saved_route(request['route'],start=command=='run'),
                              request_id=request_id,success=True)
        except (ValueError,TypeError,KeyError,OSError,RecursionError,OverflowError,TransformException) as error:
            result = dict(request_id=request_id,success=False,message=str(error))
        encoded = json.dumps(result,sort_keys=True,allow_nan=False)
        # Do not overwrite an earlier successful result on an ID collision.
        if request_id and fingerprint and request_id not in self.route_requests:
            self.route_requests[request_id] = (fingerprint,encoded)
            if len(self.route_requests)>128:
                del self.route_requests[next(iter(self.route_requests))]
        self.route_results.publish(String(data=encoded))

    def on_goal(self,message):
        if self.action is None:
            self.report('Goal rejected: navigation mode required')
            return
        replacement = self.waypoint_edit
        if replacement is not None and self.goal_inputs:
            self.report('Goal rejected: 替换目标正在等待坐标转换，请等待后再重新点选')
            return
        try:
            frame = goal_frame(message.header.frame_id)
            p,q = message.pose.position,message.pose.orientation
            pose_matrix([p.x,p.y,p.z],[q.x,q.y,q.z,q.w])
            if frame == 'odom':
                if not self.localized():
                    raise ValueError('odom 目标需要新鲜有效定位；请等待定位恢复，或将显示参考系设为 map')
                validate_odom_goal_time(message,self.get_clock().now().nanoseconds)
        except (ValueError,TypeError) as error:
            self.report(f'Goal rejected: {error}')
            return
        if replacement is None and len(self.goal_inputs)+len(self.waypoints)+int(self.inflight_waypoint is not None) >= 100:
            self.report('Goal rejected: waypoint queue limit is 100 (including pending frame conversions)')
            return
        if self.cancelling or (self.goal_pending and self.cancel_requested):
            self.report('Goal rejected: wait for current cancellation to finish')
            return
        # New user intent revokes prior automatic recovery before any TF wait.
        self.clear_auto_resume('new waypoint')
        message = copy.deepcopy(message)
        message.header.frame_id = frame
        self.goal_inputs.append(dict(message=message,received=time.monotonic(),reported=False,
                                     replace_number=replacement))
        self.process_goal_inputs()

    def discard_goal_inputs(self, reason):
        count = len(self.goal_inputs)
        self.goal_inputs.clear()
        self.waypoint_edit = None
        if count:
            self.report(f'已取消 {count} 个等待坐标转换的目标：{reason}')

    def process_goal_inputs(self):
        """Nonblocking exact-time TF retry; never substitutes latest for a stamp."""
        while self.goal_inputs:
            pending = self.goal_inputs[0]
            message = pending['message']
            if message.header.frame_id == 'odom':
                if time.monotonic()-pending['received'] >= GOAL_TF_WAIT_SECONDS:
                    self.goal_inputs.popleft()
                    self.report('Goal rejected: 等待 map <- odom TF 超时，未加入队列；请重新设置目标')
                    continue
                if not self.localized():
                    self.goal_inputs.popleft()
                    self.report('Goal rejected: 定位无效或过期，未转换 odom 目标，请恢复后重新设置')
                    continue
                try:
                    validate_odom_goal_time(message,self.get_clock().now().nanoseconds)
                    query = Time.from_msg(message.header.stamp)
                    transform = self.buffer.lookup_transform('map','odom',query)
                    message = odom_goal_to_map(message,transform,self.get_clock().now().nanoseconds)
                except TransformException as error:
                    if time.monotonic()-pending['received'] < GOAL_TF_WAIT_SECONDS:
                        if not pending['reported']:
                            pending['reported'] = True
                            self.report('目标等待对应时刻的 map <- odom TF；转换后按点击顺序加入队列')
                        return
                    self.goal_inputs.popleft()
                    self.report(f'Goal rejected: 等待 map <- odom TF 超时，未加入队列；{error}')
                    continue
                except (ValueError,TypeError) as error:
                    self.goal_inputs.popleft()
                    self.report(f'Goal rejected: {error}')
                    continue
                self.report('目标已按真实 TF 从 odom 转换到 map')
            self.goal_inputs.popleft()
            self.queue_map_goal(message,replace_number=pending.get('replace_number'))

    def queue_map_goal(self,message,replace_number=None):
        """Existing map/grid/enable checks, after optional input conversion."""
        if replace_number is not None:
            try:
                self.replace_queued_waypoint(replace_number,message)
            except (ValueError,TransformException) as error:
                self.report(f'Waypoint replacement rejected: {error}; 原航点保留，请重新选点')
            return
        try:
            p,q = message.pose.position,message.pose.orientation
            pose_matrix([p.x,p.y,p.z],[q.x,q.y,q.z,q.w])
        except ValueError as error:
            self.report(f'Goal rejected: {error}')
            return
        if self.cancelling or (self.goal_pending and self.cancel_requested):
            self.report('Goal rejected: wait for current cancellation to finish')
            return
        if len(self.waypoints) + int(self.inflight_waypoint is not None) >= 100:
            self.report('Goal rejected: waypoint queue limit is 100')
            return
        try:
            # Collect the user's exact map position even when its current
            # cell is blocked or unknown. Color in the 3D view is not a
            # traversability check; dispatch still checks every live grid.
            map_value = self.validate_map_goal(message,require_free=False)
        except (ValueError,TransformException) as error:
            self.report(f'Goal rejected: {error}')
            return
        self.clear_auto_resume('new waypoint')
        # New routes are collected until an explicit Enable, even if the
        # bridge remained enabled after the previous route completed.
        if not self.waypoints and self.inflight_waypoint is None:
            self.waypoint_number = self.completed_waypoints = 0
            self.planned_route = []
            self.planned_route_overflow = False
        self.waypoint_number += 1
        self.waypoints.append((self.waypoint_number,copy.deepcopy(message)))
        if len(self.planned_route)<100:
            self.planned_route.append(self.stored_waypoint(message))
        else:
            self.planned_route_overflow = True
        notice = (f'; BLOCKED/UNKNOWN: queued; execution requires a free goal cell (/map value={map_value}); '
                  f'使用 routes.sh replace {self.waypoint_number} 后重新选点'
                  if map_value < 0 or map_value >= 99 else '')
        self.report(f'Waypoint #{self.waypoint_number} appended at ({message.pose.position.x:.2f}, {message.pose.position.y:.2f}){notice}')
        if not self.localized():
            if not self.route_paused:
                self.pause_for_localization()
        elif self.route_started:
            self.check_motion_state()
        else:
            self.report('Goal queued; collect remaining /goal_pose waypoints, then enable motion once to start the route'+notice)

    def check_motion_state(self):
        if (not self.route_started or self.waiting_goal is None or self.route_paused or
                self.goal_handle is not None or self.goal_pending or self.cancelling):
            return
        if not self.localized():
            self.pause_for_localization()
            return
        if self.enable_query is not None or time.monotonic() < self.dispatch_retry_at:
            return
        if not self.motion_state.service_is_ready():
            self.defer_dispatch('motion bridge state service unavailable')
            return
        generation = self.goal_generation
        request = GetParameters.Request(names=['enable_control'])
        try:
            future = self.motion_state.call_async(request)
        except Exception as error:
            self.defer_dispatch(f'motion state query failed: {error}')
            return
        self.enable_query = (future,generation,time.monotonic())
        def done(result):
            if self.enable_query is None or self.enable_query[0] is not result:
                return
            self.enable_query = None
            if (generation != self.goal_generation or self.waiting_goal is None or
                    self.route_paused or not self.route_started):
                return
            try:
                values = result.result().values
                if len(values)!=1 or values[0].type!=Parameter.Type.BOOL.value:
                    raise ValueError('enable_control is not a boolean parameter')
                if not values[0].bool_value:
                    self.reset_dispatch_wait()
                    self.route_started = False
                    p = self.waiting_goal.pose.position
                    self.report(f'Goal queued at ({p.x:.2f}, {p.y:.2f}); motion disabled; enable motion to start Nav2')
                    return
            except Exception as error:
                self.defer_dispatch(f'motion state query failed: {error}')
                return
            self.send_waiting_goal()
        future.add_done_callback(done)

    def send_waiting_goal(self):
        message = self.waiting_goal
        if (message is None or not self.route_started or self.route_paused or
                self.goal_handle is not None or self.goal_pending or self.cancelling):
            return
        if not self.localized():
            self.pause_for_localization()
            return
        # A held waypoint may outlive a map update or localization correction.
        try:
            if not self.action.server_is_ready():
                raise DispatchNotReady('Nav2 NavigateToPose action unavailable')
            self.validate_goal(message)
        except (DispatchNotReady,TransformException) as error:
            self.defer_dispatch(str(error))
            return
        except ValueError as error:
            self.reset_dispatch_wait()
            self.route_paused = True
            self.route_started = False
            self.route_pause_reason = 'validation'
            self.report(f'Queued goal rejected on start: {error}; route paused; fix and publish /navigation/resume or cancel route')
            return
        self.reset_dispatch_wait()
        waypoint = self.waypoints.popleft()
        self.inflight_waypoint = waypoint
        dispatch = self.active_dispatch = object()
        generation = self.goal_generation
        p,q = message.pose.position,message.pose.orientation
        goal = self.goal_type.Goal()
        goal.pose = copy.deepcopy(message)
        # This is a fixed map waypoint, not a body-relative historical pose.
        # Normalize its planar orientation and use latest-time semantics.
        goal.pose.header.stamp = Time().to_msg()
        pose = planar_pose(pose_matrix([p.x,p.y,p.z],[q.x,q.y,q.z,q.w]))
        goal.pose.pose.position.z = 0.0
        yaw = quaternion_from_matrix(pose)
        goal.pose.pose.orientation.x,goal.pose.pose.orientation.y,goal.pose.pose.orientation.z,goal.pose.pose.orientation.w = map(float,yaw)
        goal.behavior_tree = '/opt/go2_project/go2_3d/navigate.xml'
        self.goal_pending,self.cancel_requested = True,False
        try:
            future = self.action.send_goal_async(goal)
        except Exception as error:
            self.active_dispatch = None
            self.goal_pending = False
            self.pause_waypoint(waypoint,generation)
            self.report(f'Nav2 goal request failed: {error}')
            return
        future.add_done_callback(lambda result: self.goal_response(result,goal.pose,waypoint,generation,dispatch))
        self.report(f'Map goal sent to Nav2 action: waypoint #{waypoint[0]}')

    def validate_map_goal(self,message,require_free=True):
        self.validate_corridor_goal(message)
        sample = self.grids.get('/map')
        if sample is None:
            raise ValueError('/map unavailable; wait for the saved map')
        grid,_ = sample
        if (grid.header.frame_id != 'map' or grid.info.resolution <= 0 or
                not grid.info.width or not grid.info.height or
                len(grid.data) != grid.info.width*grid.info.height):
            raise ValueError('/map invalid grid')
        index = grid_cell(grid,[message.pose.position.x,message.pose.position.y])
        if index is None:
            raise ValueError('/map: goal outside grid')
        value = grid.data[index[1]*grid.info.width+index[0]]
        if require_free and (value < 0 or value >= 99):
            raise ValueError(f'/map: goal cell={index} value={value} is not free')
        return value

    def validate_goal(self,message):
        self.validate_corridor_goal(message)
        tf = self.buffer.lookup_transform('map','base_footprint',Time())
        age = (self.get_clock().now()-Time.from_msg(tf.header.stamp)).nanoseconds/1e9
        if not -0.1 <= age <= 0.5:
            raise DispatchNotReady(f'map -> base_footprint TF stale ({age:.2f}s)')
        xy = [message.pose.position.x,message.pose.position.y]
        for topic in ('/map','/global_costmap/costmap','/local_costmap/costmap'):
            sample = self.grids.get(topic)
            if sample is None:
                raise DispatchNotReady(f'{topic} unavailable; wait for Nav2 active')
            grid,received = sample
            if topic != '/map' and time.monotonic()-received > 3.0:
                raise DispatchNotReady(f'{topic} stale; wait for live localization/costmaps')
            if (grid.info.resolution <= 0 or not grid.info.width or not grid.info.height or
                    len(grid.data) != grid.info.width*grid.info.height):
                raise ValueError(f'{topic} invalid grid')
            target = xy
            if grid.header.frame_id != 'map':
                tf = self.buffer.lookup_transform(grid.header.frame_id,'map',Time())
                t,q = tf.transform.translation,tf.transform.rotation
                target = (pose_matrix([t.x,t.y,t.z],[q.x,q.y,q.z,q.w])@[xy[0],xy[1],0.0,1.0])[:2]
            index = grid_cell(grid,target)
            if index is None:
                if topic == '/local_costmap/costmap':
                    # A rolling local window need not contain a distant map
                    # waypoint; Nav2 checks local obstacles along the path.
                    continue
                raise ValueError(f'{topic}: goal outside grid')
            value = grid.data[index[1]*grid.info.width+index[0]]
            if value < 0 or value >= 99:
                reason = 'unknown' if value < 0 else 'occupied' if value == 100 else 'inside obstacle clearance'
                raise ValueError(f'{topic}: goal ({xy[0]:.2f}, {xy[1]:.2f}) {reason}, cell={index} value={value}')

    def pause_waypoint(self,waypoint,generation):
        self.inflight_waypoint = None
        if generation == self.goal_generation:
            self.reset_dispatch_wait()
            self.clear_auto_resume('navigation failure')
            self.waypoints.appendleft(waypoint)
            self.route_paused = True
            self.route_started = False
            self.route_pause_reason = 'navigation'

    def goal_response(self,future,goal_pose,waypoint,generation,dispatch):
        if dispatch is not self.active_dispatch:
            return
        self.goal_pending = False
        try:
            handle = future.result()
            if not handle.accepted:
                self.active_dispatch = None
                self.clear_auto_resume('navigation rejected')
                self.pause_waypoint(waypoint,generation)
                self.report('Nav2 rejected goal; route paused; publish /navigation/resume to retry')
                if generation != self.goal_generation and self.route_started:
                    self.check_motion_state()
                return
            self.goal_handle = handle
            self.last_goal_status = None
            handle.get_result_async().add_done_callback(lambda result: self.goal_result(result,goal_pose,waypoint,generation,dispatch))
            self.report(f'Nav2 accepted goal: waypoint #{waypoint[0]}')
            if generation != self.goal_generation or self.cancel_requested:
                self.cancel_active_goal()
            elif not self.localized():
                self.pause_for_localization()
        except Exception as error:
            self.clear_auto_resume('navigation goal response failed')
            self.pause_waypoint(waypoint,generation)
            self.report(f'Nav2 goal request failed: {error}')
            if generation != self.goal_generation and self.route_started:
                self.check_motion_state()

    def goal_error_text(self,goal_pose):
        try:
            tf = self.buffer.lookup_transform('map','base_footprint',Time())
            age = (self.get_clock().now()-Time.from_msg(tf.header.stamp)).nanoseconds/1e9
            if not -0.1 <= age <= 0.5:
                return '; final map pose unavailable (stale TF)'
            p = tf.transform.translation
            error = math.hypot(p.x-goal_pose.pose.position.x,p.y-goal_pose.pose.position.y)
            return f'; final XY error={error:.3f}m; arrival radius={ARRIVAL_RADIUS:.2f}m; final heading unrestricted'
        except TransformException:
            return '; final map pose unavailable (TF lookup failed)'

    def goal_result(self,future,goal_pose,waypoint,generation,dispatch):
        # Cancellation may complete after a new route has been collected.
        # Only the request that still owns the slot can release it; a repeated
        # or delayed callback must not clear the next point's handle.
        if dispatch is not self.active_dispatch:
            return
        self.active_dispatch = None
        self.goal_handle = None
        self.cancelling = False
        self.inflight_waypoint = None
        try:
            status = future.result().status
        except Exception as error:
            self.clear_auto_resume('navigation result failed')
            self.pause_waypoint(waypoint,generation)
            self.report(f'Nav2 result failed: {error}')
            return
        self.last_goal_status = status
        if status not in (4,5):
            self.clear_auto_resume('navigation failed during localization pause')
        current = generation == self.goal_generation
        if current and status == 4:
            self.completed_waypoints += 1
        elif current:
            self.pause_waypoint(waypoint,generation)
        text = f'Nav2 goal completed: action status={status}'
        if status==4:
            text += ' (SUCCEEDED); reached waypoint'
        elif status==6:
            text += ' (ABORTED); no active goal; enabling motion does not retry the failed goal'
        elif status==5:
            text += (' (CANCELED); localization pause; waypoints retained'
                     if self.route_pause_reason == 'localization' else
                     ' (CANCELED); manual initial pose; waypoints retained'
                     if self.route_pause_reason == 'manual_initialization' else ' (CANCELED); route cancelled')
            if self.route_pause_reason == 'localization':
                text += '; '+self.localization_pause_detail
        text += f'; waypoint #{waypoint[0]}'
        if current and status==4:
            if not self.waypoints:
                self.route_started = False
                text += '; all queued waypoints completed'
            else:
                text += f'; next waypoint #{self.waypoints[0][0]}'
        elif current:
            text += '; previous goal failed; fix route and send a new goal after cancelling, or publish /navigation/resume to retry; route paused'
        # Diagnostics are optional: an unavailable final pose cannot undo a
        # successful action or put its completed waypoint back into the queue.
        try:
            text += self.goal_error_text(goal_pose)
        except Exception as error:
            text += f'; final map pose diagnostic unavailable: {error}'
        self.report(text)
        # The watchdog sends the next point, even if this callback cannot run
        # any further work. It also retries transient readiness loss.


def main():
    rclpy.init()
    node = Operator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

