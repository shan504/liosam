"""Shared navigation limits and the dedicated path-alignment turn rate."""
import math

LINEAR_SPEED = 0.40
TRACKING_YAW_SPEED = 1.20
# Wider turning trial requested after weak yaw response in the field.
# DWB/shim must validate the stronger turn before it reaches the bridge.
PATH_TURN_SPEED = 1.20
YAW_SPEED = PATH_TURN_SPEED
LINEAR_ACCELERATION = 0.40
YAW_ACCELERATION = 1.60
TRAJECTORY_TIME = 1.20
# Restore the original shan504/go2 forward policy. The field run with seven
# samples selected weak forward commands and repeatedly made no progress.
FORWARD_SAMPLES = 2
# Keep the strong turn limit, but also sample gentle road curvature. Seven
# samples offered only straight or >=0.4 rad/s near rest: at 0.30 m/s that
# jumps from a straight line to a 0.75 m radius. The field log alternated
# these choices while the body repeatedly reached the corridor boundary.
# 31 samples add 0.08 rad/s (3.75 m radius) without lowering the 1.20 limit.
# Reachability and the joint XY/yaw minimum still reject ineffective pure
# turns; a small yaw while moving forward remains a valid tracking command.
ANGULAR_SAMPLES = 31
OSCILLATION_RESET_TIME = 2.0
ARRIVAL_RADIUS = 0.30
PATH_HEADING_THRESHOLD = 0.35
PATH_HEADING_RELEASE = 0.20
PATH_LOOKAHEAD = 0.60
PROGRESS_ANGLE = 0.20


def configure_navigation(nav):
    controller = nav['controller_server']['ros__parameters']
    # A controller failure must stop this FollowPath attempt and return to the
    # bounded Wait/replan BT, even if the SDK preset tolerates failures forever.
    controller['failure_tolerance'] = 0.0
    follow = controller['FollowPath']
    # Align against a sample measured forward from the robot's current path
    # projection, not from the possibly stale plan start. A 0.60m lookahead
    # also avoids reacting to every short grid corner during a 0.40m/s patrol.
    # True heading changes still use the shim's full footprint collision check.
    follow.update(plugin='go2_navigation::StampedRotationShimController',
                  primary_controller='dwb_core::DWBLocalPlanner',
                  angular_dist_threshold=PATH_HEADING_THRESHOLD,
                  angular_disengage_threshold=PATH_HEADING_RELEASE,
                  forward_sampling_distance=PATH_LOOKAHEAD,
                  rotate_to_heading_angular_vel=PATH_TURN_SPEED,
                  max_angular_accel=YAW_ACCELERATION,
                  simulate_ahead_time=1.0, rotate_to_goal_heading=False,
                  closed_loop=False)
    # Recognize actual heading progress instead of mistaking an in-place
    # turn for a positional stall, independently of the requested turn rate.
    # A genuinely stationary robot still fails after the same 10s deadline.
    controller['progress_checker'].update(
        plugin='nav2_controller::PoseProgressChecker',
        required_movement_radius=0.10, required_movement_angle=PROGRESS_ANGLE,
        movement_time_allowance=10.0)
    # StandardTrajectoryGenerator samples across sim_time, rather than one
    # controller tick. From rest, 0.4 * 1.2 reaches the requested 0.40m/s.
    # Two X samples retain 0 for turns and 0.40 for forward trajectories.
    # Keep min_vel_x at zero: raising it would forbid in-place turns.
    # All candidates still pass DWB's real footprint collision checks.
    # Do not clamp a planned slow command upward in the actuator bridge.
    follow.update(min_vel_x=0.0, max_vel_x=LINEAR_SPEED,
                  min_vel_y=0.0, max_vel_y=0.0, max_vel_theta=TRACKING_YAW_SPEED,
                  # Humble tests these two minima together. Exclude almost
                  # stationary pure turns (including floating-point near-zero
                  # samples), while allowing X=0 turns and straight X=0.40.
                  # This does not impose a minimum at the actuator/stop path.
                  min_speed_xy=0.01, max_speed_xy=LINEAR_SPEED,
                  min_speed_theta=0.10, vx_samples=FORWARD_SAMPLES, vy_samples=1,
                  vtheta_samples=ANGULAR_SAMPLES, debug_trajectory_details=True,
                  trajectory_generator_name='dwb_plugins::StandardTrajectoryGenerator',
                  limit_vel_cmd_in_traj=False, sim_time=TRAJECTORY_TIME,
                  acc_lim_x=LINEAR_ACCELERATION, acc_lim_y=LINEAR_ACCELERATION,
                  acc_lim_theta=YAW_ACCELERATION,
                  decel_lim_x=-LINEAR_ACCELERATION, decel_lim_y=-LINEAR_ACCELERATION,
                  decel_lim_theta=-YAW_ACCELERATION)
    # The field log shows collision rejection in one direction and an
    # Oscillation lock in the other. Retain the critic, but let it reconsider
    # directions after 2s even when physical motion is too small to reset it.
    # This clears no obstacle and grants no motion authority.
    follow['Oscillation.oscillation_reset_dist'] = 0.05
    follow['Oscillation.oscillation_reset_angle'] = 0.20
    follow['Oscillation.oscillation_reset_time'] = OSCILLATION_RESET_TIME
    # Patrol waypoints mean reaching a location; the user does not require a
    # final heading. SimpleGoalChecker uses shortest-angle yaw errors in [-pi,
    # pi], so pi accepts every heading. Still check current XY on every call.
    goal_checker = nav['controller_server']['ros__parameters']['general_goal_checker']
    goal_checker.update(xy_goal_tolerance=ARRIVAL_RADIUS,
                        yaw_goal_tolerance=math.pi, stateful=False)
    follow['xy_goal_tolerance'] = goal_checker['xy_goal_tolerance']
    # RotateToGoal latches its own near-goal state and forbids translation.
    # Position-only waypoints do not need that terminal rotation stage.
    follow['critics'] = [name for name in follow['critics'] if name != 'RotateToGoal']
    smoother = nav['velocity_smoother']['ros__parameters']
    smoother.update(smoothing_frequency=20.0, feedback='OPEN_LOOP',
                    max_velocity=[LINEAR_SPEED, 0.0, YAW_SPEED],
                    min_velocity=[0.0, 0.0, -YAW_SPEED],
                    max_accel=[LINEAR_ACCELERATION, LINEAR_ACCELERATION, YAW_ACCELERATION],
                    max_decel=[-LINEAR_ACCELERATION, -LINEAR_ACCELERATION, -YAW_ACCELERATION])
