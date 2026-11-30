// SPDX-License-Identifier: Apache-2.0
// Rotation-shim orchestration adapted from Navigation2 Humble.
// Copyright (c) 2021 Samsung Research America. See NOTICE and LICENSE.
#include <cmath>
#include <stdexcept>
#include "go2_navigation/stamped_path.hpp"
#include "nav2_rotation_shim_controller/nav2_rotation_shim_controller.hpp"
#include "tf2/utils.h"

namespace go2_navigation
{
class StampedRotationShimController
  : public nav2_rotation_shim_controller::RotationShimController
{
public:
  void configure(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, std::string name,
    std::shared_ptr<tf2_ros::Buffer> buffer,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap) override
  {
    RotationShimController::configure(parent, name, buffer, costmap);
    if (!primary_controller_) {
      throw std::runtime_error("Measured-time rotation shim could not load its primary controller");
    }
    RCLCPP_INFO(logger_,
      "Go2 measured-time rotation shim configured; turn_restrictions=disabled; "
      "official footprint collision checks retained");
  }

  geometry_msgs::msg::TwistStamped computeVelocityCommands(
    const geometry_msgs::msg::PoseStamped & pose,
    const geometry_msgs::msg::Twist & velocity,
    nav2_core::GoalChecker * goal_checker) override
  {
    // Keep the same age allowance as the project's Nav2 costmap. Never change
    // a TF/odometry timestamp or renew localization validity to satisfy a lookup.
    if (!validPose(pose.pose) || !usable_pose_stamp(clock_->now().nanoseconds(),
        rclcpp::Time(pose.header.stamp).nanoseconds(), 0.6))
    {
      throw nav2_core::PlannerException("Measured controller pose is stale or unstamped");
    }
    PathContext path_context;
    {
      auto * grid = costmap_ros_->getCostmap();
      std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> grid_lock(*grid->getMutex());
      std::lock_guard<std::mutex> path_lock(mutex_);
      path_context = pathContextAtPose(pose, goal_checker);
    }
    if (path_context.at_goal) {
      // Position arrival does not authorize any final-heading rotation.
      // ControllerServer's actual goal checker still decides completion.
      geometry_msgs::msg::TwistStamped stopped;
      stopped.header = pose.header;
      last_angular_vel_ = 0.0;
      in_rotation_ = false;
      return stopped;
    }
    const double robot_yaw = tf2::getYaw(pose.pose.orientation);
    if (path_updated_) {
      auto * costmap = costmap_ros_->getCostmap();
      std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> grid_lock(*costmap->getMutex());
      std::lock_guard<std::mutex> path_lock(mutex_);
      try {
        ForwardPathSample projection;
        const auto sample = sampledPathAhead(pose, goal_checker, projection);
        const double angle = heading_to_sample(pose.pose.position.x, pose.pose.position.y,
          robot_yaw, sample.pose.position.x, sample.pose.position.y);
        const double threshold = in_rotation_ ? angular_disengage_threshold_ : angular_dist_threshold_;
        if (std::abs(angle) > threshold) {
          if (!in_rotation_) {
            RCLCPP_INFO_THROTTLE(logger_, *clock_, 1000,
              "shim_enter angle=%.3f sample=(%.3f,%.3f) progress=%.3f remaining=%.3f lateral=%.3f",
              angle, sample.pose.position.x, sample.pose.position.y,
              projection.progress, projection.remaining, projection.lateral_distance);
          }
          in_rotation_ = true;
          // The official method retains acceleration limits and checks the
          // full swept footprint against the actual local costmap.
          auto command = brakingRotateCommand(angle, pose, velocity);
          last_angular_vel_ = command.twist.angular.z;
          return command;
        }
      } catch (const std::runtime_error & error) {
        RCLCPP_DEBUG(logger_, "Measured-time path alignment unavailable: %s", error.what());
      }
      path_updated_ = false;
    }
    if (in_rotation_) {
      RCLCPP_INFO_THROTTLE(logger_, *clock_, 1000,
        "shim_exit goal_bearing=%.3f local_bearing=%.3f; primary tracker resumes; last_yaw_command=%.3f",
        path_context.goal_bearing, path_context.local_bearing, last_angular_vel_);
    }
    in_rotation_ = false;
    auto command = primary_controller_->computeVelocityCommands(pose, velocity, goal_checker);
    last_angular_vel_ = command.twist.angular.z;
    return command;
  }

private:
  struct PathContext
  {
    bool at_goal = false;
    double goal_bearing = 0.0;
    double local_bearing = std::numeric_limits<double>::quiet_NaN();
  };

  static bool validPose(const geometry_msgs::msg::Pose & pose)
  {
    const auto & p = pose.position;
    const auto & q = pose.orientation;
    const double norm = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
      std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w) &&
      std::abs(norm - 1.0) <= 1e-3;
  }

  [[noreturn]] void rejectPath(const char * reason)
  {
    // With failure_tolerance=0, ControllerServer publishes zero on this
    // exception. Discard the old command model when path data is unusable.
    last_angular_vel_ = 0.0;
    in_rotation_ = false;
    throw nav2_core::PlannerException(reason);
  }

  PathContext pathContextAtPose(
    const geometry_msgs::msg::PoseStamped & pose, nav2_core::GoalChecker * goal_checker)
  {
    PathContext context;
    if (current_path_.poses.empty() || current_path_.header.frame_id.empty()) {
      throw nav2_core::PlannerException("Cannot track a path without poses and a frame");
    }
    geometry_msgs::msg::PoseStamped robot;
    if (!nav2_util::transformPoseInTargetFrame(
        pose, robot, *tf_, current_path_.header.frame_id, 0.05) || !validPose(robot.pose))
    {
      throw nav2_core::PlannerException("Path tracking needs measured-time path TF");
    }
    std::vector<PathPoint> points;
    points.reserve(current_path_.poses.size());
    for (const auto & point : current_path_.poses) {
      const auto & p = point.pose.position;
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        rejectPath("Path contains non-finite positions");
      }
      points.push_back({p.x, p.y, p.z});
    }
    const auto & goal = current_path_.poses.back().pose.position;
    geometry_msgs::msg::Pose tolerance;
    geometry_msgs::msg::Twist velocity_tolerance;
    context.at_goal = goal_checker->getTolerances(tolerance, velocity_tolerance) &&
      std::hypot(goal.x - robot.pose.position.x, goal.y - robot.pose.position.y) <= tolerance.position.x;
    if (context.at_goal) {
      return context;
    }
    const double yaw = tf2::getYaw(robot.pose.orientation);
    context.goal_bearing = heading_to_sample(robot.pose.position.x, robot.pose.position.y,
      yaw, goal.x, goal.y);
    const auto * grid = costmap_ros_->getCostmap();
    const double search_distance = std::max(2.0 * forward_sampling_distance_,
      0.5 * std::max(grid->getSizeInMetersX(), grid->getSizeInMetersY()));
    ForwardPathSample projection;
    if (sample_forward_path(points, robot.pose.position.x, robot.pose.position.y,
        forward_sampling_distance_, search_distance, projection) &&
      std::hypot(projection.point.x - robot.pose.position.x,
      projection.point.y - robot.pose.position.y) > 1e-6)
    {
      context.local_bearing = heading_to_sample(robot.pose.position.x, robot.pose.position.y,
        yaw, projection.point.x, projection.point.y);
    }
    // Optional diagnostics only. When the shim has no usable alignment
    // sample, the primary controller retains responsibility for path tracking.
    return context;
  }

  geometry_msgs::msg::TwistStamped brakingRotateCommand(
    double angle, const geometry_msgs::msg::PoseStamped & pose,
    const geometry_msgs::msg::Twist & velocity)
  {
    const double pose_age = std::clamp(
      static_cast<double>(clock_->now().nanoseconds() -
      rclcpp::Time(pose.header.stamp).nanoseconds()) / 1e9, 0.0, 0.6);
    // Change the target before the official method applies its acceleration
    // bound and footprint sweep. Never scale an already checked command.
    // The surrounding path/goal mutex also excludes dynamic parameter writes.
    struct RestoreLimit
    {
      double & target;
      double saved;
      ~RestoreLimit() {target = saved;}
    } restore{rotate_to_heading_angular_vel_, rotate_to_heading_angular_vel_};
    rotate_to_heading_angular_vel_ = braking_angular_speed(
      angle, restore.saved, max_angular_accel_, control_duration_ + pose_age);
    return computeRotateToHeadingCommand(angle, pose, velocity);
  }

  geometry_msgs::msg::PoseStamped sampledPathAhead(
    const geometry_msgs::msg::PoseStamped & robot_pose,
    nav2_core::GoalChecker * goal_checker, ForwardPathSample & projection)
  {
    if (current_path_.header.frame_id.empty()) {
      throw nav2_core::PlannerException("Path has no coordinate frame");
    }
    geometry_msgs::msg::PoseStamped robot_in_path;
    if (!nav2_util::transformPoseInTargetFrame(
        robot_pose, robot_in_path, *tf_, current_path_.header.frame_id, 0.05))
    {
      throw nav2_core::PlannerException("Robot transform unavailable at measured controller pose time");
    }
    std::vector<PathPoint> points;
    points.reserve(current_path_.poses.size());
    for (const auto & point : current_path_.poses) {
      points.push_back({point.pose.position.x, point.pose.position.y, point.pose.position.z});
    }
    geometry_msgs::msg::Pose goal_tolerance;
    geometry_msgs::msg::Twist velocity_tolerance;
    if (!points.empty() && goal_checker->getTolerances(goal_tolerance, velocity_tolerance) &&
      std::hypot(points.back().x - robot_in_path.pose.position.x,
      points.back().y - robot_in_path.pose.position.y) <= goal_tolerance.position.x)
    {
      throw nav2_core::PlannerException("Within XY goal tolerance; primary goal checker handles arrival");
    }
    const auto * grid = costmap_ros_->getCostmap();
    const double search_distance = std::max(2.0 * forward_sampling_distance_,
      0.5 * std::max(grid->getSizeInMetersX(), grid->getSizeInMetersY()));
    if (!sample_forward_path(points, robot_in_path.pose.position.x,
        robot_in_path.pose.position.y, forward_sampling_distance_, search_distance, projection) ||
      std::hypot(projection.point.x - robot_in_path.pose.position.x,
      projection.point.y - robot_in_path.pose.position.y) <= 1e-6)
    {
      throw nav2_core::PlannerException("No alignment direction; primary controller handles this path");
    }
    geometry_msgs::msg::PoseStamped point;
    point.header = current_path_.header;
    point.pose.position.x = projection.point.x;
    point.pose.position.y = projection.point.y;
    point.pose.position.z = projection.point.z;
    point.pose.orientation.w = 1.0;
    return atMeasuredPoseTime(point, robot_pose);
  }

  geometry_msgs::msg::PoseStamped atMeasuredPoseTime(
    geometry_msgs::msg::PoseStamped point,
    const geometry_msgs::msg::PoseStamped & robot_pose)
  {
    // Upstream sampling writes now(); override that sample time only. Both
    // the robot pose and map point must refer to the SAME measured instant.
    point.header.stamp = robot_pose.header.stamp;
    geometry_msgs::msg::PoseStamped result;
    if (!nav2_util::transformPoseInTargetFrame(
        point, result, *tf_, robot_pose.header.frame_id, 0.05))
    {
      throw nav2_core::PlannerException("Path transform unavailable at measured controller pose time");
    }
    return result;
  }
};
}  // namespace go2_navigation

PLUGINLIB_EXPORT_CLASS(go2_navigation::StampedRotationShimController, nav2_core::Controller)
