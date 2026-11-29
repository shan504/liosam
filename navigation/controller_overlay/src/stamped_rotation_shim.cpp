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
    RCLCPP_INFO(logger_, "Go2 measured-time rotation shim configured; official footprint collision checks retained");
  }

  geometry_msgs::msg::TwistStamped computeVelocityCommands(
    const geometry_msgs::msg::PoseStamped & pose,
    const geometry_msgs::msg::Twist & velocity,
    nav2_core::GoalChecker * goal_checker) override
  {
    // Keep the same age allowance as the project's Nav2 costmap. Never change
    // a TF/odometry timestamp or renew localization validity to satisfy a lookup.
    if (!usable_pose_stamp(clock_->now().nanoseconds(),
        rclcpp::Time(pose.header.stamp).nanoseconds(), 0.6))
    {
      throw nav2_core::PlannerException("Measured controller pose is stale or unstamped");
    }
    const double robot_yaw = tf2::getYaw(pose.pose.orientation);
    if (rotate_to_goal_heading_) {
      std::lock_guard<std::mutex> guard(mutex_);
      try {
        const auto target = atMeasuredPoseTime(getSampledPathGoal(), pose);
        geometry_msgs::msg::Pose tolerance;
        geometry_msgs::msg::Twist velocity_tolerance;
        goal_checker->getTolerances(tolerance, velocity_tolerance);
        position_goal_checker_->setXYGoalTolerance(tolerance.position.x);
        if (position_goal_checker_->isGoalReached(pose.pose, target.pose, velocity))
        {
          const double angle = angles::shortest_angular_distance(
            robot_yaw, tf2::getYaw(target.pose.orientation));
          auto command = computeRotateToHeadingCommand(angle, pose, velocity);
          last_angular_vel_ = command.twist.angular.z;
          return command;
        }
      } catch (const std::runtime_error & error) {
        RCLCPP_DEBUG(logger_, "Measured-time goal alignment unavailable: %s", error.what());
      }
    }
    if (path_updated_) {
      auto * costmap = costmap_ros_->getCostmap();
      std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> grid_lock(*costmap->getMutex());
      std::lock_guard<std::mutex> path_lock(mutex_);
      try {
        const auto sample = atMeasuredPoseTime(getSampledPathPt(), pose);
        const double angle = heading_to_sample(pose.pose.position.x, pose.pose.position.y,
          robot_yaw, sample.pose.position.x, sample.pose.position.y);
        const double threshold = in_rotation_ ? angular_disengage_threshold_ : angular_dist_threshold_;
        if (std::abs(angle) > threshold) {
          in_rotation_ = true;
          // The official method retains acceleration limits and checks the
          // full swept footprint against the actual local costmap.
          auto command = computeRotateToHeadingCommand(angle, pose, velocity);
          last_angular_vel_ = command.twist.angular.z;
          return command;
        }
      } catch (const std::runtime_error & error) {
        RCLCPP_DEBUG(logger_, "Measured-time path alignment unavailable: %s", error.what());
      }
      path_updated_ = false;
    }
    in_rotation_ = false;
    auto command = primary_controller_->computeVelocityCommands(pose, velocity, goal_checker);
    last_angular_vel_ = command.twist.angular.z;
    return command;
  }

private:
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
