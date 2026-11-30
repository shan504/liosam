// Test-only ROS interface fixture. This is NOT a substitute for compiling
// against real Humble headers; it executes our production override with a TF
// cache ending at measured time and records calls into official-base methods.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#define RCLCPP_INFO(...) ((void)0)
#define RCLCPP_INFO_THROTTLE(...) ((void)0)
#define RCLCPP_WARN_THROTTLE(...) ((void)0)
#define RCLCPP_DEBUG(...) ((void)0)
#define PLUGINLIB_EXPORT_CLASS(...)

namespace builtin_interfaces { namespace msg {
struct Time { int32_t sec=0; uint32_t nanosec=0; };
}}
namespace geometry_msgs { namespace msg {
struct Header { builtin_interfaces::msg::Time stamp; std::string frame_id; };
struct Point { double x=0., y=0., z=0.; };
struct Quaternion { double x=0., y=0., z=0., w=1.; };
struct Pose { Point position; Quaternion orientation; };
struct PoseStamped { Header header; Pose pose; };
struct Twist { Point linear; Point angular; };
struct TwistStamped { Header header; Twist twist; };
}}
namespace nav_msgs { namespace msg {
struct Path {geometry_msgs::msg::Header header; std::vector<geometry_msgs::msg::PoseStamped> poses;};
}}
namespace rclcpp {
struct Time {
  explicit Time(builtin_interfaces::msg::Time t): value(int64_t(t.sec)*1000000000LL+t.nanosec) {}
  explicit Time(int64_t t): value(t) {}
  int64_t nanoseconds() const {return value;}
  int64_t value;
};
struct Clock {
  using SharedPtr=std::shared_ptr<Clock>;
  Time now() const {return Time(100000000000LL);}
};
struct Logger {};
}
namespace rclcpp_lifecycle {
struct LifecycleNode {using WeakPtr=std::weak_ptr<LifecycleNode>;};
}
namespace tf2_ros {
struct Buffer {
  int64_t available=99750000000LL, requested=0;
  double map_x=0., map_y=0., map_z=0., map_yaw=0.;
  double sample_z=0.;
  std::vector<int64_t> requests;
};
}
namespace tf2 {
inline double getYaw(geometry_msgs::msg::Quaternion q) {
  return std::atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z));
}
}
namespace angles {
inline double shortest_angular_distance(double from, double to) {
  return std::atan2(std::sin(to-from),std::cos(to-from));
}
}
namespace nav2_costmap_2d {
struct Costmap2D {
  using mutex_t=std::mutex;
  mutex_t lock;
  mutex_t * getMutex() {return &lock;}
  double getSizeInMetersX() const {return 4.;}
  double getSizeInMetersY() const {return 4.;}
};
struct Costmap2DROS {
  Costmap2D grid;
  Costmap2D * getCostmap() {return &grid;}
};
}
namespace nav2_core {
struct PlannerException: std::runtime_error {using std::runtime_error::runtime_error;};
struct GoalChecker {
  bool getTolerances(geometry_msgs::msg::Pose & tolerance, geometry_msgs::msg::Twist &) {
    tolerance.position.x=0.3; return true;
  }
};
struct Controller {
  using Ptr=std::unique_ptr<Controller>;
  virtual ~Controller()=default;
  virtual void configure(const rclcpp_lifecycle::LifecycleNode::WeakPtr &, std::string,
    std::shared_ptr<tf2_ros::Buffer>, std::shared_ptr<nav2_costmap_2d::Costmap2DROS>) {}
  virtual geometry_msgs::msg::TwistStamped computeVelocityCommands(
    const geometry_msgs::msg::PoseStamped &, const geometry_msgs::msg::Twist &, GoalChecker *)=0;
};
}
namespace nav2_util {
inline bool transformPoseInTargetFrame(const geometry_msgs::msg::PoseStamped & input,
  geometry_msgs::msg::PoseStamped & output, tf2_ros::Buffer & buffer,
  const std::string & frame, double) {
  buffer.requested=rclcpp::Time(input.header.stamp).nanoseconds();
  buffer.requests.push_back(buffer.requested);
  if(buffer.requested>buffer.available) return false;
  output=input; output.header.frame_id=frame;
  if (frame==input.header.frame_id) return true;
  const double c=std::cos(buffer.map_yaw), s=std::sin(buffer.map_yaw);
  const double x=input.pose.position.x, y=input.pose.position.y;
  double yaw=tf2::getYaw(input.pose.orientation);
  if(input.header.frame_id=="odom" && frame=="map") {
    output.pose.position.x=buffer.map_x+c*x-s*y;
    output.pose.position.y=buffer.map_y+s*x+c*y;
    output.pose.position.z=input.pose.position.z+buffer.map_z;
    yaw+=buffer.map_yaw;
  } else if(input.header.frame_id=="map" && frame=="odom") {
    output.pose.position.x=c*(x-buffer.map_x)+s*(y-buffer.map_y);
    output.pose.position.y=-s*(x-buffer.map_x)+c*(y-buffer.map_y);
    output.pose.position.z=input.pose.position.z-buffer.map_z;
    buffer.sample_z=input.pose.position.z;
    yaw-=buffer.map_yaw;
  } else return false;
  output.pose.orientation.z=std::sin(yaw/2.);
  output.pose.orientation.w=std::cos(yaw/2.);
  return true;
}
}
namespace contract {
inline int rotate_calls=0, dwb_calls=0;
inline double checked_yaw=0., requested_cap=0.;
inline double primary_yaw=0.;
inline bool throw_collision=false;
struct Primary: nav2_core::Controller {
  geometry_msgs::msg::TwistStamped computeVelocityCommands(
    const geometry_msgs::msg::PoseStamped & pose, const geometry_msgs::msg::Twist &,
    nav2_core::GoalChecker *) override {
    ++dwb_calls; geometry_msgs::msg::TwistStamped command;
    command.header=pose.header; command.twist.linear.x=.3;
    command.twist.angular.z=primary_yaw; return command;
  }
};
struct PositionChecker {
  double distance=.3;
  void setXYGoalTolerance(double d) {distance=d;}
  bool isGoalReached(const geometry_msgs::msg::Pose & a,
    const geometry_msgs::msg::Pose & b, const geometry_msgs::msg::Twist &) {
    return std::hypot(a.position.x-b.position.x,a.position.y-b.position.y)<=distance;
  }
};
}
namespace nav2_rotation_shim_controller {
class RotationShimController: public nav2_core::Controller {
public:
  void configure(const rclcpp_lifecycle::LifecycleNode::WeakPtr &, std::string,
    std::shared_ptr<tf2_ros::Buffer> buffer, std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap) override {
    tf_=buffer; costmap_ros_=costmap; clock_=std::make_shared<rclcpp::Clock>();
    primary_controller_=std::make_unique<contract::Primary>();
    position_goal_checker_=std::make_unique<contract::PositionChecker>();
  }
  void setPlan(const nav_msgs::msg::Path & path) {current_path_=path; path_updated_=true;}
protected:
  geometry_msgs::msg::PoseStamped getSampledPathPt() {
    auto p=current_path_.poses.back(); p.header.stamp.sec=100; p.header.stamp.nanosec=0; return p;
  }
  geometry_msgs::msg::PoseStamped getSampledPathGoal() {return getSampledPathPt();}
  geometry_msgs::msg::TwistStamped computeRotateToHeadingCommand(
    const double & angle, const geometry_msgs::msg::PoseStamped & pose,
    const geometry_msgs::msg::Twist & velocity) {
    ++contract::rotate_calls; geometry_msgs::msg::TwistStamped command;
    const double current=closed_loop_ ? velocity.angular.z : last_angular_vel_;
    contract::requested_cap=rotate_to_heading_angular_vel_;
    command.header=pose.header;
    command.twist.angular.z=std::clamp((angle>0 ? 1. : -1.)*rotate_to_heading_angular_vel_,
      current-max_angular_accel_*control_duration_, current+max_angular_accel_*control_duration_);
    contract::checked_yaw=command.twist.angular.z;
    if(contract::throw_collision) throw std::runtime_error("fixture collision");
    return command;
  }
  std::shared_ptr<tf2_ros::Buffer> tf_;
  rclcpp::Logger logger_;
  rclcpp::Clock::SharedPtr clock_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  nav2_core::Controller::Ptr primary_controller_;
  bool path_updated_=true, rotate_to_goal_heading_=false, in_rotation_=false;
  nav_msgs::msg::Path current_path_;
  bool closed_loop_=false;
  double forward_sampling_distance_=.6, rotate_to_heading_angular_vel_=1.2;
  double max_angular_accel_=1.6, control_duration_=.1;
  double angular_dist_threshold_=.35, angular_disengage_threshold_=.2, last_angular_vel_=0.;
  std::mutex mutex_;
  std::unique_ptr<contract::PositionChecker> position_goal_checker_;
};
}
