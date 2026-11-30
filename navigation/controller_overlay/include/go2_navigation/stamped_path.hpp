// SPDX-License-Identifier: Apache-2.0
#ifndef GO2_NAVIGATION__STAMPED_PATH_HPP_
#define GO2_NAVIGATION__STAMPED_PATH_HPP_
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace go2_navigation
{
inline bool usable_pose_stamp(int64_t now_ns, int64_t stamp_ns, double maximum_age)
{
  if (stamp_ns <= 0 || !std::isfinite(maximum_age) || maximum_age <= 0.0) {
    return false;
  }
  const double age = static_cast<double>(now_ns - stamp_ns) / 1e9;
  return age >= -0.1 && age <= maximum_age;
}

inline double heading_to_sample(
  double robot_x, double robot_y, double robot_yaw, double sample_x, double sample_y)
{
  const double difference = std::atan2(sample_y - robot_y, sample_x - robot_x) - robot_yaw;
  return std::atan2(std::sin(difference), std::cos(difference));
}

struct PathPoint {double x, y, z = 0.0;};
struct ForwardPathSample
{
  PathPoint point{0.0, 0.0};
  double progress = 0.0;
  double remaining = 0.0;
  double lateral_distance = 0.0;
};

// Search only the local prefix, in path order. Searching an entire long path
// can select a later loop/crossing instead of the segment currently followed.
// Equal-distance projections retain the earlier segment. The lookahead is
// measured along the path from the measured robot projection, never its old
// planning start, and may continue beyond the projection-search prefix.
inline bool sample_forward_path(
  const std::vector<PathPoint> & path, double robot_x, double robot_y,
  double lookahead, double search_distance, ForwardPathSample & result)
{
  if (path.size() < 2 || !std::isfinite(robot_x) || !std::isfinite(robot_y) ||
    !std::isfinite(lookahead) || lookahead <= 0.0 ||
    !std::isfinite(search_distance) || search_distance <= 0.0)
  {
    return false;
  }
  std::vector<double> distance(path.size(), 0.0);
  for (size_t i = 0; i < path.size(); ++i) {
    if (!std::isfinite(path[i].x) || !std::isfinite(path[i].y) || !std::isfinite(path[i].z)) {
      return false;
    }
    if (i) {
      distance[i] = distance[i - 1] +
        std::hypot(path[i].x - path[i - 1].x, path[i].y - path[i - 1].y);
    }
  }
  double closest_squared = std::numeric_limits<double>::infinity();
  double progress = 0.0;
  for (size_t i = 1; i < path.size() && distance[i - 1] < search_distance; ++i) {
    const double length = distance[i] - distance[i - 1];
    if (length <= 1e-9) {
      continue;
    }
    const double dx = path[i].x - path[i - 1].x;
    const double dy = path[i].y - path[i - 1].y;
    const double limit = std::min(1.0, (search_distance - distance[i - 1]) / length);
    const double fraction = std::clamp(
      ((robot_x - path[i - 1].x) * dx + (robot_y - path[i - 1].y) * dy) /
      (length * length), 0.0, limit);
    const double error_x = path[i - 1].x + fraction * dx - robot_x;
    const double error_y = path[i - 1].y + fraction * dy - robot_y;
    const double squared = error_x * error_x + error_y * error_y;
    if (squared < closest_squared - 1e-12) {
      closest_squared = squared;
      progress = distance[i - 1] + fraction * length;
    }
  }
  if (!std::isfinite(closest_squared)) {
    return false;
  }
  result.progress = progress;
  result.remaining = distance.back() - progress;
  result.lateral_distance = std::sqrt(closest_squared);
  // A clipped search-prefix endpoint is not proof of current progress. Do not
  // turn back toward this artificial endpoint if the robot has passed it.
  // At/beyond the real path end, leave arrival handling to the goal checker.
  if ((progress >= search_distance - 1e-9 && distance.back() > search_distance) ||
    result.remaining <= 1e-9)
  {
    return false;
  }
  // A short path still supplies its endpoint. The caller enforces the
  // forward-only policy and actual XY goal tolerance separately.
  const double target = std::min(distance.back(), progress + lookahead);
  for (size_t i = 1; i < path.size(); ++i) {
    const double length = distance[i] - distance[i - 1];
    if (length > 1e-9 && distance[i] >= target) {
      const double fraction = (target - distance[i - 1]) / length;
      result.point = {path[i - 1].x + fraction * (path[i].x - path[i - 1].x),
        path[i - 1].y + fraction * (path[i].y - path[i - 1].y),
        path[i - 1].z + fraction * (path[i].z - path[i - 1].z)};
      return true;
    }
  }
  return false;
}

// Command-model stopping envelope: reserve the measurement/control delay and
// then decelerate at the configured yaw acceleration. This is not a guarantee
// about the physical robot's tracking response. The official shim still
// applies acceleration limits and collision-checks the actual output.
inline double braking_angular_speed(
  double angle, double maximum_speed, double acceleration, double reaction_time)
{
  if (!std::isfinite(angle) || !std::isfinite(maximum_speed) || maximum_speed <= 0.0 ||
    !std::isfinite(acceleration) || acceleration <= 0.0 ||
    !std::isfinite(reaction_time) || reaction_time < 0.0)
  {
    throw std::invalid_argument("Invalid rotation braking parameters");
  }
  const double delay_speed = acceleration * reaction_time;
  const double stopping_speed = std::sqrt(
    delay_speed * delay_speed + 2.0 * acceleration * std::abs(angle)) - delay_speed;
  return std::min(maximum_speed, stopping_speed);
}

inline bool forward_bearing(double angle)
{
  return std::isfinite(angle) && std::abs(angle) <= std::acos(-1.0) * 0.5 + 1e-9;
}

inline bool turn_stays_forward(
  double bearing, double angular_speed, double acceleration, double reaction_time)
{
  if (!forward_bearing(bearing) || !std::isfinite(angular_speed) ||
    !std::isfinite(acceleration) || acceleration <= 0.0 ||
    !std::isfinite(reaction_time) || reaction_time < 0.0)
  {
    return false;
  }
  // Do not normalize this angle: a complete turn must not wrap back to a
  // seemingly forward direction. This is a command/braking envelope only.
  const double turn = angular_speed * reaction_time +
    angular_speed * std::abs(angular_speed) / (2.0 * acceleration);
  return forward_bearing(bearing - turn);
}
}  // namespace go2_navigation
#endif
