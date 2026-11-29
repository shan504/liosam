// SPDX-License-Identifier: Apache-2.0
#ifndef GO2_NAVIGATION__STAMPED_PATH_HPP_
#define GO2_NAVIGATION__STAMPED_PATH_HPP_
#include <cmath>
#include <cstdint>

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
}  // namespace go2_navigation
#endif
