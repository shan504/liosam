"""Offline cache lifecycle and compiled geometry tests; no ROS installed here."""
import importlib.util
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prepare_controller_overlay', ROOT / 'prepare_controller_overlay.py')
overlay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlay)


class ControllerOverlayCache(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        shutil.copytree(overlay.SOURCE, self.source)
        self.builds = 0

    def builder(self, source, directory, install):
        self.builds += 1
        for name, value in (
            ('lib/libgo2_stamped_rotation_shim.so', b'compiled fixture'),
            ('share/go2_stamped_rotation_shim/plugins.xml', b'<library/>'),
            ('share/ament_index/resource_index/packages/go2_stamped_rotation_shim', b''),
            ('share/ament_index/resource_index/nav2_core__pluginlib__plugin/go2_stamped_rotation_shim',
             b'share/go2_stamped_rotation_shim/plugins.xml\n')):
            path = install / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)

    def prepare(self, identity=None):
        return overlay.ensure(self.root / 'cache', source=self.source,
                              identity=identity or {'abi': 'humble-A'}, builder=self.builder)

    def test_complete_result_reused_and_source_or_abi_changes_rebuild(self):
        first = self.prepare()
        self.assertEqual(self.prepare(), first)
        self.assertEqual(self.builds, 1)
        (self.source / 'NOTICE').write_text('changed source')
        second = self.prepare()
        self.assertNotEqual(first, second)
        third = self.prepare({'abi': 'humble-B'})
        self.assertNotEqual(second, third)
        self.assertEqual(self.builds, 3)
        self.assertTrue((first / 'lib/libgo2_stamped_rotation_shim.so').is_file())

    def test_failed_build_never_publishes_partial_prefix(self):
        def failure(source, directory, install):
            self.builder(source, directory, install)
            raise RuntimeError('compiler failed')
        with self.assertRaisesRegex(RuntimeError, 'compiler failed'):
            overlay.ensure(self.root / 'cache', source=self.source,
                           identity={'abi': 'fixture'}, builder=failure)
        self.assertEqual(list((self.root / 'cache').glob('rotation-shim-*')), [])
        self.assertEqual(list((self.root / 'cache').glob('.rotation-build-*')), [])

    def test_corrupt_library_rebuilt_without_overwriting_loaded_old_file(self):
        prefix = self.prepare()
        path = prefix / 'lib/libgo2_stamped_rotation_shim.so'
        path.write_bytes(b'truncated')
        self.assertEqual(self.prepare(), prefix)
        self.assertEqual(self.builds, 2)
        old = list((self.root / 'cache').glob('.invalid-*'))
        self.assertEqual(len(old), 1)
        self.assertEqual((old[0] / 'lib/libgo2_stamped_rotation_shim.so').read_bytes(), b'truncated')

    def test_environment_prefix_follows_install_after_atomic_rename(self):
        prefix = self.prepare()
        result = subprocess.run(['bash', '-c', 'source "$1/env.sh"; printf "%s\\n%s\\n" "$AMENT_PREFIX_PATH" "$LD_LIBRARY_PATH"',
                                 '_', str(prefix)], check=True, text=True, capture_output=True)
        paths = result.stdout.splitlines()
        self.assertEqual(paths[0].split(':')[0], str(prefix))
        self.assertEqual(paths[1].split(':')[0], str(prefix / 'lib'))


class CompiledMeasuredPoseGeometry(unittest.TestCase):
    def compile_override(self, harness):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            include = directory / 'include'
            (include / 'nav2_rotation_shim_controller').mkdir(parents=True)
            (include / 'tf2').mkdir()
            shutil.copyfile(Path(__file__).parent / 'fixtures/rotation_shim_contract.hpp',
                            include / 'nav2_rotation_shim_controller/nav2_rotation_shim_controller.hpp')
            (include / 'tf2/utils.h').write_text('// fixture defined in contract header\n')
            cpp = directory / 'contract.cpp'
            cpp.write_text(harness)
            subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            '-I', str(include), '-I', str(overlay.SOURCE / 'include'),
                            '-I', str(overlay.SOURCE / 'src'), str(cpp),
                            '-o', str(directory / 'contract')], check=True)
            subprocess.run([str(directory / 'contract')], check=True)

    @unittest.skipUnless(shutil.which('g++'), 'g++ unavailable')
    def test_full_override_uses_measured_tf_and_official_base_operations(self):
        # Actual production .cpp against a narrow interface fixture matching
        # the checked Humble declarations. This catches override C++ errors and
        # proves command flow, but is explicitly not a real ROS linking test.
        harness = r'''
#include <cassert>
#include "stamped_rotation_shim.cpp"
int main() {
  go2_navigation::StampedRotationShimController plugin;
  auto buffer=std::make_shared<tf2_ros::Buffer>();
  auto costmap=std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  plugin.configure({}, "FollowPath", buffer, costmap);
  geometry_msgs::msg::PoseStamped pose;
  pose.header.frame_id="odom"; pose.header.stamp.sec=99; pose.header.stamp.nanosec=750000000;
  nav_msgs::msg::Path path;
  path.header.frame_id="map";
  path.poses.resize(2);
  path.poses.back().pose.position.y=3.;
  plugin.setPlan(path);
  nav2_core::GoalChecker checker;
  const auto turn=plugin.computeVelocityCommands(pose, {}, &checker);
  assert(buffer->requested==99750000000LL);
  assert(contract::rotate_calls==1 && contract::dwb_calls==0);
  assert(turn.twist.angular.z>0.0);
  assert(turn.header.stamp.sec==99 && turn.header.stamp.nanosec==750000000);
  path.poses.back().pose.position.y=0.; path.poses.back().pose.position.x=3.;
  plugin.setPlan(path);
  const auto straight=plugin.computeVelocityCommands(pose, {}, &checker);
  assert(contract::dwb_calls==1 && straight.twist.linear.x==.3);
  pose.header.stamp.nanosec=300000000;
  bool rejected=false;
  try {plugin.computeVelocityCommands(pose, {}, &checker);}
  catch (const nav2_core::PlannerException &) {rejected=true;}
  assert(rejected && contract::rotate_calls==1 && contract::dwb_calls==1);
  // A fresh robot pose with unavailable measured-time TF also stops before
  // either shim or primary controller can publish a movement command.
  pose.header.stamp.nanosec=750000000;
  buffer->available=99700000000LL;
  rejected=false;
  try {plugin.computeVelocityCommands(pose, {}, &checker);}
  catch (const nav2_core::PlannerException &) {rejected=true;}
  assert(rejected && contract::rotate_calls==1 && contract::dwb_calls==1);
}
'''
        self.compile_override(harness)

    @unittest.skipUnless(shutil.which('g++'), 'g++ unavailable')
    def test_production_projection_replans_forbidden_reverse_and_measured_frames(self):
        self.compile_override(r'''
#include <cassert>
#include "stamped_rotation_shim.cpp"
nav_msgs::msg::Path path_in_map(tf2_ros::Buffer & tf, double start, double end) {
  nav_msgs::msg::Path path;
  path.header.frame_id="map";
  for(double x : {start, end}) {
    geometry_msgs::msg::PoseStamped point;
    point.pose.position.x=tf.map_x+std::cos(tf.map_yaw)*x;
    point.pose.position.y=tf.map_y+std::sin(tf.map_yaw)*x;
    point.pose.position.z=tf.map_z+.1+.2*x;
    path.poses.push_back(point);
  }
  return path;
}
int main() {
  for (int frame=0; frame<2; ++frame) {
    go2_navigation::StampedRotationShimController plugin;
    auto buffer=std::make_shared<tf2_ros::Buffer>();
    auto costmap=std::make_shared<nav2_costmap_2d::Costmap2DROS>();
    if(frame) {buffer->map_x=173.5; buffer->map_y=-49.; buffer->map_yaw=1.3; buffer->map_z=2.7;}
    plugin.configure({}, "FollowPath", buffer, costmap);
    geometry_msgs::msg::PoseStamped pose;
    pose.header.frame_id="odom"; pose.header.stamp.sec=99; pose.header.stamp.nanosec=750000000;
    pose.pose.position.x=.8;
    nav2_core::GoalChecker checker;
    // At .4 m/s, two seconds carry the robot past the old .25 m point.
    // The real override must now use x=1.4, retaining its interpolated Z.
    assert(std::abs(go2_navigation::heading_to_sample(.8,0.,0.,.25,0.))>3.);
    plugin.setPlan(path_in_map(*buffer, 0., 10.));
    const int before=contract::rotate_calls;
    const auto straight=plugin.computeVelocityCommands(pose, {}, &checker);
    assert(contract::rotate_calls==before && straight.twist.linear.x>0.);
    assert(std::abs(buffer->sample_z-(buffer->map_z+.38))<1e-12);
    for(auto stamp : buffer->requests) assert(stamp==99750000000LL);
    // Periodic replanning in the same direction must not cause a new turn.
    for(double start : {0., .2, .8}) {
      plugin.setPlan(path_in_map(*buffer, start, 10.));
      plugin.computeVelocityCommands(pose, {}, &checker);
      assert(contract::rotate_calls==before);
    }
    // User policy forbids even a new short goal behind the robot.
    plugin.setPlan(path_in_map(*buffer, .8, .3));
    bool blocked=false;
    try {plugin.computeVelocityCommands(pose, {}, &checker);}
    catch(const nav2_core::PlannerException &) {blocked=true;}
    assert(blocked && contract::rotate_calls==before);
    // Actual XY goal tolerance, not path length/lookahead, governs arrival.
    plugin.setPlan(path_in_map(*buffer, .8, .6));
    assert(plugin.computeVelocityCommands(pose, {}, &checker).twist.linear.x==0.);
    assert(contract::rotate_calls==before);
    // Do not chase the artificially clipped local-search endpoint at x=2.
    pose.pose.position.x=4.;
    plugin.setPlan(path_in_map(*buffer, 0., 10.));
    assert(plugin.computeVelocityCommands(pose, {}, &checker).twist.linear.x>0.);
    assert(contract::rotate_calls==before);
    // Nor chase an already passed real endpoint, even outside XY tolerance.
    pose.pose.position.x=3.5;
    plugin.setPlan(path_in_map(*buffer, 0., 3.));
    blocked=false;
    try {plugin.computeVelocityCommands(pose, {}, &checker);}
    catch(const nav2_core::PlannerException &) {blocked=true;}
    assert(blocked && contract::rotate_calls==before);
  }
}
''')

    @unittest.skipUnless(shutil.which('g++'), 'g++ unavailable')
    def test_forward_only_policy_covers_primary_predictions_arrival_and_recovery(self):
        self.compile_override(r'''
#include <cassert>
#include "stamped_rotation_shim.cpp"
class Probe: public go2_navigation::StampedRotationShimController {
public:
  void tracking(double speed=0.) {path_updated_=false; in_rotation_=false; last_angular_vel_=speed;}
  double remembered_speed() const {return last_angular_vel_;}
  void enable_final_heading() {rotate_to_goal_heading_=true;}
};
int main() {
  Probe plugin;
  auto buffer=std::make_shared<tf2_ros::Buffer>();
  auto costmap=std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  plugin.configure({}, "FollowPath", buffer, costmap);
  nav_msgs::msg::Path path;
  path.header.frame_id="map"; path.poses.resize(2); path.poses.back().pose.position.x=10.;
  geometry_msgs::msg::PoseStamped pose;
  pose.header.frame_id="odom"; pose.header.stamp.sec=99; pose.header.stamp.nanosec=750000000;
  nav2_core::GoalChecker checker;
  auto heading=[&](double yaw) {
    pose.pose.orientation.z=std::sin(yaw/2.); pose.pose.orientation.w=std::cos(yaw/2.);
  };
  auto rejected=[&](geometry_msgs::msg::Twist velocity=geometry_msgs::msg::Twist{}) {
    try {plugin.computeVelocityCommands(pose, velocity, &checker);}
    catch(const nav2_core::PlannerException &) {return true;}
    return false;
  };
  plugin.setPlan(path);
  // Ordinary gentle turns in BOTH directions remain available in DWB.
  for(double yaw : {-.2, .2}) {
    plugin.tracking(); contract::primary_yaw=yaw;
    assert(plugin.computeVelocityCommands(pose, {}, &checker).twist.angular.z==yaw);
  }
  // A previously accepted path cannot bypass the guard when path_updated=false.
  heading(std::acos(-1.)); plugin.tracking();
  const int before=contract::dwb_calls;
  assert(rejected() && contract::dwb_calls==before);
  // Front goal, but a local path curling behind, is also prohibited.
  heading(0.);
  auto folded=path;
  folded.poses.insert(folded.poses.begin()+1, geometry_msgs::msg::PoseStamped{});
  folded.poses[1].pose.position.x=-.8;
  plugin.setPlan(folded); plugin.tracking();
  assert(rejected() && contract::dwb_calls==before);
  // A DWB command that would turn away across 90 degrees must be blocked.
  plugin.setPlan(path); plugin.tracking(); heading(-1.2); contract::primary_yaw=-1.2;
  assert(rejected() && contract::dwb_calls==before+1);
  assert(plugin.remembered_speed()==0.);
  // Old accepted yaw momentum is cleared on rejection, so stop/replan can
  // recover. Actual measured yaw still prevents a premature restart.
  plugin.setPlan(path); plugin.tracking(1.2); heading(1.0); contract::primary_yaw=0.;
  assert(rejected() && plugin.remembered_speed()==0.);
  geometry_msgs::msg::Twist moving; moving.angular.z=1.2;
  assert(rejected(moving));
  plugin.setPlan(path);
  const auto recovered=plugin.computeVelocityCommands(pose, {}, &checker);
  assert(recovered.twist.angular.z<0.);
  // XY arrival sends zero even if final-heading rotation is enabled elsewhere.
  auto arrived=path; arrived.poses.back().pose.position.x=-.2;
  plugin.setPlan(arrived); plugin.enable_final_heading(); heading(0.); contract::primary_yaw=1.2;
  const int calls=contract::dwb_calls+contract::rotate_calls;
  const auto stopped=plugin.computeVelocityCommands(pose, {}, &checker);
  assert(stopped.twist.linear.x==0. && stopped.twist.angular.z==0.);
  assert(stopped.header.stamp.sec==99 && stopped.header.stamp.nanosec==750000000);
  assert(contract::dwb_calls+contract::rotate_calls==calls);
}
''')

    @unittest.skipUnless(shutil.which('g++'), 'g++ unavailable')
    def test_production_braking_precedes_collision_check_and_restores_cap(self):
        self.compile_override(r'''
#include <cassert>
#include "stamped_rotation_shim.cpp"
class Probe: public go2_navigation::StampedRotationShimController {
public:
  double cap() const {return rotate_to_heading_angular_vel_;}
  void rotation(double speed) {in_rotation_=true; last_angular_vel_=speed;}
};
int main() {
  Probe plugin;
  auto buffer=std::make_shared<tf2_ros::Buffer>();
  auto costmap=std::make_shared<nav2_costmap_2d::Costmap2DROS>();
  plugin.configure({}, "FollowPath", buffer, costmap);
  nav_msgs::msg::Path path;
  path.header.frame_id="map"; path.poses.resize(2); path.poses.back().pose.position.x=10.;
  geometry_msgs::msg::PoseStamped pose;
  pose.header.frame_id="odom"; pose.header.stamp.sec=99; pose.header.stamp.nanosec=750000000;
  nav2_core::GoalChecker checker;
  double positive=0.;
  for(double sign : {1., -1.}) {
    plugin.rotation(sign*.4);
    plugin.setPlan(path);
    pose.pose.orientation.z=std::sin(-sign*.25/2.);
    pose.pose.orientation.w=std::cos(-sign*.25/2.);
    const auto command=plugin.computeVelocityCommands(pose, {}, &checker);
    assert(contract::requested_cap<.5 && contract::requested_cap>0.);
    assert(command.twist.angular.z==contract::checked_yaw);
    assert(std::abs(command.twist.angular.z-sign*.4)<=.160000001);
    assert(std::abs(plugin.cap()-1.2)<1e-12);
    if(sign>0.) positive=command.twist.angular.z;
    else assert(std::abs(command.twist.angular.z+positive)<1e-12);
  }
  // An abrupt close target cannot bypass the official deceleration limit.
  plugin.rotation(1.2); plugin.setPlan(path);
  pose.pose.orientation.z=std::sin(-.25/2.); pose.pose.orientation.w=std::cos(-.25/2.);
  const auto decelerating=plugin.computeVelocityCommands(pose, {}, &checker);
  assert(std::abs(decelerating.twist.angular.z-1.04)<1e-12);
  assert(contract::checked_yaw==decelerating.twist.angular.z);
  // Collision/TF fallback must not leave a reduced maximum as persistent state.
  contract::throw_collision=true;
  plugin.setPlan(path);
  plugin.computeVelocityCommands(pose, {}, &checker);
  assert(std::abs(plugin.cap()-1.2)<1e-12);
  contract::throw_collision=false;

  // Command-model check: 10 Hz controller, 20 Hz / 1.6 rad/s² smoother,
  // measured heading 0.25 s old, periodic 0.5 Hz replans of a fixed turn.
  // This checks our command policy, not Unitree actuator/ROS scheduling.
  Probe model;
  model.configure({}, "FollowPath", buffer, costmap);
  std::vector<double> yaw_history(6, -1.5);
  double yaw=-1.5, smoothed=0.;
  for(int tick=0; tick<120; ++tick) {
    if(tick%20==0) model.setPlan(path);
    const double measured=yaw_history[yaw_history.size()-6];
    pose.pose.orientation.z=std::sin(measured/2.); pose.pose.orientation.w=std::cos(measured/2.);
    const auto command=model.computeVelocityCommands(pose, {}, &checker);
    assert(command.twist.angular.z>=-1e-12);
    for(int sub=0; sub<2; ++sub) {
      smoothed=std::clamp(command.twist.angular.z, smoothed-.08, smoothed+.08);
      yaw+=smoothed*.05;
      yaw_history.push_back(yaw);
      assert(yaw<=.2);
    }
  }
  assert(yaw>=-.2 && yaw<=.2);
}
''')

    @unittest.skipUnless(shutil.which('g++'), 'g++ unavailable')
    def test_measured_delay_translated_rotated_maps_and_stale_rejection(self):
        # Compile the exact production helper. Two different map origins and
        # headings must produce the same body-relative bearing. The prior shim
        # requested now despite TF ending 0.25s earlier; this helper accepts the
        # measured 0.25s pose while rejecting 0.61s/unstamped/future data.
        source = r'''
#include <cassert>
#include <cmath>
#include "go2_navigation/stamped_path.hpp"
int main() {
  using namespace go2_navigation;
  const int64_t now = 100000000000LL;
  assert(usable_pose_stamp(now, now-250000000LL, 0.6));
  assert(!usable_pose_stamp(now, now-610000000LL, 0.6));
  assert(!usable_pose_stamp(now, 0, 0.6));
  assert(!usable_pose_stamp(now, now+110000000LL, 0.6));
  for (double yaw : {0.0, 1.2, -2.9}) {
    for (double origin : {0.0, 173.5}) {
      double x=origin+std::cos(yaw)*0.25-std::sin(yaw)*0.25;
      double y=-origin+std::sin(yaw)*0.25+std::cos(yaw)*0.25;
      assert(std::abs(heading_to_sample(origin, -origin, yaw, x, y)-std::acos(-1.)/4)<1e-12);
    }
  }
  ForwardPathSample sample;
  assert(sample_forward_path({{0.,0.,1.}, {10.,0.,3.}}, .8, 0., .6, 2., sample));
  assert(std::abs(sample.point.x-1.4)<1e-12 && std::abs(sample.point.z-1.28)<1e-12);
  assert(!sample_forward_path({{0.,0.}, {10.,0.}}, 4., 0., .6, 2., sample));
  assert(!sample_forward_path({{0.,0.}, {1.,0.}}, 1.5, 0., .6, 2., sample));
  assert(sample_forward_path({{0.,0.}, {-.5,0.}}, 0., 0., .6, 2., sample));
  assert(!forward_bearing(heading_to_sample(0.,0.,0.,sample.point.x,sample.point.y)));
  assert(sample_forward_path({{0.,0.}, {.3,0.}, {.3,1.}}, .2, 0., .6, 2., sample));
  assert(std::abs(sample.point.x-.3)<1e-12 && std::abs(sample.point.y-.5)<1e-12);
  assert(sample_forward_path({{0.,0.}, {0.,0.}, {2.,0.}, {2.,2.}, {0.,2.},
    {0.,.1}, {10.,.1}}, .8, .09, .6, 2., sample));
  assert(std::abs(sample.point.x-1.4)<1e-12 && sample.point.y==0.);
  assert(!sample_forward_path({{0.,0.}, {0.,0.}}, 0., 0., .6, 2., sample));
  assert(!sample_forward_path({{0.,0.}, {NAN,0.}}, 0., 0., .6, 2., sample));
  for(double sign : {-1.,1.}) {
    assert(forward_bearing(sign*std::acos(-1.)/2.));
    assert(!forward_bearing(sign*1.6));
    assert(turn_stays_forward(sign*1.2, sign*.4, 1.6, .35));
    assert(!turn_stays_forward(sign*1.2, -sign*1.2, 1.6, .35));
    assert(braking_angular_speed(sign*.25,1.2,1.6,.35)<.5);
  }
  assert(braking_angular_speed(.25,1.2,1.6,.35)<braking_angular_speed(1.2,1.2,1.6,.35));
  assert(braking_angular_speed(.25,1.2,1.6,.35)<braking_angular_speed(.25,1.2,1.6,.1));
  assert(!turn_stays_forward(0.,10.,1.6,.35));
}
'''
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            cpp = directory / 'test.cpp'
            cpp.write_text('#include <initializer_list>\n' + source)
            subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            '-I', str(overlay.SOURCE / 'include'), str(cpp),
                            '-o', str(directory / 'test')], check=True)
            subprocess.run([str(directory / 'test')], check=True)


if __name__ == '__main__':
    unittest.main()
