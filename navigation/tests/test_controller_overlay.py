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
  contract::point.header.frame_id="map";
  contract::point.pose.position.y=.25;
  nav2_core::GoalChecker checker;
  const auto turn=plugin.computeVelocityCommands(pose, {}, &checker);
  assert(buffer->requested==99750000000LL);
  assert(contract::rotate_calls==1 && contract::dwb_calls==0);
  assert(turn.twist.angular.z>0.0);
  assert(turn.header.stamp.sec==99 && turn.header.stamp.nanosec==750000000);
  contract::point.pose.position.y=0.; contract::point.pose.position.x=.25;
  const auto straight=plugin.computeVelocityCommands(pose, {}, &checker);
  assert(contract::dwb_calls==1 && straight.twist.linear.x==.3);
  pose.header.stamp.nanosec=300000000;
  bool rejected=false;
  try {plugin.computeVelocityCommands(pose, {}, &checker);}
  catch (const nav2_core::PlannerException &) {rejected=true;}
  assert(rejected && contract::rotate_calls==1 && contract::dwb_calls==1);
}
'''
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
