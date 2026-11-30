#!/usr/bin/env python3
"""Compile the measured-time Nav2 shim once, offline, against the installed ROS ABI.

Run inside the existing ROS image after sourcing its setup files. Stdout is the
completed install prefix; diagnostics go to stderr. Mount the cache at the same
container path for preparation and navigation, then source PREFIX/env.sh.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


PACKAGE = 'go2_stamped_rotation_shim'
PLUGIN = 'go2_navigation::StampedRotationShimController'
SOURCE = Path(__file__).resolve().parent / 'controller_overlay'
DEPENDENCIES = ('ament_cmake', 'nav2_rotation_shim_controller', 'nav2_core', 'nav2_controller',
                'nav2_costmap_2d', 'nav2_util', 'pluginlib', 'rclcpp',
                'rclcpp_lifecycle', 'geometry_msgs', 'nav_msgs',
                'tf2', 'tf2_ros', 'tf2_geometry_msgs', 'angles')
ENVIRONMENT = '''# Generated relocatable overlay; source after the installed ROS setup.
go2_controller_prefix=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export AMENT_PREFIX_PATH="$go2_controller_prefix${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
export CMAKE_PREFIX_PATH="$go2_controller_prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export LD_LIBRARY_PATH="$go2_controller_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset go2_controller_prefix
'''


def digest_file(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def installed_identity():
    from ament_index_python.packages import get_package_prefix, get_package_share_directory
    metadata = {}
    for package in DEPENDENCIES:
        share = Path(get_package_share_directory(package))
        metadata[package] = digest_file(share / 'package.xml')
    prefix = Path(get_package_prefix('nav2_rotation_shim_controller'))
    relative = Path('nav2_rotation_shim_controller/nav2_rotation_shim_controller.hpp')
    candidates = (prefix / 'include' / relative,
                  prefix / 'include/nav2_rotation_shim_controller' / relative)
    header = next((path for path in candidates if path.is_file()), None)
    if header is None:
        raise RuntimeError('缺少已安装 Nav2 转向控制器的开发头文件；无法离线编译修复插件')
    contents = header.read_text()
    # The image's existing check already requires open-loop support. Validate
    # every extra protected member before compiling, rather than guessing ABI.
    required = ('closed_loop_', 'in_rotation_', 'angular_disengage_threshold_',
                'last_angular_vel_', 'getSampledPathGoal', 'computeRotateToHeadingCommand',
                'position_goal_checker_', 'current_path_', 'forward_sampling_distance_',
                'rotate_to_heading_angular_vel_', 'max_angular_accel_', 'control_duration_')
    missing = [name for name in required if name not in contents]
    if missing:
        raise RuntimeError('当前 Humble 转向插件接口过旧，缺少：' + ', '.join(missing))
    libraries = sorted((prefix / 'lib').glob('*nav2_rotation_shim_controller*.so*'))
    if not libraries:
        raise RuntimeError('未找到当前 Nav2 转向控制器共享库')
    metadata['rotation_header'] = digest_file(header)
    metadata['rotation_libraries'] = {path.name: digest_file(path) for path in libraries}
    metadata['machine'] = platform.machine()
    metadata['ros_distro'] = os.environ.get('ROS_DISTRO', '')
    return metadata


def cache_key(source, identity):
    source = Path(source)
    files = {str(path.relative_to(source)): digest_file(path)
             for path in sorted(source.rglob('*')) if path.is_file()}
    if not files or 'CMakeLists.txt' not in files:
        raise RuntimeError('转向修复插件源文件不完整')
    payload = dict(schema=1, source=files, installed=identity,
                   helper=digest_file(Path(__file__)))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24], payload


def completed(prefix, key):
    try:
        marker = json.loads((prefix / 'go2-overlay.json').read_text())
        if marker.get('key') != key:
            return False
        outputs = marker['outputs']
        required = ('lib/libgo2_stamped_rotation_shim.so',
                    'share/go2_stamped_rotation_shim/plugins.xml', 'env.sh',
                    'share/ament_index/resource_index/packages/go2_stamped_rotation_shim',
                    'share/ament_index/resource_index/nav2_core__pluginlib__plugin/go2_stamped_rotation_shim')
        if any(name not in outputs for name in required):
            return False
        return all((prefix / name).is_file() and digest_file(prefix / name) == digest
                   for name, digest in outputs.items())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def build(source, directory, install):
    cmake = shutil.which('cmake')
    compiler = shutil.which('c++') or shutil.which('g++')
    make, ninja = shutil.which('make'), shutil.which('ninja')
    if cmake is None or compiler is None or not (make or ninja):
        raise RuntimeError('当前 ROS 镜像缺少 cmake、C++ 编译器或构建程序；请为镜像安装 cmake 和 build-essential 后重试。'
                           '插件仅需编译一次，不会联网下载或替换系统 Nav2')
    environment = os.environ.copy()
    # No network, package install, colcon workspace rebuild or system writes.
    generator = ['-G', 'Unix Makefiles' if make else 'Ninja']
    commands = ([cmake, *generator, '-S', str(source), '-B', str(directory),
                 '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_TESTING=OFF',
                 '-DPython3_EXECUTABLE=/usr/bin/python3', '-DPYTHON_EXECUTABLE=/usr/bin/python3',
                 '-DCMAKE_CXX_COMPILER=' + compiler, '-DCMAKE_INSTALL_PREFIX=' + str(install)],
                [cmake, '--build', str(directory), '--parallel', '2'],
                [cmake, '--install', str(directory)])
    for command in commands:
        subprocess.run(command, check=True, env=environment, stdout=sys.stderr, stderr=sys.stderr)


def ensure(cache, *, source=SOURCE, identity=None, builder=build):
    cache, source = Path(cache).absolute(), Path(source).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    identity = installed_identity() if identity is None else identity
    key, inputs = cache_key(source, identity)
    destination = cache / ('rotation-shim-' + key)
    with (cache / '.rotation-shim.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if completed(destination, key):
            print('复用已编译的测量时间转向插件。', file=sys.stderr, flush=True)
            return destination
        print('首次准备测量时间转向插件：离线编译一个小插件，后续启动复用。',
              file=sys.stderr, flush=True)
        with tempfile.TemporaryDirectory(prefix='.rotation-build-', dir=cache) as work:
            work = Path(work)
            install = work / 'install'
            builder(source, work / 'build', install)
            (install / 'env.sh').write_text(ENVIRONMENT)
            outputs = {str(path.relative_to(install)): digest_file(path)
                       for path in sorted(install.rglob('*')) if path.is_file()}
            manifest = dict(key=key, inputs=inputs, plugin=PLUGIN, outputs=outputs)
            (install / 'go2-overlay.json').write_text(json.dumps(manifest, sort_keys=True))
            if not completed(install, key):
                raise RuntimeError('编译输出不完整；未启用新插件')
            # Only completed artifacts become visible. Never mutate a loaded
            # library in place; preserve an invalid old cache for inspection.
            if destination.exists():
                quarantine = cache / ('.invalid-' + destination.name + '-' + str(os.getpid()))
                destination.rename(quarantine)
            install.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    args = parser.parse_args()
    try:
        print(ensure(args.cache), flush=True)
    except (OSError, RuntimeError, LookupError, ImportError, subprocess.CalledProcessError) as error:
        raise SystemExit('转向插件准备失败：' + str(error)) from error


if __name__ == '__main__':
    main()
