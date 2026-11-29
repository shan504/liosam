#!/usr/bin/env python3
"""Check the official costmap and waypoint-turn plugins before launch."""
from pathlib import Path
import ctypes
import os
import xml.etree.ElementTree as ET
from ament_index_python.packages import get_package_share_directory, get_package_prefix


def check():
    plugins = (
        ('nav2_costmap_2d', 'costmap_plugins.xml', 'nav2_costmap_2d::DenoiseLayer'),
        ('nav2_costmap_2d', 'costmap_plugins.xml', 'nav2_costmap_2d::KeepoutFilter'),
        ('nav2_controller', 'plugins.xml', 'nav2_controller::PoseProgressChecker'),
        ('nav2_rotation_shim_controller', 'nav2_rotation_shim_controller.xml',
         'nav2_rotation_shim_controller::RotationShimController'),
        ('go2_stamped_rotation_shim', 'plugins.xml',
         'go2_navigation::StampedRotationShimController'),
    )
    for package, filename, required in plugins:
        try:
            xml = Path(get_package_share_directory(package))/filename
            types = {item.get('type') for item in ET.parse(xml).iter('class')}
            if required not in types:
                raise ValueError(required)
            if package == 'nav2_rotation_shim_controller':
                prefix = Path(get_package_prefix(package))/'include'
                relative = Path(package)/'nav2_rotation_shim_controller.hpp'
                headers = (prefix/relative, prefix/package/relative)
                if not any(header.is_file() and 'closed_loop_' in header.read_text()
                           for header in headers):
                    raise ValueError('RotationShimController lacks open-loop rotation support')
            if package == 'go2_stamped_rotation_shim':
                prefix = Path(get_package_prefix(package))
                resource = prefix/'share/ament_index/resource_index/nav2_core__pluginlib__plugin'/package
                if not resource.is_file() or 'plugins.xml' not in resource.read_text():
                    raise ValueError('Measured-time plugin is not registered in the ament index')
                # Resolve undefined symbols now, before loading a large map or
                # enabling the controller lifecycle. The image ABI is used by
                # the offline compiler, and the library never replaces Nav2.
                ctypes.CDLL(str(prefix/'lib/libgo2_stamped_rotation_shim.so'), mode=os.RTLD_NOW)
        except Exception as error:
            if package == 'go2_stamped_rotation_shim':
                raise RuntimeError(f'Measured-time controller overlay unavailable ({error}); '
                                   'run the shared navigation/start.sh so it builds/sources the cached overlay.') from error
            raise RuntimeError(f'Nav2 image lacks required {required} support ({error}); '
                               'update the Humble Nav2 packages in go2-3d:edu before restarting navigation.') from error
        print(f'PASS Nav2 plugin: {required} available', flush=True)


if __name__ == '__main__':
    check()
