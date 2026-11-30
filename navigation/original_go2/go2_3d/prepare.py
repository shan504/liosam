#!/usr/bin/env python3
"""Prepare independent SDK configuration copies for the 3D route."""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
import yaml
from ament_index_python.packages import get_package_share_directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from denoise import settings
from motion_profile import (configure_navigation, LINEAR_SPEED, TRACKING_YAW_SPEED,
                            PATH_TURN_SPEED, YAW_ACCELERATION, ANGULAR_SAMPLES,
                            OSCILLATION_RESET_TIME, PATH_LOOKAHEAD)
from navigation_grid import current_settings, prepare as prepare_navigation_grid
from corridor_boundary import INFO_TOPIC, PREFERENCE_INFO_TOPIC, validate_boundary
sys.path.insert(0, '/opt/go2_project/patches/dds')
from prepare import prepare as legacy_prepare


def main(mode='mapping'):
    policy = current_settings()
    output = Path('/runtime/config')
    legacy_prepare(Path(get_package_share_directory('go2_robot_sdk')), output)
    # The SDK attaches base_footprint rigidly to the tilting body. Replace only
    # that generated joint with Mapper's timestamped map-plane projection.
    tree = ET.parse(output/'go2_edu.urdf')
    for joint in list(tree.getroot().findall('joint')):
        if joint.find('child').get('link') == 'base_footprint':
            if joint.get('type') != 'fixed' or joint.find('parent').get('link') != 'base_link':
                raise RuntimeError('Unexpected base_footprint joint; refusing replacement')
            tree.getroot().remove(joint)
    if any(joint.find(part).get('link') == 'base_footprint'
           for joint in tree.getroot().findall('joint') for part in ('parent','child')):
        raise RuntimeError('Other base_footprint joints exist; refusing an ambiguous URDF edit')
    for link in list(tree.getroot().findall('link')):
        if link.get('name') == 'base_footprint':
            tree.getroot().remove(link)
    tree.write(output/'go2_edu.urdf', encoding='utf-8', xml_declaration=True)
    nav = yaml.safe_load((output/'nav2_edu.yaml').read_text())
    configure_navigation(nav)
    nav.pop('amcl', None)
    for key in ('local_costmap','global_costmap'):
        params = nav[key][key]['ros__parameters']
        params.pop('robot_radius',None)
        params['footprint'] = '[[-0.40,-0.22],[-0.40,0.22],[0.40,0.22],[0.40,-0.22]]'
        params['robot_base_frame'] = 'base_footprint'
        # Both 2D costmaps share the map XY plane used by base_footprint and
        # the surveyed-road mask. Humble KeepoutFilter transforms cell centers
        # at Z=0: using odom here shifts the hard boundary when map<-odom has
        # roll/pitch and height, even if the body is on the recorded road.
        # Keep the local window rolling and live obstacle checks unchanged.
        params['global_frame'] = 'map'
        params['transform_tolerance'] = 0.6
        params['resolution'] = policy['grid_resolution']
        params['footprint_padding'] = 0.01
        params['always_send_full_costmap'] = True
        if key == 'local_costmap':
            params.update(width=4,height=4,rolling_window=True)
        params['update_frequency'] = 5.0 if key == 'local_costmap' else 1.0
        params['publish_frequency'] = 2.0 if key == 'local_costmap' else 1.0
        # Set explicit plugins rather than depending on a particular SDK preset.
        params['plugins'] = (['static_layer'] if key == 'global_costmap' else []) + ['obstacle_layer','denoise_layer','inflation_layer']
        # Humble applies filters AFTER plugin updates. Thus obstacle clearing,
        # footprint clearing and denoising cannot erase the surveyed boundary.
        params['filters'] = ['corridor_keepout']
        params['corridor_keepout'] = {'plugin':'nav2_costmap_2d::KeepoutFilter',
                                      'enabled':True,'filter_info_topic':INFO_TOPIC}
        if key == 'global_costmap':
            # NavFn plans an XY point. Nonlethal road-edge costs make its
            # curve prefer the road center before the full body is checked by
            # DWB and the independent final motion guard. This is deliberately
            # separate from static permission and the local obstacle costmap.
            params['filters'].append('corridor_preference')
            params['corridor_preference'] = {'plugin':'nav2_costmap_2d::KeepoutFilter',
                'enabled':True,'filter_info_topic':PREFERENCE_INFO_TOPIC}
        else:
            params.pop('corridor_preference',None)
        params['denoise_layer'] = {'plugin':'nav2_costmap_2d::DenoiseLayer',
                                  'enabled':True, **settings()}
        params['static_layer'] = {'plugin':'nav2_costmap_2d::StaticLayer', 'map_subscribe_transient_local':True}
        # obstacle_cloud.py already selects physical obstacles relative to the
        # local terrain. Humble filters Z again after transforming into the
        # costmap's global frame, both in ObservationBuffer and ObstacleLayer:
        # navigation2/humble/nav2_costmap_2d/src/observation_buffer.cpp
        # navigation2/humble/nav2_costmap_2d/plugins/obstacle_layer.cpp
        # A fixed 0..2m global-Z band loses obstacles on uphill/downhill terrain.
        # Admit every finite global Z in these two downstream gates; the shared
        # terrain-relative physical height limits above remain unchanged.
        absolute_z = sys.float_info.max
        params['obstacle_layer'] = {'plugin':'nav2_costmap_2d::ObstacleLayer',
            'min_obstacle_height':-absolute_z,'max_obstacle_height':absolute_z,
            'observation_sources':'scan', 'scan':{'topic':'/scan','data_type':'LaserScan',
            'clearing':True,'marking':True,'inf_is_valid':False,
            'min_obstacle_height':-absolute_z,'max_obstacle_height':absolute_z,
            'raytrace_min_range':0.35,'raytrace_max_range':15.0,
            'obstacle_min_range':0.35,'obstacle_max_range':12.0}}
        params['inflation_layer'] = {'plugin':'nav2_costmap_2d::InflationLayer',
                                    # Explicit user-selected total radius: 5cm.
                                    # DWB still checks the real padded footprint.
                                    'inflation_radius':0.05,'cost_scaling_factor':12.0}
    nav['global_costmap']['global_costmap']['ros__parameters']['track_unknown_space'] = True
    nav['planner_server']['ros__parameters']['GridBased'] = {
        'plugin':'nav2_navfn_planner/NavfnPlanner','tolerance':0.25,
        'use_astar':True,'allow_unknown':False}
    controller = nav['controller_server']['ros__parameters']
    controller.update(controller_frequency=10.0,min_x_velocity_threshold=0.001,
                      min_y_velocity_threshold=0.001,min_theta_velocity_threshold=0.001)
    follow = controller['FollowPath']
    follow['critics'] = ['ObstacleFootprint' if item == 'BaseObstacle' else item for item in follow['critics']]
    follow['ObstacleFootprint.scale'] = 1.0
    nav['bt_navigator']['ros__parameters'].update(global_frame='map',robot_base_frame='base_footprint',odom_topic='/odom',
        default_nav_to_pose_bt_xml='/opt/go2_project/go2_3d/navigate.xml')
    # SDK presets vary: explicitly retain/register the nodes used by our BT.
    bt = nav['bt_navigator']['ros__parameters']
    libraries = bt.setdefault('plugin_lib_names', [])
    for library in ('nav2_compute_path_to_pose_action_bt_node',
                    'nav2_follow_path_action_bt_node', 'nav2_rate_controller_bt_node',
                    'nav2_pipeline_sequence_bt_node', 'nav2_recovery_node_bt_node',
                    'nav2_wait_action_bt_node'):
        if library not in libraries:
            libraries.append(library)
    behavior = nav['behavior_server']['ros__parameters']
    behavior['robot_base_frame'] = 'base_footprint'
    plugins = behavior.setdefault('behavior_plugins', [])
    if 'wait' not in plugins:
        plugins.append('wait')
    behavior.setdefault('wait', {})['plugin'] = 'nav2_behaviors/Wait'
    (output/'nav2_3d.yaml').write_text(yaml.safe_dump(nav,sort_keys=False))
    print(f'导航运动参数：前进候选 0/{LINEAR_SPEED:.2f}m/s（起停保留加减速），跟踪转向上限 '
          f'{TRACKING_YAW_SPEED:.2f}rad/s，路径对准上限 {PATH_TURN_SPEED:.2f}rad/s；'
          f'当前位姿投影前视 {PATH_LOOKAHEAD:.2f}m，对齐末段主动减速，无额外转角限制；'
          f'角加速度 {YAW_ACCELERATION:.2f}rad/s²，转向采样 {ANGULAR_SAMPLES} 档，'
          f'方向锁定超时 {OSCILLATION_RESET_TIME:.1f}s；'
          '本体位姿驱动 TF，保留足迹碰撞检查；无有效轨迹时打印拒绝原因。')
    if mode in ('localization', 'navigation'):
        prepare_navigation_grid('/maps', '/runtime/navigation_map')
        if mode == 'navigation':
            # The old standalone flat-map route has no implicit authority to
            # leave a surveyed road. The supported shared navigation/start.sh
            # creates these assets from the full saved recording first.
            runtime=Path('/runtime/navigation_map')
            validate_boundary(runtime,yaml.safe_load((runtime/'metadata.yaml').read_text()))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('mapping', 'localization', 'navigation'), default='mapping')
    main(parser.parse_args().mode)

