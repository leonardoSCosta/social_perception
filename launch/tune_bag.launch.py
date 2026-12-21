import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    Shutdown,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in ('true', '1', 'yes', 'on')


def _setup_stage_actions(context, *args, **kwargs):
    sp_share = get_package_share_directory('social_perception')

    stage = LaunchConfiguration('stage').perform(context).strip().lower()
    rviz_config = LaunchConfiguration('rviz_config').perform(context)
    params_file = LaunchConfiguration('params_file').perform(context)
    proxemic_params_file = LaunchConfiguration('proxemic_params_file').perform(context)
    enable_rviz = _parse_bool(LaunchConfiguration('enable_rviz').perform(context))

    lidar_override = LaunchConfiguration('enable_lidar_detector').perform(context).strip()
    body_override = LaunchConfiguration('enable_body_detector').perform(context).strip()
    costmap_override = LaunchConfiguration('enable_proxemic_costmap').perform(context).strip()
    map_name_str = LaunchConfiguration('map_name').perform(context).strip()

    if stage == 'lidar':
        enable_lidar, enable_body, enable_tracker, enable_costmap = True, False, False, False
    elif stage == 'body':
        enable_lidar, enable_body, enable_tracker, enable_costmap = False, True, False, False
    elif stage == 'tracker':
        enable_lidar, enable_body, enable_tracker, enable_costmap = True, True, True, False
    else:  # 'all'
        enable_lidar, enable_body, enable_tracker, enable_costmap = True, True, True, True

    if lidar_override:
        enable_lidar = _parse_bool(lidar_override)
    if body_override:
        enable_body = _parse_bool(body_override)
    if costmap_override:
        enable_costmap = _parse_bool(costmap_override)

    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(sp_share, 'launch', 'social_perception.launch.py')
            ),
            launch_arguments={
                'use_sim_time': 'true',
                'respawn': 'false',
                'params_file': params_file,
                'enable_lidar_detector': 'true' if enable_lidar else 'false',
                'enable_body_detector': 'true' if enable_body else 'false',
                'enable_tracker': 'true' if enable_tracker else 'false',
                'enable_semantic_map': 'true' if enable_tracker else 'false',
                'map_name': map_name_str,
            }.items(),
        )
    ]

    if enable_costmap:
        actions.extend([
            Node(
                package='nav2_costmap_2d',
                executable='nav2_costmap_2d',
                output='screen',
                respawn=False,
                parameters=[proxemic_params_file, {'use_sim_time': True}],
                remappings=[
                    ('/costmap/costmap', '/local_costmap/costmap'),
                    ('/costmap/costmap_updates', '/local_costmap/costmap_updates'),
                    ('/costmap/costmap_raw', '/local_costmap/costmap_raw'),
                    ('/costmap/published_footprint', '/local_costmap/published_footprint'),
                    ('/costmap/proxemic_grid', '/local_costmap/proxemic_grid'),
                    ('/costmap/proxemic_grid_updates', '/local_costmap/proxemic_grid_updates'),
                    ('costmap', '/local_costmap/costmap'),
                    ('costmap_updates', '/local_costmap/costmap_updates'),
                    ('published_footprint', '/local_costmap/published_footprint'),
                    ('proxemic_grid', '/local_costmap/proxemic_grid'),
                    ('proxemic_grid_updates', '/local_costmap/proxemic_grid_updates'),
                ],
            ),
            Node(
                package='nav2_lifecycle_manager',
                executable='lifecycle_manager',
                name='proxemic_tuning_lifecycle_manager',
                output='screen',
                parameters=[{
                    'use_sim_time': True,
                    'autostart': True,
                    'bond_timeout': 0.0,
                    'node_names': ['costmap/costmap'],
                }],
            ),
        ])

    if enable_rviz:
        rviz_node = Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2_social_tuning',
            output='screen',
            arguments=['-d', rviz_config],
            parameters=[{'use_sim_time': True}],
        )
        actions.append(rviz_node)
        actions.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=rviz_node,
                    on_exit=[Shutdown(reason='RViz2 tuning window closed')],
                )
            )
        )

    return actions


def generate_launch_description():
    sp_share = get_package_share_directory('social_perception')
    nav_share = get_package_share_directory('officebot_nav')

    default_rviz = os.path.join(nav_share, 'config', 'rviz', 'social_navigation.rviz')
    default_params = os.path.join(sp_share, 'config', 'social_perception.yaml')
    default_proxemic_params = os.path.join(sp_share, 'config', 'proxemic_tuning_costmap.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'stage', default_value='all',
            description='Validation stage: lidar | body | tracker | all'),
        DeclareLaunchArgument(
            'rviz_config', default_value=default_rviz,
            description='Path to social_navigation.rviz configuration'),
        DeclareLaunchArgument(
            'params_file', default_value=default_params,
            description='Path to social_perception.yaml configuration'),
        DeclareLaunchArgument(
            'proxemic_params_file', default_value=default_proxemic_params,
            description='Path to standalone costmap + ProxemicLayer YAML'),
        DeclareLaunchArgument(
            'enable_rviz', default_value='true',
            description='Launch RViz2 with social_navigation.rviz'),
        DeclareLaunchArgument(
            'enable_lidar_detector', default_value='',
            description='Optional override for lidar_leg_detector_node (true/false)'),
        DeclareLaunchArgument(
            'enable_body_detector', default_value='',
            description='Optional override for body_detector_2d_node (true/false)'),
        DeclareLaunchArgument(
            'enable_proxemic_costmap', default_value='',
            description='Optional override for standalone ProxemicLayer costmap (true/false)'),
        DeclareLaunchArgument(
            'map_name', default_value='',
            description='Optional map name for loading semantics.yaml in semantic_map_node'),
        OpaqueFunction(function=_setup_stage_actions),
    ])
