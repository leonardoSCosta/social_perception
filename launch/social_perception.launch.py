import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in ('true', '1', 'yes', 'on')


def _launch_nodes(context, *args, **kwargs):
    use_sim_time = _parse_bool(LaunchConfiguration('use_sim_time').perform(context))
    params_file = LaunchConfiguration('params_file').perform(context)
    enable_lidar = _parse_bool(LaunchConfiguration('enable_lidar_detector').perform(context))
    enable_body = _parse_bool(LaunchConfiguration('enable_body_detector').perform(context))
    enable_tracker = _parse_bool(LaunchConfiguration('enable_tracker').perform(context))
    enable_semantic_map = _parse_bool(LaunchConfiguration('enable_semantic_map').perform(context))
    do_respawn = _parse_bool(LaunchConfiguration('respawn').perform(context))

    seg_method = LaunchConfiguration('segmentation_method').perform(context).strip()
    cls_method = LaunchConfiguration('classifier_method').perform(context).strip()
    assoc_method = LaunchConfiguration('association_method').perform(context).strip()
    pub_hri_str = LaunchConfiguration('publish_hri_persons').perform(context).strip()
    sim_cyl_str = LaunchConfiguration('allow_sim_cylinder_clusters').perform(context).strip()
    map_name_str = LaunchConfiguration('map_name').perform(context).strip()
    semantics_file_str = LaunchConfiguration('semantics_file').perform(context).strip()

    actions = []

    if enable_lidar:
        lidar_overrides = {'use_sim_time': use_sim_time}
        if seg_method:
            lidar_overrides['segmentation_method'] = seg_method
        if cls_method:
            lidar_overrides['classifier_method'] = cls_method
        if sim_cyl_str:
            lidar_overrides['allow_sim_cylinder_clusters'] = _parse_bool(sim_cyl_str)

        actions.append(
            Node(
                package='social_perception',
                executable='lidar_leg_detector_node',
                name='lidar_leg_detector_node',
                output='screen',
                respawn=do_respawn,
                respawn_delay=1.0,
                parameters=[params_file, lidar_overrides],
            )
        )

    if enable_body:
        body_overrides = {'use_sim_time': use_sim_time}

        actions.append(
            Node(
                package='social_perception',
                executable='body_detector_2d_node',
                name='body_detector_2d_node',
                output='screen',
                respawn=do_respawn,
                respawn_delay=2.0,
                parameters=[params_file, body_overrides],
            )
        )

    if enable_tracker:
        tracker_overrides = {'use_sim_time': use_sim_time}
        if assoc_method:
            tracker_overrides['association_method'] = assoc_method
        if pub_hri_str:
            tracker_overrides['publish_hri_persons'] = _parse_bool(pub_hri_str)

        actions.append(
            Node(
                package='social_perception',
                executable='pedestrian_tracker_node',
                name='pedestrian_tracker_node',
                output='screen',
                respawn=do_respawn,
                respawn_delay=1.0,
                parameters=[params_file, tracker_overrides],
            )
        )

    if enable_semantic_map:
        semantic_overrides = {'use_sim_time': use_sim_time}
        if map_name_str:
            semantic_overrides['map_name'] = map_name_str
        if semantics_file_str:
            semantic_overrides['semantics_file'] = semantics_file_str

        actions.append(
            Node(
                package='social_perception',
                executable='semantic_map_node',
                name='semantic_map_node',
                output='screen',
                respawn=do_respawn,
                respawn_delay=1.0,
                parameters=[params_file, semantic_overrides],
            )
        )

    return actions


def generate_launch_description():
    pkg_share = get_package_share_directory('social_perception')
    default_params = os.path.join(pkg_share, 'config', 'social_perception.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time', default_value='false',
            description='Use simulation / rosbag clock'),
        DeclareLaunchArgument(
            'params_file', default_value=default_params,
            description='Path to social_perception YAML configuration'),
        DeclareLaunchArgument(
            'respawn', default_value='true',
            description='Automatically respawn crashed perception nodes (set false during bag tuning)'),
        DeclareLaunchArgument(
            'enable_lidar_detector', default_value='true',
            description='Launch 2D LiDAR leg detector node'),
        DeclareLaunchArgument(
            'enable_body_detector', default_value='true',
            description='Launch C++17 ONNX Runtime body_detector_2d_node on 1.5m RGB camera'),
        DeclareLaunchArgument(
            'enable_tracker', default_value='true',
            description='Launch multi-modal SR-EKF + MHT pedestrian_tracker_node'),
        DeclareLaunchArgument(
            'enable_semantic_map', default_value='true',
            description='Launch static semantic_map_node parser & social predicate publisher'),
        DeclareLaunchArgument(
            'map_name', default_value='',
            description='Active map name used to resolve config/semantics/<map_name>/semantics.yaml'),
        DeclareLaunchArgument(
            'semantics_file', default_value='',
            description='Optional explicit path to semantics.yaml'),
        DeclareLaunchArgument(
            'segmentation_method', default_value='',
            description='Optional override for LiDAR segmentation: jump_iepf | euclidean'),
        DeclareLaunchArgument(
            'classifier_method', default_value='',
            description='Optional override for LiDAR classifier: geometric_taubin | cnn_1d_onnx | naive_cluster'),
        DeclareLaunchArgument(
            'association_method', default_value='',
            description='Optional override for tracker association: mht | gnn'),
        DeclareLaunchArgument(
            'publish_hri_persons', default_value='',
            description='Optional override for REP-155 /humans/persons/tracked publishing'),
        DeclareLaunchArgument(
            'allow_sim_cylinder_clusters', default_value='',
            description='Optional override to allow ~0.44m cylindrical clusters in Gazebo pedestrian_sim'),
        OpaqueFunction(function=_launch_nodes),
    ])
