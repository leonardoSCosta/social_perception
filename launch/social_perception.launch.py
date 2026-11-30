import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('social_perception')
    default_params = os.path.join(pkg_share, 'config', 'social_perception.yaml')

    use_sim_time = LaunchConfiguration('use_sim_time')
    params_file = LaunchConfiguration('params_file')
    enable_body_detector = LaunchConfiguration('enable_body_detector')
    segmentation_method = LaunchConfiguration('segmentation_method')
    classifier_method = LaunchConfiguration('classifier_method')
    association_method = LaunchConfiguration('association_method')
    publish_hri_persons = LaunchConfiguration('publish_hri_persons')
    allow_sim_cylinder_clusters = LaunchConfiguration('allow_sim_cylinder_clusters')
    yolo_onnx_path = LaunchConfiguration('yolo_onnx_path')

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time', default_value='false',
            description='Use simulation clock'),
        DeclareLaunchArgument(
            'params_file', default_value=default_params,
            description='Path to social_perception YAML configuration'),
        DeclareLaunchArgument(
            'enable_body_detector', default_value='true',
            description='Launch C++17 OpenCV DNN body_detector_2d_node on 1.5m RGB camera'),
        DeclareLaunchArgument(
            'segmentation_method', default_value='jump_iepf',
            description='LiDAR segmentation method: jump_iepf | euclidean'),
        DeclareLaunchArgument(
            'classifier_method', default_value='geometric_taubin',
            description='LiDAR classifier: geometric_taubin | cnn_1d_onnx | naive_cluster'),
        DeclareLaunchArgument(
            'association_method', default_value='mht',
            description='Tracker data association: mht | gnn'),
        DeclareLaunchArgument(
            'publish_hri_persons', default_value='true',
            description='Publish REP-155 /humans/persons/tracked (set false if hri_person_manager runs)'),
        DeclareLaunchArgument(
            'allow_sim_cylinder_clusters', default_value='false',
            description='Allow ~0.44m cylindrical clusters when testing Gazebo pedestrian_sim'),
        DeclareLaunchArgument(
            'yolo_onnx_path', default_value='',
            description='Optional path to yolov8n.onnx (opset 12) for body_detector_2d_node'),

        Node(
            package='social_perception',
            executable='lidar_leg_detector_node',
            name='lidar_leg_detector_node',
            output='screen',
            respawn=True,
            respawn_delay=1.0,
            parameters=[
                params_file,
                {
                    'use_sim_time': use_sim_time,
                    'segmentation_method': segmentation_method,
                    'classifier_method': classifier_method,
                    'allow_sim_cylinder_clusters': allow_sim_cylinder_clusters,
                },
            ],
        ),

        Node(
            package='social_perception',
            executable='body_detector_2d_node',
            name='body_detector_2d_node',
            condition=IfCondition(enable_body_detector),
            output='screen',
            respawn=True,
            respawn_delay=2.0,
            parameters=[
                params_file,
                {
                    'use_sim_time': use_sim_time,
                    'onnx_model_path': yolo_onnx_path,
                },
            ],
        ),

        Node(
            package='social_perception',
            executable='pedestrian_tracker_node',
            name='pedestrian_tracker_node',
            output='screen',
            respawn=True,
            respawn_delay=1.0,
            parameters=[
                params_file,
                {
                    'use_sim_time': use_sim_time,
                    'association_method': association_method,
                    'publish_hri_persons': publish_hri_persons,
                },
            ],
        ),
    ])
