"""
camera_yolo_launch.py

camera_node + yolo_node 만 함께 실행합니다. (drive_node 없음)
YOLO/ArUco 탐지가 잘 되는지 확인할 때 사용합니다.

실행 노드:
1. camera_node : /camera/image/compressed publish
2. yolo_node   : YOLO 신호등 + ArUco 마커 정지 판단
"""

from pathlib import Path
from launch import LaunchDescription
from launch_ros.actions import Node


def get_vehicle_config_path():
    for base_path in Path(__file__).resolve().parents:
        candidate = base_path / 'src' / 'config' / 'vehicle_config.yaml'
        if candidate.exists():
            return str(candidate)
    return str(Path.home() / 'HACKATHON2026' / 'src' / 'config' / 'vehicle_config.yaml')


def generate_launch_description():
    vehicle_config_path = get_vehicle_config_path()

    return LaunchDescription([
        Node(
            package='camera',
            executable='camera_node',
            name='camera_node',
            output='screen',
            parameters=[{'vehicle_config_file': vehicle_config_path}],
        ),
        Node(
            package='hackathon2026',
            executable='yolo_node',
            name='yolo_node',
            output='screen',
        ),
    ])
