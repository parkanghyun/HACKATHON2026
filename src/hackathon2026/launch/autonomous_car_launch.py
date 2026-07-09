"""
autonomous_car_launch.py

D-Racer-Kit 기반 자동주행 실행 launch 파일입니다.

실행 노드:
1. camera_node  : 출제자 제공 camera 패키지, /camera/image/compressed publish
2. yolo_node    : YOLO 신호등/표지판 탐지 (/detection/traffic_light, /detection/turn_sign)
3. aruco_node   : OpenCV ArUco 장애물 정지 (/detection/obstacle), 매 프레임 -> 빠른 반응
4. drive_node   : 라인트레이싱 + 상태판단 + 모터출력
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
        Node(
            package='hackathon2026',
            executable='aruco_node',
            name='aruco_node',
            output='screen',
        ),
        Node(
            package='hackathon2026',
            executable='drive_node',
            name='drive_node',
            output='screen',
        ),
    ])
