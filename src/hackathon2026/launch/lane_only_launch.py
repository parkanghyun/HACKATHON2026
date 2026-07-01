"""
lane_only_launch.py

YOLO 없이 라인 디텍션만으로 주행을 확인하기 위한 launch 파일.
camera_node 와 drive_node 만 실행한다 (yolo_node 제외).

- drive_node 는 /detection/* 토픽이 안 와도 상태머신이 그것을 "신선하지 않음"
  으로 처리하므로 그냥 NORMAL_DRIVE(라인트레이싱)로 주행한다.
- 실제 모터를 움직이려면 config/hackathon2026_motor.yaml 의 dry_run 을 false 로.
  (처음에는 dry_run: true 로 두고 로그/영상으로 조향값부터 확인할 것)

실행:
  ros2 launch hackathon2026 lane_only_launch.py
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
            executable='drive_node',
            name='drive_node',
            output='screen',
        ),
    ])