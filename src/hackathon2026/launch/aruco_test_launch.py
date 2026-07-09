"""
aruco_test_launch.py  (테스트 전용)

"주행 중 ArUco 마커를 보면 멈추는지" 를 시험하기 위한 launch 입니다.
원본 autonomous_car_launch 와 달리 yolo_node(신호등)는 띄우지 않아 CPU 부담이 적고,
마커 정지 테스트에만 집중합니다.

실행 노드:
1. camera_node  : /camera/image/compressed publish
2. aruco_node   : 마커 감지 -> /detection/obstacle
3. aruco_test   : 라인트레이싱 주행 + 마커 보면 정지 (테스트 노드)

주의: motor.yaml 의 dry_run 이 false 면 실제 바퀴가 돕니다.
      첫 시험은 바퀴를 띄운 상태(받침대 위)에서 하세요.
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
            executable='aruco_node',
            name='aruco_node',
            output='screen',
        ),
        Node(
            package='hackathon2026',
            executable='aruco_test',
            name='aruco_test',
            output='screen',
        ),
    ])
