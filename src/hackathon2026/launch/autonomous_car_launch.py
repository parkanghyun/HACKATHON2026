"""
autonomous_car_launch.py

D-Racer-Kit 기반 자동주행 실행 launch 파일입니다.

실행 노드:
1. camera_node  : 출제자 제공 camera 패키지, /camera/image/compressed publish
2. yolo_node    : YOLO 신호등/표지판 탐지 (/detection/traffic_light, /detection/turn_sign)
3. aruco_node   : OpenCV ArUco 장애물 정지 (/detection/obstacle), 매 프레임 -> 빠른 반응
4. drive_node   : 라인트레이싱 + 상태판단 + 모터출력

[2026-07-13] CPU 코어 격리 (taskset) — 비교주행용 토글
----------------------------------------------------------------------
이 보드는 4코어(Cortex-A72)/GPU 없음. yolo_node 추론이 코어를 통째로 물면 drive_node
(차선인식+제어)가 굶어 "YOLO 켜면 차선주행이 깨지는" 문제가 있었다. 근본 해결은
'모델 경량화'가 아니라 'CPU 격리'다.
  - 코어 0,1 = drive_node 전용   -> 제어 루프가 항상 2코어 확보, 절대 안 굶음
  - 코어 2,3 = yolo/camera/aruco -> 무거운 인지가 여기서만 돌아 drive 를 침범 못 함

★ USE_CORE_PINNING 로 켜고 끈다(비교 주행). True=격리ON / False=예전처럼 핀닝없음.
  빌드는 필요(launch 파일이라). 지금은 비교 위해 False.
"""

from pathlib import Path
from launch import LaunchDescription
from launch_ros.actions import Node


# ★비교 토글★ True=코어격리 ON, False=원래대로(핀닝 없음).
USE_CORE_PINNING = False

# 코어 배분: drive 는 전용(0,1), 나머지 인지 노드는 2,3 에 몰아 격리한다.
CORES_DRIVE = '0,1'
CORES_PERCEPTION = '2,3'


def _prefix(cores):
    """USE_CORE_PINNING 이 True 일 때만 taskset prefix 를 준다(아니면 None=핀닝 없음)."""
    return f'taskset -c {cores}' if USE_CORE_PINNING else None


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
            prefix=_prefix(CORES_PERCEPTION),
        ),
        # [2026-07-14] 신호등은 무거운 YOLO(추론 142ms·1.8코어) 대신 가벼운 OpenCV HSV
        #   traffic_node 로 잡는다. yolo_node 가 물던 CPU 를 통째로 없애 drive(차선/제어)
        #   굶김을 근본 제거. turn_sign 은 state_machine.decide() 가 안 쓰는 죽은 코드라
        #   yolo_node 를 빼도 기능 손실 없음. (NCNN 은 이 보드 ncnn 빌드에서 forward segfault.)
        #   신호등을 다시 YOLO 로 돌리려면 아래를 executable='yolo_node' 로 바꾸면 됨.
        Node(
            package='hackathon2026',
            executable='traffic_node',
            name='traffic_node',
            output='screen',
            prefix=_prefix(CORES_PERCEPTION),
        ),
        Node(
            package='hackathon2026',
            executable='aruco_node',
            name='aruco_node',
            output='screen',
            prefix=_prefix(CORES_PERCEPTION),
        ),
        Node(
            package='hackathon2026',
            executable='drive_node',
            name='drive_node',
            output='screen',
            # 코어격리 ON 이면 drive_node 는 코어 0,1 전용.
            prefix=_prefix(CORES_DRIVE),
        ),
    ])
