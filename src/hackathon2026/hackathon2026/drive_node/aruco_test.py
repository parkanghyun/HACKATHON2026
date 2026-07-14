"""
aruco_test.py  (테스트 전용 주행 노드)

목적:
  "주행 중 ArUco 마커를 보면 실제로 멈추고, 사라지면 다시 출발하는지" 를
  안전하고 뚜렷하게 시험하기 위한 노드입니다.

원본 drive_node.py 는 건드리지 않습니다. 실제 부품(LaneDetector / StateMachine /
MotorDriver)을 그대로 재사용하므로 동작은 실주행과 동일하고, 다만 테스트에 방해되는
요소(신호등 출발대기 / 하드코딩 미션 / 조이스틱 / 차선로스트 지그재그)는 빼서
"라인트레이싱 주행 ↔ 마커 정지" 만 남겼습니다.

동작:
  - 부팅 후 arm_hold_sec 동안 중립(ESC 아밍) -> 그 뒤 주행 시작
  - 차선이 보이면: PD 조향으로 라인트레이싱 (throttle = motor.yaml test_throttle)
  - /detection/obstacle=True (aruco_node 가 마커 감지): 즉시 정지 (0,0)
  - 마커 사라지면: 다시 주행
  - 차선을 못 찾으면: 안전하게 정지 (테스트용 - 지그재그 안 함)

상태가 바뀔 때마다 로그를 한 줄씩 찍어 "언제 달리고 언제 멈췄는지" 를 보여줍니다.

구독:
  /camera/image/compressed  (라인트레이싱)
  /detection/obstacle       (aruco_node 가 발행하는 마커 정지 신호)

실행:
  ros2 launch hackathon2026 aruco_test_launch.py     # camera + aruco_node + aruco_test
  또는 camera_node, aruco_node 가 이미 떠 있으면:
  ros2 run hackathon2026 aruco_test

주의: motor.yaml 의 dry_run 이 false 면 실제 바퀴가 돕니다. 첫 시험은 바퀴를 띄운
      상태(받침대 위)에서 하세요. Ctrl+C 로 끄면 모터가 0으로 정리됩니다.
"""

from pathlib import Path
from typing import Dict
import time

import cv2
import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool

from hackathon2026.drive_node.lane_detection import LaneDetector
from hackathon2026.drive_node.state_machine import (
    StateMachine,
    OBSTACLE_STOP,
    NORMAL_DRIVE,
    LANE_LOST,
)
from hackathon2026.drive_node.motor_driver import MotorDriver, clamp


class ArucoTestNode(Node):
    def __init__(self):
        super().__init__('aruco_test')

        self.params_dict = self._load_yaml('hackathon2026_drive.yaml')
        self.motor_params = self._load_yaml('hackathon2026_motor.yaml')
        self.vehicle_config = self._load_yaml('vehicle_config.yaml')

        steer_trim = float(self.motor_params.get('steer_trim', 0.0))
        if self.vehicle_config.get('STEER_TRIM') is not None:
            steer_trim = float(self.vehicle_config.get('STEER_TRIM'))

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.image_topic = str(self.params_dict.get('image_topic', '/camera/image/compressed'))
        self.lane_detector = LaneDetector(self.params_dict.get('lane', {}))

        # 테스트 노드: 출발대기(신호등) 기능은 꺼서 아밍 끝나면 바로 주행.
        self.state_machine = StateMachine(
            detection_timeout_sec=float(self.params_dict.get('detection_timeout_sec', 1.0)),
            start_wait_enabled=False,
        )

        self.motor = MotorDriver(
            dry_run=bool(self.motor_params.get('dry_run', True)),
            logger=self.get_logger(),
            i2c_bus=int(self.motor_params.get('i2c_bus', 3)),
            pca9685_addr=int(self.motor_params.get('pca9685_addr', 0x40)),
            steering_channel=int(self.motor_params.get('steering_channel', 1)),
            throttle_channel=int(self.motor_params.get('throttle_channel', 0)),
            steer_trim=steer_trim,
            invert_steering=bool(self.motor_params.get('invert_steering', False)),
            invert_throttle=bool(self.motor_params.get('invert_throttle', False)),
        )

        # ESC 아밍: 부팅 후 이 시간 동안 중립만 유지해야 바퀴가 돈다(drive_node 와 동일).
        self._boot_time = time.time()
        self._arm_hold_sec = float(self.motor_params.get('arm_hold_sec', 3.0))
        self._armed = False

        # 주행 스로틀 / PD 게인은 실주행과 동일하게 가져온다.
        self.base_speed = float(self.motor_params.get('test_throttle', 0.18))
        self.steering_kp = float(self.params_dict.get('steering_kp', 0.75))
        self.steering_kd = float(self.params_dict.get('steering_kd', 0.8))
        self.max_steering = float(self.params_dict.get('max_steering', 0.7))
        self._last_error = 0.0

        self._prev_state = None

        # ---- [하드코딩 정시정지] 마커를 "보자마자" 이 시간(초)만큼 무조건 정지 ----
        #   대회 요구: 마커 사라질 때까지가 아니라, 보이는 순간 2~3초 딱 멈춘다.
        #   원하는 값으로 조정(2.0~3.0 권장). 마커가 계속 보여도 이 시간이 지나면 다시 주행.
        self._marker_stop_sec = 2.5
        self._stop_until = 0.0          # 이 시각(time.time()) 전까지는 무조건 정지
        self._marker_seen_prev = False  # 마커를 "새로" 본 순간(rising edge) 판정용

        self.image_sub = self.create_subscription(CompressedImage, self.image_topic, self.image_callback, qos)
        self.obstacle_sub = self.create_subscription(Bool, '/detection/obstacle', self.obstacle_callback, 1)

        dry = bool(self.motor_params.get('dry_run', True))
        self.get_logger().info(
            f'aruco_test started. base_speed={self.base_speed}, arm_hold={self._arm_hold_sec}s, '
            f'dry_run={dry} ({"모터 안돎(로그만)" if dry else "실제 바퀴 돎!"})'
        )
        self.get_logger().info('마커 대면 [STOP], 치우면 [DRIVE]. 차선 없으면 [안전정지].')

    def _workspace_src_root(self) -> Path:
        return Path(__file__).resolve().parents[3]

    def _load_yaml(self, filename: str) -> Dict:
        candidates = [
            self._workspace_src_root() / 'config' / filename,
            Path.cwd() / 'src' / 'config' / filename,
            Path.cwd() / 'config' / filename,
            Path.home() / 'HACKATHON2026' / 'src' / 'config' / filename,
        ]
        for path in candidates:
            if path.exists():
                with open(path, 'r', encoding='utf-8') as f:
                    return yaml.safe_load(f) or {}
        self.get_logger().warn(f'Config file not found: {filename}. Using defaults.')
        return {}

    def obstacle_callback(self, msg: Bool):
        seen = bool(msg.data)
        self.state_machine.update_obstacle(seen)   # 기존 동작 유지(state_machine 최신화)

        # [하드코딩 정시정지] 마커를 "새로" 본 순간(rising edge)에만 정지 타이머를 건다.
        #   이미 보고 있는 동안(True 유지)엔 다시 걸지 않으므로 정지시간이 무한정 늘지 않는다.
        #   -> "보자마자 self._marker_stop_sec 초 정지" 가 딱 한 번 걸린다.
        if seen and not self._marker_seen_prev:
            self._stop_until = time.time() + self._marker_stop_sec
            self.get_logger().info(f'마커 감지 -> {self._marker_stop_sec:.1f}s 정지 시작(래치).')
        self._marker_seen_prev = seen

    def _decode_compressed_image(self, msg: CompressedImage):
        raw_data = np.frombuffer(msg.data, dtype=np.uint8)
        frame = cv2.imdecode(raw_data, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('Failed to decode compressed image')
        return frame

    def image_callback(self, msg: CompressedImage):
        # 1) ESC 아밍: 부팅 후 잠깐은 중립만 유지해야 이후 스로틀이 먹는다.
        if not self._armed:
            if time.time() - self._boot_time < self._arm_hold_sec:
                self.motor.set_drive(0.0, 0.0)
                return
            self._armed = True
            self.get_logger().info('ESC arming 완료 -> 주행 시작.')

        try:
            frame = self._decode_compressed_image(msg)
        except Exception as exc:
            self.get_logger().error(f'image decode failed: {exc}')
            self.motor.stop()
            return

        lane = self.lane_detector.detect(frame)

        # ===== [기존 방식 - 보존용 주석 / 지우지 말 것] =========================
        # 마커가 "보이는 동안" 계속 정지하고, 사라지면(obstacle=False) 즉시 다시 주행.
        # 되돌리려면 아래 두 줄 주석을 풀고, 밑의 [현재 방식] 블록을 주석 처리하면 된다.
        #     state = self.state_machine.decide(lane_visible=lane.visible)
        #     throttle, steering = self._compute_command(state, lane.error)
        # ======================================================================

        # ===== [현재 방식 - 하드코딩 정시정지] =================================
        # 마커를 "보자마자" self._marker_stop_sec 초 동안 무조건 정지하고,
        # 그 시간이 지나면 마커가 아직 보여도 다시 주행한다.
        # (정지 래치는 obstacle_callback 의 rising edge 에서 self._stop_until 로 걸림)
        now = time.time()
        if now < self._stop_until:
            state = OBSTACLE_STOP          # 래치된 정지 시간 동안 정지
        elif not lane.visible:
            state = LANE_LOST              # 차선 안 보이면 안전 정지
        else:
            state = NORMAL_DRIVE           # 그 외엔 라인트레이싱 주행(마커 보여도 주행)
        throttle, steering = self._compute_command(state, lane.error)
        # ======================================================================

        self.motor.set_drive(throttle, steering)

        self._log_transition(state, throttle, steering)

    def _compute_command(self, state: str, lane_error: float):
        # 마커 감지(또는 빨간불) -> 정지
        if state == OBSTACLE_STOP:
            return 0.0, 0.0

        if state == NORMAL_DRIVE:
            d_error = clamp(lane_error - self._last_error, -0.3, 0.3)
            self._last_error = lane_error
            steering = clamp(
                self.steering_kp * lane_error + self.steering_kd * d_error,
                -self.max_steering,
                self.max_steering,
            )
            return clamp(self.base_speed), steering

        # LANE_LOST / TRAFFIC_RED_STOP / 기타 -> 테스트에서는 안전하게 정지
        return 0.0, 0.0

    def _log_transition(self, state, throttle, steering):
        if state == self._prev_state:
            return
        self._prev_state = state
        t = time.time() - self._boot_time
        if state == OBSTACLE_STOP:
            self.get_logger().info(f'[{t:6.1f}s] 🔴 STOP  마커 감지 -> {self._marker_stop_sec:.1f}s 정지')
        elif state == NORMAL_DRIVE:
            self.get_logger().info(f'[{t:6.1f}s] 🟢 DRIVE 주행 (throttle={throttle:.2f}, steer={steering:.2f})')
        elif state == LANE_LOST:
            self.get_logger().info(f'[{t:6.1f}s] ⏸  차선 안 보임 -> 안전 정지')
        else:
            self.get_logger().info(f'[{t:6.1f}s] state={state} -> 정지')

    def destroy_node(self):
        self.get_logger().info('Stopping motor before shutdown.')
        self.motor.stop()
        self.motor.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArucoTestNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        node.get_logger().info('KeyboardInterrupt. aruco_test shutting down.')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
