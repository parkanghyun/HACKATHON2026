"""
drive_node.py

HACKATHON2026 차량의 핵심 주행 노드입니다.
출제자 제공 D-Racer-Kit 구조를 베이스로 하되, 우리가 정한 구조는 최대한 유지했습니다.

전체 역할:
1. official camera_node가 publish하는 `/camera/image/compressed`를 구독합니다.
2. lane_detection.py를 사용해 라인 중심 오차를 계산합니다.
3. detection_node가 publish하는 신호등/장애물/표지판 결과를 구독합니다.
4. state_machine.py로 현재 상태를 결정합니다.
5. mission_hardcode.py로 순간 하드코딩 주행을 실행할 수 있습니다.
6. motor_driver.py를 통해 D-Racer-Kit 공식 topst_utils.D3Racer 기반으로 모터를 출력합니다.

왜 이렇게 했는가:
- official D-Racer-Kit은 camera/control/topst_utils 같은 패키지를 제공합니다.
- 실제 모터 제어는 topst_utils.D3Racer가 이미 구현해두었으므로 그 방식을 사용합니다.
- 라인트레이싱 핵심 루프는 drive_node 하나 안에서 처리해 토픽 지연을 줄입니다.
"""

from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool, String, Float32

from hackathon2026.drive_node.lane_detection import LaneDetector
from hackathon2026.drive_node.state_machine import (
    StateMachine,
    TRAFFIC_RED_STOP,
    OBSTACLE_STOP,
    LANE_LOST,
    HARDCODE_MISSION,
)
from hackathon2026.drive_node.mission_hardcode import HardcodedMission
from hackathon2026.drive_node.motor_driver import MotorDriver, clamp


class DriveNode(Node):
    def __init__(self):
        super().__init__('drive_node')

        self.params_dict = self._load_yaml('hackathon2026_drive.yaml')
        self.motor_params = self._load_yaml('hackathon2026_motor.yaml')

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.image_topic = str(self.params_dict.get('image_topic', '/camera/image/compressed'))
        self.lane_detector = LaneDetector(self.params_dict.get('lane', {}))
        self.state_machine = StateMachine(
            detection_timeout_sec=float(self.params_dict.get('detection_timeout_sec', 1.0))
        )
        self.hardcode = HardcodedMission()
        self.motor = MotorDriver(
            dry_run=bool(self.motor_params.get('dry_run', True)),
            logger=self.get_logger(),
            i2c_bus=int(self.motor_params.get('i2c_bus', 3)),
            pca9685_addr=int(self.motor_params.get('pca9685_addr', 0x40)),
            steering_channel=int(self.motor_params.get('steering_channel', 0)),
            throttle_channel=int(self.motor_params.get('throttle_channel', 1)),
            steer_trim=float(self.motor_params.get('steer_trim', 0.0)),
            invert_steering=bool(self.motor_params.get('invert_steering', False)),
            invert_throttle=bool(self.motor_params.get('invert_throttle', False)),
        )

        self.base_speed = float(self.params_dict.get('base_speed', 0.18))
        self.lost_lane_speed = float(self.params_dict.get('lost_lane_speed', 0.0))
        self.steering_kp = float(self.params_dict.get('steering_kp', 0.75))
        self.max_steering = float(self.params_dict.get('max_steering', 0.7))
        self.debug_view = bool(self.params_dict.get('debug_view', False))
        self.auto_hardcode_when_lane_lost = bool(
            self.params_dict.get('auto_hardcode_when_lane_lost', False)
        )

        self.image_sub = self.create_subscription(
            CompressedImage,
            self.image_topic,
            self.image_callback,
            qos,
        )
        self.traffic_sub = self.create_subscription(
            String,
            '/detection/traffic_light',
            self.traffic_callback,
            1,
        )
        self.obstacle_sub = self.create_subscription(
            Bool,
            '/detection/obstacle',
            self.obstacle_callback,
            1,
        )
        self.turn_sign_sub = self.create_subscription(
            String,
            '/detection/turn_sign',
            self.turn_sign_callback,
            1,
        )

        self.debug_lane_error_pub = self.create_publisher(Float32, '/debug/lane_error', 1)
        self.state_pub = self.create_publisher(String, '/drive/state', 1)

        self.get_logger().info(
            f'drive_node started. image_topic={self.image_topic}, base_speed={self.base_speed}'
        )

    def _workspace_src_root(self) -> Path:
        # .../HACKATHON2026/src/hackathon2026/hackathon2026/drive_node/drive_node.py
        # parents[3] == .../HACKATHON2026/src
        return Path(__file__).resolve().parents[3]

    def _load_yaml(self, filename: str) -> Dict:
        candidates = [
            self._workspace_src_root() / 'config' / filename,
            Path.cwd() / 'src' / 'config' / filename,
            Path.cwd() / 'config' / filename,
            Path.home() / 'D-Racer-Kit' / 'src' / 'config' / filename,
            Path.home() / 'HACKATHON2026' / 'src' / 'config' / filename,
        ]
        for path in candidates:
            if path.exists():
                with open(path, 'r', encoding='utf-8') as f:
                    return yaml.safe_load(f) or {}
        self.get_logger().warn(f'Config file not found: {filename}. Using defaults.')
        return {}

    def traffic_callback(self, msg: String):
        self.state_machine.update_traffic_light(msg.data)

    def obstacle_callback(self, msg: Bool):
        self.state_machine.update_obstacle(msg.data)

    def turn_sign_callback(self, msg: String):
        self.state_machine.update_turn_sign(msg.data)
        # 필요 시 표지판을 조건으로 하드코딩 미션을 시작합니다.
        # if msg.data == 'left' and not self.hardcode.active:
        #     self.hardcode.start('roundabout_exit_left')
        # elif msg.data == 'right' and not self.hardcode.active:
        #     self.hardcode.start('roundabout_exit_right')

    def _decode_compressed_image(self, msg: CompressedImage):
        raw_data = np.frombuffer(msg.data, dtype=np.uint8)
        frame = cv2.imdecode(raw_data, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('Failed to decode compressed image')
        return frame

    def image_callback(self, msg: CompressedImage):
        try:
            frame = self._decode_compressed_image(msg)
        except Exception as exc:
            self.get_logger().error(f'image decode failed: {exc}')
            self.motor.stop()
            return

        lane = self.lane_detector.detect(frame)
        self.debug_lane_error_pub.publish(Float32(data=float(lane.error)))

        if self.auto_hardcode_when_lane_lost and (not lane.visible) and (not self.hardcode.active):
            self.hardcode.start('lane_lost_straight')

        state = self.state_machine.decide(
            lane_visible=lane.visible,
            hardcode_active=self.hardcode.active,
        )
        throttle, steering = self._compute_drive_command(state, lane.error)

        self.motor.set_drive(throttle, steering)
        self.state_pub.publish(String(data=state))

        if self.debug_view:
            cv2.putText(lane.debug_image, f'state={state}', (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(lane.debug_image, f'thr={throttle:.2f}, steer={steering:.2f}', (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow('drive_node_debug', lane.debug_image)
            cv2.waitKey(1)

    def _compute_drive_command(self, state: str, lane_error: float):
        if state == HARDCODE_MISSION:
            output = self.hardcode.update()
            return clamp(output.throttle), clamp(output.steering)

        if state in (TRAFFIC_RED_STOP, OBSTACLE_STOP):
            return 0.0, 0.0

        if state == LANE_LOST:
            return clamp(self.lost_lane_speed), 0.0

        steering = clamp(self.steering_kp * lane_error, -self.max_steering, self.max_steering)
        throttle = clamp(self.base_speed)
        return throttle, steering

    def destroy_node(self):
        self.get_logger().info('Stopping motor before shutdown.')
        self.motor.stop()
        self.motor.close()
        if self.debug_view:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DriveNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('KeyboardInterrupt. drive_node shutting down.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
