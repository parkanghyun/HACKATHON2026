"""
motor_test.py

D-Racer 모터 단독 직진 테스트용 ROS2 실행 파일입니다.
카메라, 라인트레이싱, YOLO를 전혀 사용하지 않고 motor_driver.py만 호출합니다.

처음에는 config/hackathon2026_motor.yaml의 dry_run을 true로 두고 로그만 확인하세요.
실제 테스트는 바퀴를 공중에 띄운 뒤 dry_run=false로 바꾸고 실행하세요.
"""

from pathlib import Path
import time
import yaml

import rclpy
from rclpy.node import Node

from hackathon2026.drive_node.motor_driver import MotorDriver


class MotorTestNode(Node):
    def __init__(self):
        super().__init__('motor_test')
        self.params = self._load_yaml('hackathon2026_motor.yaml')
        self.motor = MotorDriver(
            dry_run=bool(self.params.get('dry_run', True)),
            logger=self.get_logger(),
            i2c_bus=int(self.params.get('i2c_bus', 3)),
            pca9685_addr=int(self.params.get('pca9685_addr', 0x40)),
            steering_channel=int(self.params.get('steering_channel', 0)),
            throttle_channel=int(self.params.get('throttle_channel', 1)),
            steer_trim=float(self.params.get('steer_trim', 0.0)),
            invert_steering=bool(self.params.get('invert_steering', False)),
            invert_throttle=bool(self.params.get('invert_throttle', False)),
        )
        self.test_throttle = float(self.params.get('test_throttle', 0.06))
        self.test_steering = float(self.params.get('test_steering', 0.0))
        self.test_duration_sec = float(self.params.get('test_duration_sec', 1.5))

    def _workspace_src_root(self):
        return Path(__file__).resolve().parents[3]

    def _load_yaml(self, filename):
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
        return {}

    def run_test(self):
        self.get_logger().info('Motor test starts in 2 seconds.')
        self.get_logger().info(f'throttle={self.test_throttle}, steering={self.test_steering}, duration={self.test_duration_sec}')
        time.sleep(2.0)
        try:
            self.motor.set_drive(self.test_throttle, self.test_steering)
            time.sleep(self.test_duration_sec)
        finally:
            self.motor.stop()
            self.motor.close()
            self.get_logger().info('Motor test finished. Motor stopped.')


def main(args=None):
    rclpy.init(args=args)
    node = MotorTestNode()
    try:
        node.run_test()
    except KeyboardInterrupt:
        node.get_logger().info('KeyboardInterrupt. Stopping motor.')
    finally:
        node.motor.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
