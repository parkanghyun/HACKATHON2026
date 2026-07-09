#!/usr/bin/env python3
"""
aruco_stop_monitor.py

주행 테스트 중 "마커를 보면 멈추고, 사라지면 다시 출발하는지"를
터미널에서 한눈에 확인하기 위한 모니터입니다.

기존 노드/코드는 전혀 건드리지 않습니다. detection 토픽을 구독해서
정지 신호의 변화(상승/하강 edge)만 사람이 보기 좋게 찍어줍니다.

구독:
  /detection/obstacle      (std_msgs/Bool)   : 마커 감지 = True -> 정지
  /detection/traffic_light (std_msgs/String) : red 면 신호등 정지(마커와 구분용)

실행:
  cd ~/HACKATHON2026
  source /opt/ros/humble/setup.bash
  source install/setup.bash
  python3 scripts/aruco_stop_monitor.py

Ctrl+C 로 종료.
"""

import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Bool, String


class ArucoStopMonitor(Node):
    def __init__(self):
        super().__init__('aruco_stop_monitor')

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.start_time = time.time()
        self.obstacle = False          # 현재 마커 정지 상태
        self.traffic = 'unknown'       # 현재 신호등 색
        self.last_obstacle_msg_time = 0.0
        self.msg_count = 0

        self.create_subscription(Bool, '/detection/obstacle', self.obstacle_cb, qos)
        self.create_subscription(String, '/detection/traffic_light', self.traffic_cb, qos)

        # obstacle 토픽이 아예 안 들어오면(=yolo_node 안 켜짐) 알려준다.
        self.create_timer(1.0, self.watchdog)

        print('=' * 60)
        print(' ArUco 정지 모니터 시작')
        print(' 마커를 카메라 앞에 대면 [STOP], 치우면 [GO] 가 찍힙니다.')
        print(' (드라이브 노드도 같은 신호로 실제 정지/출발합니다)')
        print('=' * 60)

    def _t(self):
        return time.time() - self.start_time

    def obstacle_cb(self, msg: Bool):
        self.msg_count += 1
        self.last_obstacle_msg_time = time.time()
        new_val = bool(msg.data)
        if new_val != self.obstacle:
            # 상태가 바뀐 순간에만 출력 (edge)
            if new_val:
                print(f'[{self._t():6.1f}s] 🔴 STOP  마커 감지 -> 정지 신호 (obstacle=True)')
            else:
                print(f'[{self._t():6.1f}s] 🟢 GO    마커 사라짐 -> 주행 재개 (obstacle=False)')
            self.obstacle = new_val

    def traffic_cb(self, msg: String):
        new_val = str(msg.data).strip().lower()
        if new_val != self.traffic:
            if new_val == 'red':
                print(f'[{self._t():6.1f}s] 🚦 RED   신호등 빨강 -> 정지 (마커 아님, 참고용)')
            elif new_val == 'green':
                print(f'[{self._t():6.1f}s] 🚦 GREEN 신호등 초록')
            self.traffic = new_val

    def watchdog(self):
        # 2초 넘게 obstacle 토픽이 안 들어오면 파이프라인이 안 돌고 있는 것.
        if self.msg_count == 0 and self._t() > 3.0:
            print(f'[{self._t():6.1f}s] ⚠️  /detection/obstacle 신호가 아직 없음 '
                  '-> yolo_node/camera_node 가 켜져 있는지 확인하세요.')


def main(args=None):
    rclpy.init(args=args)
    node = ArucoStopMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
