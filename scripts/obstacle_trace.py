#!/usr/bin/env python3
"""
obstacle_trace.py

/detection/obstacle 로 오는 '모든' 메시지를 시각과 값 그대로 찍는다.
(모니터처럼 변화 순간만이 아니라, 들어오는 메시지 전부를 남긴다.)

마커를 계속 들고 있는 동안 신호가 정말 계속 True 인지, 아니면
True/False 로 깜빡이는지, 혹은 메시지 간격이 벌어지는지 눈으로 확인하기 위한 것.

실행:
  cd ~/HACKATHON2026
  source /opt/ros/humble/setup.bash
  source install/setup.bash
  python3 scripts/obstacle_trace.py
"""

import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Bool


class ObstacleTrace(Node):
    def __init__(self):
        super().__init__('obstacle_trace')
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.start = time.time()
        self.last_msg_time = None
        self.n_true = 0
        self.n_false = 0
        self.create_subscription(Bool, '/detection/obstacle', self.cb, qos)
        print('t(s)   value   (직전 메시지와의 간격)', flush=True)

    def cb(self, msg: Bool):
        now = time.time()
        t = now - self.start
        gap = '' if self.last_msg_time is None else f'  gap={now - self.last_msg_time:4.2f}s'
        self.last_msg_time = now
        val = bool(msg.data)
        if val:
            self.n_true += 1
        else:
            self.n_false += 1
        mark = 'TRUE ' if val else 'false'
        print(f'{t:6.2f}  {mark}{gap}', flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleTrace()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        print(f'\n총 메시지: TRUE={node.n_true}, false={node.n_false}', flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
