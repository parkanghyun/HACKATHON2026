"""
state_machine.py

주행 상태를 결정하는 보조 모듈입니다.
이 파일은 ROS2 노드가 아니며 drive_node.py가 import해서 사용합니다.

역할:
1. detection_node에서 들어온 신호등/장애물/표지판 상태를 저장합니다.
2. 라인 보임 여부와 하드코딩 미션 실행 여부를 함께 보고 현재 주행 상태를 결정합니다.
3. 빨간불/장애물은 일반 라인트레이싱보다 높은 우선순위로 정지시킵니다.
"""

import time

NORMAL_DRIVE = 'NORMAL_DRIVE'
TRAFFIC_RED_STOP = 'TRAFFIC_RED_STOP'
OBSTACLE_STOP = 'OBSTACLE_STOP'
LANE_LOST = 'LANE_LOST'
HARDCODE_MISSION = 'HARDCODE_MISSION'


class StateMachine:
    def __init__(self, detection_timeout_sec=1.0):
        self.detection_timeout_sec = float(detection_timeout_sec)
        self.traffic_light = 'unknown'
        self.obstacle = False
        self.turn_sign = 'none'
        self.last_detection_time = 0.0

    def _touch(self):
        self.last_detection_time = time.time()

    def update_traffic_light(self, value):
        self.traffic_light = str(value).strip().lower()
        self._touch()

    def update_obstacle(self, value):
        self.obstacle = bool(value)
        self._touch()

    def update_turn_sign(self, value):
        self.turn_sign = str(value).strip().lower()
        self._touch()

    def _detection_is_fresh(self):
        if self.last_detection_time <= 0.0:
            return False
        return (time.time() - self.last_detection_time) <= self.detection_timeout_sec

    def decide(self, lane_visible=True, hardcode_active=False):
        if hardcode_active:
            return HARDCODE_MISSION
        if self._detection_is_fresh() and self.obstacle:
            return OBSTACLE_STOP
        if self._detection_is_fresh() and self.traffic_light == 'red':
            return TRAFFIC_RED_STOP
        if not lane_visible:
            return LANE_LOST
        return NORMAL_DRIVE
