"""
state_machine.py

주행 상태를 결정하는 보조 모듈입니다.
이 파일은 ROS2 노드가 아니며 drive_node.py가 import해서 사용합니다.

역할:
1. detection_node에서 들어온 신호등/장애물/표지판 상태를 저장합니다.
2. 라인 보임 여부와 하드코딩 미션 실행 여부를 함께 보고 현재 주행 상태를 결정합니다.
3. 빨간불/장애물은 일반 라인트레이싱보다 높은 우선순위로 정지시킵니다.
4. 출발 대기(START_WAIT): 부팅 후 초록불이 확정되기 전까지는 출발하지 않습니다.
   (start_wait_enabled=False 면 이 기능을 끄고 곧바로 주행 = 신호등 없는 테스트용)
"""

import time

NORMAL_DRIVE = 'NORMAL_DRIVE'
TRAFFIC_RED_STOP = 'TRAFFIC_RED_STOP'
OBSTACLE_STOP = 'OBSTACLE_STOP'
LANE_LOST = 'LANE_LOST'
HARDCODE_MISSION = 'HARDCODE_MISSION'
START_WAIT = 'START_WAIT'


class StateMachine:
    def __init__(self, detection_timeout_sec=1.0,
                 start_wait_enabled=False,
                 require_red_before_green=True,
                 green_confirm_frames=3,
                 traffic_light_enabled=True):
        self.detection_timeout_sec = float(detection_timeout_sec)
        # [테스트 토글] False 면 신호등(빨강정지/초록출발)을 완전히 무시하고 차선주행만 한다.
        #   yolo_node 는 계속 돌아 CPU 부하는 그대로 -> 코어격리/차선주행만 순수 테스트할 때 사용.
        #   장애물(aruco) 정지는 이 플래그와 무관하게 유지된다.
        self.traffic_light_enabled = bool(traffic_light_enabled)
        self.traffic_light = 'unknown'
        self.obstacle = False
        self.turn_sign = 'none'
        self.last_detection_time = 0.0

        # ---- 출발 대기(START_WAIT) ----
        # start_wait_enabled=False(기본): 기능 끔 -> 아밍 끝나면 바로 주행(신호등 없는 테스트).
        #   대회장에선 yaml 에서 true 로 켜면 초록불 확정 전까지 출발하지 않는다.
        self.start_wait_enabled = bool(start_wait_enabled)
        # require_red_before_green=True(정책 B): 빨강을 먼저 본 뒤 초록이 떠야 출발.
        #   부팅 순간 초록 오탐으로 튀어나가는 걸 막는다. 대회는 보통 '빨강에 정차 -> 초록에 출발'
        #   이라 시나리오도 맞다. 만약 이미 초록인 상태로 부팅한다면 이 값을 false 로.
        self.require_red_before_green = bool(require_red_before_green)
        # 초록으로 인정하려면 연속 몇 프레임 초록이어야 하는지(깜빡임/오탐 방지).
        self.green_confirm_frames = max(1, int(green_confirm_frames))
        # 한 번 출발하면 True 로 래치되어 다시는 START_WAIT 로 돌아가지 않는다.
        # 기능이 꺼져 있으면(started=True) 처음부터 대기 없이 주행한다.
        self.started = not self.start_wait_enabled
        self._saw_red = False        # 빨강을 한 번이라도 봤는지(정책 B용)
        self._green_streak = 0       # 현재까지 연속 초록 프레임 수

    def _touch(self):
        self.last_detection_time = time.time()

    def update_traffic_light(self, value):
        self.traffic_light = str(value).strip().lower()
        self._touch()
        # 출발 대기용 카운팅: 빨강을 보면 기억하고 초록 연속 카운트를 리셋,
        # 초록이면 연속 카운트 증가, 그 외(unknown 등)엔 초록 연속이 끊긴다.
        if self.traffic_light == 'red':
            self._saw_red = True
            self._green_streak = 0
        elif self.traffic_light == 'green':
            self._green_streak += 1
        else:
            self._green_streak = 0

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

    def _start_ready(self):
        """출발 조건 충족 여부. 정책 B: (빨강 본 적 있음) + (초록 N프레임 연속)."""
        if self.require_red_before_green and not self._saw_red:
            return False
        return self._green_streak >= self.green_confirm_frames

    def decide(self, lane_visible=True, hardcode_active=False):
        # [테스트 토글] 신호등 비활성화 시: 출발대기/빨강정지 전부 건너뛴다(차선주행만).
        if self.traffic_light_enabled:
            # 출발 대기: 아직 출발 전이면 초록불 확정 전까지 무조건 정지(최우선).
            # 한 번 조건을 만족하면 started 를 래치해 이후엔 이 블록을 건너뛴다.
            if not self.started:
                if self._start_ready():
                    self.started = True
                else:
                    return START_WAIT

        if hardcode_active:
            return HARDCODE_MISSION
        if self._detection_is_fresh() and self.obstacle:
            return OBSTACLE_STOP
        if self.traffic_light_enabled and self._detection_is_fresh() and self.traffic_light == 'red':
            return TRAFFIC_RED_STOP
        if not lane_visible:
            return LANE_LOST
        return NORMAL_DRIVE
