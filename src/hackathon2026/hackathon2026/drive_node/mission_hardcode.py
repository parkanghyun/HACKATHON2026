"""
mission_hardcode.py

순간 하드코딩 주행을 관리하는 파일입니다.
라인이 잠깐 끊기거나 회전교차로에서 인식이 불안정한 구간에 짧은 시간 기반 동작을 넣을 때 사용합니다.

주의:
하드코딩은 길게 넣지 말고, 짧게 실행한 뒤 반드시 라인트레이싱으로 복귀하는 용도로만 사용합니다.
"""

from dataclasses import dataclass
import time


@dataclass
class HardcodeOutput:
    throttle: float
    steering: float
    done: bool


class HardcodedMission:
    def __init__(self):
        self.active = False
        self.name = None
        self.start_time = 0.0

    def start(self, name):
        self.active = True
        self.name = name
        self.start_time = time.time()

    def stop(self):
        self.active = False
        self.name = None
        self.start_time = 0.0

    def update(self):
        if not self.active:
            return HardcodeOutput(0.0, 0.0, True)

        elapsed = time.time() - self.start_time

        if self.name == 'lane_lost_straight':
            if elapsed < 0.5:
                return HardcodeOutput(0.12, 0.0, False)
            self.stop()
            return HardcodeOutput(0.0, 0.0, True)

        if self.name == 'roundabout_exit_left':
            if elapsed < 0.7:
                return HardcodeOutput(0.12, 0.0, False)
            if elapsed < 1.3:
                return HardcodeOutput(0.10, -0.45, False)
            self.stop()
            return HardcodeOutput(0.0, 0.0, True)

        if self.name == 'roundabout_exit_right':
            if elapsed < 0.7:
                return HardcodeOutput(0.12, 0.0, False)
            if elapsed < 1.3:
                return HardcodeOutput(0.10, 0.45, False)
            self.stop()
            return HardcodeOutput(0.0, 0.0, True)

        self.stop()
        return HardcodeOutput(0.0, 0.0, True)
