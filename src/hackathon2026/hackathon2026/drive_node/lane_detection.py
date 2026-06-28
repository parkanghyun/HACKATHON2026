"""
lane_detection.py

카메라 이미지 한 장에서 라인트레이싱에 필요한 차선 중심 오차를 계산하는 파일입니다.
이 파일은 ROS2 노드가 아니라 drive_node.py에서 import해서 사용하는 보조 모듈입니다.

역할:
1. BGR 이미지를 HSV로 변환합니다.
2. 흰색/노란색 라인 마스크를 만듭니다.
3. 화면 아래쪽 ROI만 사용해 실시간성을 높입니다.
4. 라인 픽셀의 중심 x좌표를 구합니다.
5. 이미지 중앙과 라인 중심의 차이를 -1.0 ~ 1.0 범위 error로 반환합니다.
"""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class LaneResult:
    visible: bool
    error: float
    center_x: int
    debug_image: np.ndarray


class LaneDetector:
    def __init__(self, params=None):
        params = params or {}
        self.roi_top_ratio = float(params.get('roi_top_ratio', 0.55))
        self.min_area = int(params.get('min_area', 250))

        self.white_lower = np.array([
            int(params.get('white_h_min', 0)),
            int(params.get('white_s_min', 0)),
            int(params.get('white_v_min', 170)),
        ], dtype=np.uint8)
        self.white_upper = np.array([
            int(params.get('white_h_max', 180)),
            int(params.get('white_s_max', 70)),
            int(params.get('white_v_max', 255)),
        ], dtype=np.uint8)

        self.yellow_lower = np.array([
            int(params.get('yellow_h_min', 15)),
            int(params.get('yellow_s_min', 80)),
            int(params.get('yellow_v_min', 80)),
        ], dtype=np.uint8)
        self.yellow_upper = np.array([
            int(params.get('yellow_h_max', 40)),
            int(params.get('yellow_s_max', 255)),
            int(params.get('yellow_v_max', 255)),
        ], dtype=np.uint8)

    def detect(self, frame):
        height, width = frame.shape[:2]
        roi_top = int(height * self.roi_top_ratio)
        roi = frame[roi_top:height, :]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, self.white_lower, self.white_upper)
        yellow_mask = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)
        mask = cv2.bitwise_or(white_mask, yellow_mask)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        ys, xs = np.where(mask > 0)
        debug = frame.copy()
        cv2.line(debug, (width // 2, 0), (width // 2, height), (255, 0, 0), 2)
        cv2.rectangle(debug, (0, roi_top), (width - 1, height - 1), (0, 255, 255), 2)

        if len(xs) < self.min_area:
            cv2.putText(debug, 'LANE LOST', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            return LaneResult(False, 0.0, width // 2, debug)

        center_x = int(np.mean(xs))
        error = (center_x - (width / 2.0)) / (width / 2.0)
        error = max(-1.0, min(1.0, float(error)))

        cv2.circle(debug, (center_x, int((roi_top + height) / 2)), 8, (0, 0, 255), -1)
        cv2.putText(debug, f'lane_error={error:.3f}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return LaneResult(True, error, center_x, debug)
