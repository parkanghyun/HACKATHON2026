"""
yolo_inference.py

YOLO 모델 로드/추론을 담당하는 보조 모듈입니다.
이 파일은 ROS2 노드가 아니며 yolo_node.py에서 import해서 사용합니다.

best.pt가 있으면 Ultralytics YOLO를 사용합니다.
모델이 없거나 ultralytics가 설치되어 있지 않으면, 개발 초기 테스트를 위해 색상 기반 fallback을 사용할 수 있습니다.
"""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class DetectionResult:
    traffic_light: str = 'unknown'
    obstacle: bool = False
    turn_sign: str = 'none'


class YoloInference:
    def __init__(self, model_path=None, confidence_threshold=0.5, image_size=640, fallback_color_detection=True, logger=None):
        self.model_path = model_path
        self.confidence_threshold = float(confidence_threshold)
        self.image_size = int(image_size)
        self.fallback_color_detection = bool(fallback_color_detection)
        self.logger = logger
        self.model = None
        self.class_names = {}

        if model_path:
            try:
                from ultralytics import YOLO
                # .onnx/.engine 등은 task를 자동추론 못하므로 명시 (.pt도 무해)
                self.model = YOLO(model_path, task='detect')
                self.class_names = self.model.names if hasattr(self.model, 'names') else {}
                self._log(f'YOLO model loaded: {model_path}')
            except Exception as exc:
                self._log(f'YOLO model load failed. fallback={self.fallback_color_detection}, reason={exc}')

    def _log(self, msg):
        if self.logger is not None:
            self.logger.info(str(msg))
        else:
            print(msg)

    def infer(self, frame):
        if self.model is not None:
            return self._infer_yolo(frame)
        if self.fallback_color_detection:
            return self._infer_color_fallback(frame)
        return DetectionResult()

    def _infer_yolo(self, frame):
        result = DetectionResult()
        outputs = self.model.predict(frame, imgsz=self.image_size, conf=self.confidence_threshold, verbose=False)
        if not outputs:
            return result

        boxes = outputs[0].boxes
        if boxes is None:
            return result

        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            if conf < self.confidence_threshold:
                continue
            name = str(self.class_names.get(cls_id, cls_id)).lower()

            if name in ('red_light', 'red', 'traffic_red'):
                result.traffic_light = 'red'
            elif name in ('green_light', 'green', 'traffic_green'):
                result.traffic_light = 'green'
            elif name in ('obstacle', 'dynamic_obstacle'):
                result.obstacle = True
            elif name in ('left_sign', 'left'):
                result.turn_sign = 'left'
            elif name in ('right_sign', 'right'):
                result.turn_sign = 'right'

        return result

    def _infer_color_fallback(self, frame):
        # 임시 테스트용. 실제 대회 주행은 YOLO best.pt 사용 권장.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        red1 = cv2.inRange(hsv, np.array([0, 100, 80]), np.array([10, 255, 255]))
        red2 = cv2.inRange(hsv, np.array([170, 100, 80]), np.array([180, 255, 255]))
        red_area = int(cv2.countNonZero(cv2.bitwise_or(red1, red2)))

        green = cv2.inRange(hsv, np.array([40, 80, 80]), np.array([85, 255, 255]))
        green_area = int(cv2.countNonZero(green))

        result = DetectionResult()
        if red_area > 80 and red_area > green_area:
            result.traffic_light = 'red'
        elif green_area > 80 and green_area > red_area:
            result.traffic_light = 'green'
        return result
