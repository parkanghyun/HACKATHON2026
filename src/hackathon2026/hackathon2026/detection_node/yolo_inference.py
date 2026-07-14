"""
yolo_inference.py

YOLO 모델 로드/추론을 담당하는 보조 모듈입니다.
이 파일은 ROS2 노드가 아니며 yolo_node.py에서 import해서 사용합니다.

추론 경로(빠른 것부터):
1. .onnx 모델 + onnxruntime → 직접 ORT 추론(ultralytics 오버헤드 제거, 반응속도↑).
   scripts/lean_infer.py 와 동일한 letterbox+argmax 디코드(수치 일치 검증됨).
2. .pt 등 → Ultralytics YOLO (느림, 폴백).
3. 모델 없음/로드 실패 → 색상 기반 fallback.

[2026-07-13] RUN ALL(autonomous_car_launch) 신호등 반응이 느려서(ultralytics predict),
  traffic_motor_test 에서 검증된 직접 ORT 경로를 yolo_node 에도 이식. best.onnx 는 (1)번 사용.
"""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class DetectionResult:
    traffic_light: str = 'unknown'
    obstacle: bool = False
    turn_sign: str = 'none'


# NAMES: 우리 5클래스 모델. scripts/lean_infer.py 와 동일.
_NAMES = {0: 'red_light', 1: 'green_light', 2: 'obstacle', 3: 'left_sign', 4: 'right_sign'}


class YoloInference:
    def __init__(self, model_path=None, confidence_threshold=0.5, image_size=640, fallback_color_detection=True, logger=None):
        self.model_path = model_path
        self.confidence_threshold = float(confidence_threshold)
        self.image_size = int(image_size)
        self.fallback_color_detection = bool(fallback_color_detection)
        self.logger = logger
        self.model = None          # ultralytics 모델(폴백 경로)
        self.class_names = {}
        # ---- 직접 ORT 경로 ----
        self.ort_sess = None
        self.ort_iname = None
        self.ort_imgsz = self.image_size

        if model_path and str(model_path).lower().endswith('.onnx'):
            # (1) 직접 ONNXRuntime — 가장 빠름.
            try:
                import onnxruntime as ort
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                so.intra_op_num_threads = 4
                so.inter_op_num_threads = 1
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                self.ort_sess = ort.InferenceSession(model_path, sess_options=so,
                                                     providers=['CPUExecutionProvider'])
                self.ort_iname = self.ort_sess.get_inputs()[0].name
                ishape = self.ort_sess.get_inputs()[0].shape
                self.ort_imgsz = int(ishape[2]) if isinstance(ishape[2], int) else self.image_size
                self._log(f'YOLO direct-ORT loaded: {model_path} @{self.ort_imgsz} (fast path)')
            except Exception as exc:
                self._log(f'direct-ORT load failed ({exc}) -> ultralytics 폴백 시도')

        if self.ort_sess is None and model_path:
            # (2) ultralytics 폴백(.pt 또는 ORT 실패 시).
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_path, task='detect')
                self.class_names = self.model.names if hasattr(self.model, 'names') else {}
                self._log(f'YOLO model loaded (ultralytics): {model_path}')
            except Exception as exc:
                self._log(f'YOLO model load failed. fallback={self.fallback_color_detection}, reason={exc}')

    def _log(self, msg):
        if self.logger is not None:
            self.logger.info(str(msg))
        else:
            print(msg)

    def infer(self, frame):
        if self.ort_sess is not None:
            return self._infer_ort(frame)
        if self.model is not None:
            return self._infer_yolo(frame)
        if self.fallback_color_detection:
            return self._infer_color_fallback(frame)
        return DetectionResult()

    # ---- (1) 직접 ORT 경로 (lean_infer.py 와 동일 로직) ----
    def _preprocess_ort(self, frame):
        h, w = frame.shape[:2]
        s = self.ort_imgsz
        r = min(s / h, s / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((s, s, 3), 114, dtype=np.uint8)
        top = (s - nh) // 2
        left = (s - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        img = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        x = np.transpose(img, (2, 0, 1))[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(x)

    def _infer_ort(self, frame):
        x = self._preprocess_ort(frame)
        out = self.ort_sess.run(None, {self.ort_iname: x})[0]  # [1, 4+C, N]
        cls_scores = out[0][4:, :]                              # [C, N]
        cls_ids = np.argmax(cls_scores, axis=0)
        cls_max = cls_scores[cls_ids, np.arange(cls_scores.shape[1])]
        best = {}
        for cid in np.unique(cls_ids):
            best[_NAMES.get(int(cid), int(cid))] = float(cls_max[cls_ids == cid].max())

        result = DetectionResult()
        conf = self.confidence_threshold
        r = best.get('red_light', 0.0)
        g = best.get('green_light', 0.0)
        if max(r, g) >= conf:
            result.traffic_light = 'red' if r >= g else 'green'
        if best.get('obstacle', 0.0) >= conf:
            result.obstacle = True
        l = best.get('left_sign', 0.0)
        rt = best.get('right_sign', 0.0)
        if max(l, rt) >= conf:
            result.turn_sign = 'left' if l >= rt else 'right'
        return result

    # ---- (2) ultralytics 폴백 ----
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
