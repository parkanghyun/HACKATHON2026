"""
yolo_node.py

D-Racer camera_node의 `/camera/image/compressed`를 구독하고 YOLO 기반 객체 탐지를 수행하는 노드입니다.
출력은 drive_node가 바로 쓰기 쉬운 간단한 토픽으로 publish합니다.

입력:
- /camera/image/compressed : sensor_msgs/CompressedImage

출력:
- /detection/traffic_light : std_msgs/String, red/green/unknown
- /detection/obstacle      : std_msgs/Bool
- /detection/turn_sign     : std_msgs/String, left/right/none
"""

from pathlib import Path
import cv2
import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool, String

from hackathon2026.detection_node.yolo_inference import YoloInference
from hackathon2026.detection_node.aruco_detection import ArucoStopDetector
from hackathon2026.detection_node.beeper import Beeper


class YoloNode(Node):
    def __init__(self):
        super().__init__('yolo_node')
        self.params = self._load_yaml('hackathon2026_yolo.yaml')

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.image_topic = str(self.params.get('image_topic', '/camera/image/compressed'))
        self.skip_frame = max(1, int(self.params.get('skip_frame', 3)))
        self.frame_count = 0

        model_path = self._resolve_model_path(str(self.params.get('model_path', 'models/yolo/best.pt')))
        self.inferencer = YoloInference(
            model_path=model_path,
            confidence_threshold=float(self.params.get('confidence_threshold', 0.5)),
            image_size=int(self.params.get('image_size', 640)),
            fallback_color_detection=bool(self.params.get('fallback_color_detection', True)),
            logger=self.get_logger(),
        )

        # --- ArUco 마커 정지 검출 ---
        # 마커가 보이면 정지, 사라지면 (state_machine timeout으로) 출발.
        # ID는 구분하지 않고 아무 마커나 보이면 정지 신호를 낸다.
        self.aruco_enabled = bool(self.params.get('aruco_enabled', True))
        self.use_yolo_obstacle = bool(self.params.get('use_yolo_obstacle', False))
        self.aruco = None
        if self.aruco_enabled:
            self.aruco = ArucoStopDetector(
                dictionary=str(self.params.get('aruco_dictionary', '6X6_50')),
                min_marker_px=int(self.params.get('aruco_min_marker_px', 0)),
                logger=self.get_logger(),
                loose=bool(self.params.get('aruco_loose', True)),
                min_confidence=float(self.params.get('aruco_min_confidence', 0.6)),
            )

        # 마커 검출 시 삐- 소리 (rising edge에서만; Beeper 자체 rate limit 있음).
        self.aruco_beep = bool(self.params.get('aruco_beep', True))
        self.beeper = Beeper() if (self.aruco_enabled and self.aruco_beep) else None
        self._prev_aruco_stop = False

        # 헤드리스 환경(imshow 불가)에서 검출 결과를 확인하기 위한 선택적 디버그 이미지 publish
        self.publish_debug = bool(self.params.get('publish_debug', False))

        self.sub = self.create_subscription(CompressedImage, self.image_topic, self.image_callback, qos)
        self.traffic_pub = self.create_publisher(String, '/detection/traffic_light', 1)
        self.obstacle_pub = self.create_publisher(Bool, '/detection/obstacle', 1)
        self.turn_sign_pub = self.create_publisher(String, '/detection/turn_sign', 1)
        self.debug_pub = self.create_publisher(CompressedImage, '/detection/debug/compressed', 1) if self.publish_debug else None

        self.get_logger().info(
            f'yolo_node started. image_topic={self.image_topic}, model_path={model_path}, '
            f'aruco={"on("+self.aruco.dictionary_name+")" if self.aruco else "off"}, '
            f'beep={"on" if self.beeper else "off"}, '
            f'use_yolo_obstacle={self.use_yolo_obstacle}'
        )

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

    def _resolve_model_path(self, model_path):
        path = Path(model_path)
        if path.is_absolute() and path.exists():
            return str(path)
        candidates = [
            self._workspace_src_root() / 'hackathon2026' / 'models' / 'yolo' / path.name,
            Path.cwd() / model_path,
            Path.home() / 'HACKATHON2026' / 'src' / 'hackathon2026' / model_path,
        ]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)
        return None

    def _decode_compressed_image(self, msg):
        raw_data = np.frombuffer(msg.data, dtype=np.uint8)
        frame = cv2.imdecode(raw_data, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('Failed to decode compressed image')
        return frame

    def image_callback(self, msg):
        self.frame_count += 1
        if self.frame_count % self.skip_frame != 0:
            return
        try:
            frame = self._decode_compressed_image(msg)
        except Exception as exc:
            self.get_logger().warning(f'image decode failed: {exc}')
            return

        result = self.inferencer.infer(frame)

        # ArUco 마커 정지 판단.
        # obstacle 토픽을 그대로 재사용한다: 마커가 보이면 obstacle=True -> state_machine이 정지,
        # 마커가 사라지면 detection이 갱신되지 않아 timeout 후 자동으로 출발한다.
        aruco_stop = False
        aruco_res = None
        if self.aruco is not None:
            aruco_res = self.aruco.detect(frame)
            aruco_stop = aruco_res.stop
            if aruco_stop:
                kind = f'ID={aruco_res.ids}' if aruco_res.decoded else 'marker-like'
                self.get_logger().info(
                    f'ArUco -> STOP ({kind}, conf={aruco_res.confidence*100:.0f}%, '
                    f'size={aruco_res.max_marker_px}px)'
                )
                # 새로 검출된 순간(rising edge)에만 삐- 소리
                if self.beeper is not None and not self._prev_aruco_stop:
                    self.beeper.beep()
            self._prev_aruco_stop = aruco_stop

        yolo_obstacle = result.obstacle if self.use_yolo_obstacle else False
        obstacle = aruco_stop or yolo_obstacle

        self.traffic_pub.publish(String(data=result.traffic_light))
        self.obstacle_pub.publish(Bool(data=obstacle))
        self.turn_sign_pub.publish(String(data=result.turn_sign))

        if self.debug_pub is not None:
            self._publish_debug(frame, result, aruco_res)

    def _publish_debug(self, frame, result, aruco_res):
        try:
            if self.aruco is not None:
                self.aruco.draw(frame)
            label = f'TL:{result.traffic_light} OBS:{bool(aruco_res and aruco_res.detected)}'
            cv2.putText(frame, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            ok, enc = cv2.imencode('.jpg', frame)
            if ok:
                msg = CompressedImage()
                msg.format = 'jpeg'
                msg.data = enc.tobytes()
                self.debug_pub.publish(msg)
        except Exception as exc:
            self.get_logger().warning(f'debug publish failed: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = YoloNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
