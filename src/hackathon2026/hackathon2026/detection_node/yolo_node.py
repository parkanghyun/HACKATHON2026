"""
yolo_node.py

D-Racer camera_node의 `/camera/image/compressed`를 구독하고 YOLO 기반 객체 탐지를 수행하는 노드입니다.
출력은 drive_node가 바로 쓰기 쉬운 간단한 토픽으로 publish합니다.

입력:
- /camera/image/compressed : sensor_msgs/CompressedImage

출력:
- /detection/traffic_light : std_msgs/String, red/green/unknown
- /detection/turn_sign     : std_msgs/String, left/right/none

참고:
- 장애물 정지(/detection/obstacle)는 이 노드가 담당하지 않는다. 안전 로직이라 반응이
  빨라야 해서 별도의 aruco_node(OpenCV ArUco, 매 프레임)로 분리했다. yolo_node는
  느린 YOLO 추론(~2.4fps)만 담당한다.
"""

from pathlib import Path
import cv2
import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from hackathon2026.detection_node.yolo_inference import YoloInference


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

        # 헤드리스 환경(imshow 불가)에서 검출 결과를 확인하기 위한 선택적 디버그 이미지 publish
        self.publish_debug = bool(self.params.get('publish_debug', False))

        self.sub = self.create_subscription(CompressedImage, self.image_topic, self.image_callback, qos)
        self.traffic_pub = self.create_publisher(String, '/detection/traffic_light', 1)
        self.turn_sign_pub = self.create_publisher(String, '/detection/turn_sign', 1)
        self.debug_pub = self.create_publisher(CompressedImage, '/detection/debug/compressed', 1) if self.publish_debug else None

        self.get_logger().info(
            f'yolo_node started. image_topic={self.image_topic}, model_path={model_path}, '
            f'(obstacle stop는 aruco_node가 담당)'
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

        self.traffic_pub.publish(String(data=result.traffic_light))
        self.turn_sign_pub.publish(String(data=result.turn_sign))

        if self.debug_pub is not None:
            self._publish_debug(frame, result)

    def _publish_debug(self, frame, result):
        try:
            label = f'TL:{result.traffic_light} SIGN:{result.turn_sign}'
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
