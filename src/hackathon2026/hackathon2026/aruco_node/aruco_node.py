"""
aruco_node.py

ArUco 마커 기반 "장애물 정지"만 담당하는 독립 노드입니다.

왜 yolo_node에서 분리했는가 (중요):
- 장애물 정지는 안전과 직결된다(부딪히면 안 됨). 반응이 빨라야 한다.
- 예전엔 yolo_node 한 콜백 안에서 [YOLO 추론(무거움, ~2.4fps) -> 아루코] 순으로 돌아
  아루코가 느린 YOLO 뒤에 묶여 실질 ~2.4fps로 떨어졌다. 게다가 skip_frame=3 이라
  3프레임 중 2프레임은 아루코를 아예 보지도 않았다.
- 아루코 자체는 매우 가벼워(단독 ~28fps) 별도 노드로 빼면:
    1) 장애물 반응이 10배 이상 빨라지고(매 프레임 검사),
    2) YOLO가 죽거나 느려도 정지 로직은 독립적으로 살아있다.

입력:
- /camera/image/compressed : sensor_msgs/CompressedImage

출력:
- /detection/obstacle : std_msgs/Bool   (마커 보이면 True -> drive_node가 정지)

참고:
- 이 노드가 /detection/obstacle 의 "단독 소유자"다. yolo_node는 더 이상 이 토픽을
  발행하지 않는다(이중 발행 방지).
- 마커가 사라지면 True를 멈추므로, drive_node의 state_machine이 timeout 후 자동 출발한다.
"""

from pathlib import Path
import cv2
import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool

from hackathon2026.detection_node.aruco_detection import ArucoStopDetector
from hackathon2026.detection_node.beeper import Beeper


class ArucoNode(Node):
    def __init__(self):
        super().__init__('aruco_node')
        self.params = self._load_yaml('hackathon2026_yolo.yaml')

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.image_topic = str(self.params.get('image_topic', '/camera/image/compressed'))
        # 아루코는 가벼우므로 기본 매 프레임(=1) 검사. 부하가 크면 2~3으로 올린다.
        self.skip_frame = max(1, int(self.params.get('aruco_skip_frame', 1)))
        self.frame_count = 0

        # aruco_enabled=false 여도 노드는 뜨되, 항상 obstacle=False 만 발행한다.
        self.aruco_enabled = bool(self.params.get('aruco_enabled', True))
        self.aruco = None
        if self.aruco_enabled:
            self.aruco = ArucoStopDetector(
                dictionary=str(self.params.get('aruco_dictionary', '6X6_50')),
                min_marker_px=int(self.params.get('aruco_min_marker_px', 0)),
                logger=self.get_logger(),
                loose=bool(self.params.get('aruco_loose', True)),
                min_confidence=float(self.params.get('aruco_min_confidence', 0.6)),
            )

        # 마커 검출 순간(rising edge)에만 삐- 소리 (Beeper 자체 rate limit 있음).
        self.aruco_beep = bool(self.params.get('aruco_beep', True))
        self.beeper = Beeper() if (self.aruco_enabled and self.aruco_beep) else None
        self._prev_stop = False

        self.sub = self.create_subscription(CompressedImage, self.image_topic, self.image_callback, qos)
        self.obstacle_pub = self.create_publisher(Bool, '/detection/obstacle', 1)

        self.get_logger().info(
            f'aruco_node started. image_topic={self.image_topic}, '
            f'aruco={"on(" + self.aruco.dictionary_name + ")" if self.aruco else "off"}, '
            f'skip_frame={self.skip_frame}, beep={"on" if self.beeper else "off"}'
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

        # 아루코 비활성 시엔 항상 "장애물 없음"만 발행.
        if self.aruco is None:
            self.obstacle_pub.publish(Bool(data=False))
            return

        try:
            frame = self._decode_compressed_image(msg)
        except Exception as exc:
            self.get_logger().warning(f'image decode failed: {exc}')
            return

        res = self.aruco.detect(frame)
        stop = bool(res.stop)

        if stop:
            kind = f'ID={res.ids}' if res.decoded else 'marker-like'
            self.get_logger().info(
                f'ArUco -> STOP ({kind}, conf={res.confidence * 100:.0f}%, '
                f'size={res.max_marker_px}px)'
            )
            # 새로 검출된 순간(rising edge)에만 삐- 소리
            if self.beeper is not None and not self._prev_stop:
                self.beeper.beep()
        self._prev_stop = stop

        self.obstacle_pub.publish(Bool(data=stop))


def main(args=None):
    rclpy.init(args=args)
    node = ArucoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
