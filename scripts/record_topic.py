#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
import numpy as np, cv2, time, os, re, glob

def next_run_path(dir_):
    """recorded_videos 안의 run_<순번>.mp4 를 보고 다음 순번 경로를 만든다.
    기존 시각 파일(run_HHMMSS.mp4, 6자리)과 섞이지 않도록 1~4자리 순번만 센다."""
    n = 0
    for p in glob.glob(os.path.join(dir_, 'run_*.mp4')):
        m = re.fullmatch(r'run_(\d{1,4})', os.path.splitext(os.path.basename(p))[0])
        if m:
            n = max(n, int(m.group(1)))
    return os.path.join(dir_, f'run_{n + 1}.mp4')

class Rec(Node):
    def __init__(self):
        super().__init__('topic_recorder')
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.sub = self.create_subscription(
            CompressedImage, '/camera/image/compressed', self.cb, qos)
        rec_dir = os.path.expanduser('~/HACKATHON2026/recorded_videos_new')
        os.makedirs(rec_dir, exist_ok=True)
        self.path = next_run_path(rec_dir)
        self.writer = None
        self.get_logger().info(f'recording -> {self.path}')

    def cb(self, msg):
        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None: return
        if self.writer is None:
            h, w = frame.shape[:2]
            self.writer = cv2.VideoWriter(
                self.path, cv2.VideoWriter_fourcc(*'mp4v'), 20.0, (w, h))
        self.writer.write(frame)

def main():
    rclpy.init(); node = Rec()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if node.writer: node.writer.release()
        node.get_logger().info('saved.')
        node.destroy_node(); rclpy.shutdown()

if __name__ == '__main__':
    main()
