cat > ~/HACKATHON2026/scripts/record_topic.py << 'EOF'
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
import numpy as np, cv2, time, os

class Rec(Node):
    def __init__(self):
        super().__init__('topic_recorder')
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.sub = self.create_subscription(
            CompressedImage, '/camera/image/compressed', self.cb, qos)
        os.makedirs(os.path.expanduser('~/HACKATHON2026/recorded_videos'), exist_ok=True)
        self.path = os.path.expanduser(
            f'~/HACKATHON2026/recorded_videos/run_{time.strftime("%H%M%S")}.mp4')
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
EOF