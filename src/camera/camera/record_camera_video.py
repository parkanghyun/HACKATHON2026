import os
import time
from datetime import datetime

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage


class CameraRecorder(Node):
    def __init__(self):
        super().__init__("camera_recorder")

        self.topic_name = "/camera/image/compressed"

        self.output_dir = os.path.expanduser("~/HACKATHON2026/recorded_videos")
        os.makedirs(self.output_dir, exist_ok=True)

        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_path = os.path.join(
            self.output_dir,
            f"camera_record_{now}.mp4",
        )

        self.writer = None
        self.fps = 20.0
        self.frame_count = 0
        self.start_time = time.time()

        self.subscription = self.create_subscription(
            CompressedImage,
            self.topic_name,
            self.image_callback,
            10,
        )

        self.get_logger().info(f"Recording topic: {self.topic_name}")
        self.get_logger().info(f"Output file: {self.output_path}")
        self.get_logger().info("Press Ctrl+C to stop recording.")

    def image_callback(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            self.get_logger().warn("Failed to decode frame.")
            return

        height, width = frame.shape[:2]

        if self.writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(
                self.output_path,
                fourcc,
                self.fps,
                (width, height),
            )

            if not self.writer.isOpened():
                self.get_logger().error("Failed to open video writer.")
                return

            self.get_logger().info(f"Video size: {width}x{height}, FPS: {self.fps}")

        self.writer.write(frame)
        self.frame_count += 1

        if self.frame_count % 50 == 0:
            elapsed = time.time() - self.start_time
            self.get_logger().info(
                f"Recorded {self.frame_count} frames, elapsed {elapsed:.1f}s"
            )

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.get_logger().info(f"Saved video: {self.output_path}")


def main():
    rclpy.init()
    node = CameraRecorder()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()