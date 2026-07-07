#!/usr/bin/env bash
# run_camera_yolo.sh
#
# camera_node + yolo_node 를 한 번에 실행합니다. (drive_node 없음)
# YOLO 신호등 / ArUco 마커 정지 판단이 잘 되는지 확인할 때 사용합니다.
# 사용법:
#   ./scripts/run_camera_yolo.sh

set -e
cd ~/HACKATHON2026
colcon build --symlink-install
source install/setup.bash
ros2 launch hackathon2026 camera_yolo_launch.py
