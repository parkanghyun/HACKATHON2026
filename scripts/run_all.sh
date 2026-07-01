#!/usr/bin/env bash
# run_all.sh
#
# camera_node + yolo_node + drive_node를 한 번에 실행합니다.
# 사용법:
#   ./scripts/run_all.sh

set -e

cd ~/HACKATHON2026
source install/setup.bash
ros2 launch hackathon2026 autonomous_car_launch.py
