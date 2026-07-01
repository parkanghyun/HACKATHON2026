#!/usr/bin/env bash
# run_yolo.sh
#
# yolo_node만 실행합니다. 카메라 토픽이 이미 떠 있어야 탐지가 동작합니다.

set -e

cd ~/HACKATHON2026
source install/setup.bash
ros2 run hackathon2026 yolo_node
