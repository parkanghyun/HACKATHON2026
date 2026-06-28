#!/usr/bin/env bash
# run_camera.sh
#
# 출제자 제공 camera_node만 실행합니다.

set -e

cd ~/HACKATHON2026
source install/setup.bash
ros2 launch hackathon2026 test_camera_launch.py
