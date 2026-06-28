#!/usr/bin/env bash
# build_and_run.sh
#
# HACKATHON2026 워크스페이스를 빌드한 뒤 전체 자동주행 launch를 실행합니다.
# 사용법:
#   ./scripts/build_and_run.sh

set -e

cd ~/HACKATHON2026
colcon build --symlink-install
source install/setup.bash
ros2 launch hackathon2026 autonomous_car_launch.py
