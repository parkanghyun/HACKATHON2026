#!/usr/bin/env bash
# run_lane.sh
#
# HACKATHON2026 워크스페이스를 빌드한 뒤 라인 디텍션 단독 주행 launch를 실행합니다.
# 사용법:
#   ./scripts/run_lane.sh
set -e
cd ~/HACKATHON2026
colcon build --symlink-install
source install/setup.bash
ros2 launch hackathon2026 lane_only_launch.py