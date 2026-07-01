#!/usr/bin/env bash
# run_drive.sh
#
# drive_node만 실행합니다. 카메라 토픽이 이미 떠 있어야 라인트레이싱이 동작합니다.

set -e

cd ~/HACKATHON2026
source install/setup.bash
ros2 run hackathon2026 drive_node
