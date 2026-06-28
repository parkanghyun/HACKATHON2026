#!/usr/bin/env bash
# run_motor_test.sh
#
# 모터 단독 직진 테스트를 실행합니다.
# 실제 테스트 전 src/config/hackathon2026_motor.yaml의 dry_run 값을 확인하세요.

set -e

cd ~/HACKATHON2026
source install/setup.bash
ros2 run hackathon2026 motor_test
