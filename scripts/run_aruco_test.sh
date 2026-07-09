#!/usr/bin/env bash
# run_aruco_test.sh  (테스트 전용)
#
# camera_node + aruco_node + aruco_test 를 한 번에 실행합니다.
# "주행 중 ArUco 마커를 보면 멈추는지" 시험용입니다. (yolo/신호등 없음)
#
# 사용법:
#   ./scripts/run_aruco_test.sh
#
# 주의: motor.yaml 의 dry_run 이 false 면 실제 바퀴가 돕니다.
#       첫 시험은 바퀴를 띄운 상태(받침대 위)에서 하세요. Ctrl+C 로 끄면 모터가 0으로 정리됩니다.

set -e

# 이 스크립트가 들어있는 워크스페이스를 자동으로 잡는다(원본/복사본 어디서든 동작).
WS_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
cd "$WS_ROOT"

source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch hackathon2026 aruco_test_launch.py
