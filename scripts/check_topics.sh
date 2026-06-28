#!/usr/bin/env bash
# check_topics.sh
#
# 현재 ROS2 노드/토픽 상태를 확인합니다.

set -e

cd ~/HACKATHON2026
source install/setup.bash

echo "[nodes]"
ros2 node list || true

echo ""
echo "[topics]"
ros2 topic list || true
