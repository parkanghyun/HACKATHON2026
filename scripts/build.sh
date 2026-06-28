#!/usr/bin/env bash
# build.sh
#
# HACKATHON2026 워크스페이스를 빌드하는 스크립트입니다.
# 이 파일은 ~/HACKATHON2026/scripts/build.sh 위치에서 실행한다고 가정합니다.
# 사용법:
#   ./scripts/build.sh

set -e

cd ~/HACKATHON2026
colcon build --symlink-install
source install/setup.bash

echo "[OK] build complete."
