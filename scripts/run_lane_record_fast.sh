#!/usr/bin/env bash
# run_lane_record_fast.sh
#
# run_lane_record.sh 의 '빠른 실행' 버전.
#   - colcon build 를 건너뛴다(이미 빌드돼 있다고 가정) -> 조이스틱 A 버튼으로 즉시 시작.
#   - 나머지는 동일: 카메라 자동 녹화 ON + lane_only 주행, 종료 시 영상 저장.
#
# 코드/설정을 바꿔 새로 빌드가 필요하면 run_lane_record.sh(빌드 포함)를 쓸 것.
#
# 사용법:
#   ./scripts/run_lane_record_fast.sh

cd ~/HACKATHON2026 || exit 1
# 빌드 생략. install 이 없으면 안내만 하고 종료.
if [ ! -f install/setup.bash ]; then
  echo "[run_lane_record_fast] install/setup.bash 가 없습니다. 먼저 한 번 빌드하세요:" >&2
  echo "                       colcon build --symlink-install" >&2
  exit 1
fi
source install/setup.bash

echo "[run_lane_record_fast] (build 생략) 카메라 자동 녹화 ON -> recorded_videos/run_*.mp4"
python3 scripts/record_topic.py &
REC_PID=$!

# 종료 시 녹화기에 SIGINT 를 보내 영상 파일을 안전하게 저장하고 정리
STOPPED=0
stop_rec() {
  [ "$STOPPED" = 1 ] && return
  STOPPED=1
  kill -INT "$REC_PID" 2>/dev/null
  wait "$REC_PID" 2>/dev/null
  echo "[run_lane_record_fast] 녹화 저장 완료. (recorded_videos/ 의 최신 run_*.mp4)"
}
trap 'stop_rec' INT TERM

ros2 launch hackathon2026 lane_only_launch.py

stop_rec
