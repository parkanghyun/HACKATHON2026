#!/usr/bin/env bash
# run_lane_record.sh
#
# lane_only 주행(카메라 + drive_node)을 실행하면서 카메라 영상을 자동 녹화한다.
# 종료(Ctrl+C) 시 recorded_videos/run_HHMMSS.mp4 로 저장된다.
#   -> 이 영상을 tune_lane.py 입력으로 써서 인식 파라미터를 자동 튜닝한다.
#
# 원래 run_lane.sh 는 그대로 두고(녹화 없음), 튜닝 루프용으로 이 스크립트를 쓴다.
#
# 사용법:
#   ./scripts/run_lane_record.sh
#
# 주의: 실제 모터 구동은 config/hackathon2026_motor.yaml 의 dry_run 설정을 따른다.
#       (처음엔 dry_run: true 로 조향값/영상부터 확인 권장)

cd ~/HACKATHON2026 || exit 1
colcon build --symlink-install || exit 1
source install/setup.bash

echo "[run_lane_record] 카메라 자동 녹화 ON -> recorded_videos/run_*.mp4"
python3 scripts/record_topic.py &
REC_PID=$!

# 종료 시 녹화기에 SIGINT 를 보내 영상 파일을 안전하게 저장하고 정리
STOPPED=0
stop_rec() {
  [ "$STOPPED" = 1 ] && return
  STOPPED=1
  kill -INT "$REC_PID" 2>/dev/null
  wait "$REC_PID" 2>/dev/null
  echo "[run_lane_record] 녹화 저장 완료. (recorded_videos/ 의 최신 run_*.mp4)"
}
trap 'stop_rec' INT TERM

ros2 launch hackathon2026 lane_only_launch.py

stop_rec
