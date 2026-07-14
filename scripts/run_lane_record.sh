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

# ── [카메라 충돌 방지 가드] ──────────────────────────────────────────
#   D-Racer-Kit 대시보드(opencv_node) 나 이전 실행의 잔여 camera_node 가
#   /dev/video 를 붙잡고 있으면, 이번 camera_node 가 장치를 못 열어
#   프레임 0 -> drive_node 콜백 미실행 -> "모터가 안 도는" 증상이 생긴다.
#   (부모 launch 만 죽이면 자식 노드가 고아로 남아 카메라를 계속 문다 -> 자식까지 정리)
#   그래서 주행을 시작하기 전에 카메라를 점유하는 경쟁 프로세스를 확실히 종료한다.
#   패턴은 실행 파일 경로 조각으로 지정해, 소스 파일을 편집 중인 에디터는 건드리지 않는다.
CAM_HOLDERS=(
  'dashboard.launch.py'          # D-Racer-Kit 대시보드 (부모 launch)
  'lib/opencv/opencv_node'       #  └ 카메라를 직접 점유하는 노드 (핵심 원인)
  'lib/monitor/monitor_node'     #  └ 대시보드 노드
  'lib/battery/battery_node'     #  └ 배터리 노드
  'lib/camera/camera_node'       # 이전 실행에서 남은 우리 camera_node
  'lib/hackathon2026/drive_node' # 이전 실행에서 남은 우리 drive_node
)
free_camera() {
  local p alive=()
  for p in "${CAM_HOLDERS[@]}"; do
    pgrep -f "$p" >/dev/null 2>&1 && alive+=("$p")
  done
  [ ${#alive[@]} -eq 0 ] && { echo "[run_lane_record] 카메라 점유 프로세스 없음. OK"; return 0; }

  echo "[run_lane_record] 카메라를 점유 중인 기존 프로세스 정리: ${alive[*]}"
  for p in "${CAM_HOLDERS[@]}"; do pkill -INT  -f "$p" 2>/dev/null; done
  sleep 2
  for p in "${CAM_HOLDERS[@]}"; do pkill -KILL -f "$p" 2>/dev/null; done

  # 장치가 실제로 풀릴 때까지 최대 ~5초 대기
  local i still
  for i in 1 2 3 4 5; do
    still=0
    for p in "${CAM_HOLDERS[@]}"; do
      pgrep -f "$p" >/dev/null 2>&1 && still=1
    done
    [ "$still" = 0 ] && { echo "[run_lane_record] 카메라 해제 완료."; return 0; }
    sleep 1
  done
  echo "[run_lane_record][경고] 일부 프로세스가 남아 있습니다. 'pgrep -af opencv_node' 로 확인하세요."
}
free_camera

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
