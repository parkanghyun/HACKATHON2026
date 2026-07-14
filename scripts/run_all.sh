#!/usr/bin/env bash
# run_all.sh
#
# camera_node + (yolo_node) + aruco_node + drive_node를 한 번에 실행합니다.
#
# ── YOLO 켜기/끄기 ─────────────────────────────────────────────────
#   USE_YOLO=1  : 대회용 전체 스택(autonomous_car_launch.py) = camera+yolo+aruco+drive
#   USE_YOLO=0  : 욜로 빼고 'aruco + 라인디텍션'만(lane_aruco_launch.py) = camera+aruco+drive
#                 (4코어 보드에서 yolo 가 drive 를 굶기는 이슈 없이 순수 주행 확인/튜닝용.
#                  빨강 정지는 없어지지만 aruco 장애물 정지는 그대로 동작.)
#   기본값은 0(욜로 없음). 켜려면:  USE_YOLO=1 ./scripts/run_all.sh
#
# run_lane_record.sh 의 자동 녹화를 재활용해, 주행하는 동안 카메라 영상을
# 자동으로 저장합니다. 종료(Ctrl+C) 시 recorded_videos_new/run_N.mp4 로 저장됩니다.
#
# 사용법:
#   ./scripts/run_all.sh              # 욜로 없이 aruco + 라인
#   USE_YOLO=1 ./scripts/run_all.sh   # 대회용 전체 스택(욜로 포함)

cd ~/HACKATHON2026 || exit 1
source install/setup.bash

USE_YOLO=${USE_YOLO:-0}
if [ "$USE_YOLO" = "1" ]; then
  LAUNCH_FILE=autonomous_car_launch.py
  echo "[run_all] YOLO 포함 (대회용 전체 스택): $LAUNCH_FILE"
else
  LAUNCH_FILE=lane_aruco_launch.py
  echo "[run_all] YOLO 제외 (aruco + 라인디텍션만): $LAUNCH_FILE"
fi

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
  [ ${#alive[@]} -eq 0 ] && { echo "[run_all] 카메라 점유 프로세스 없음. OK"; return 0; }

  echo "[run_all] 카메라를 점유 중인 기존 프로세스 정리: ${alive[*]}"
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
    [ "$still" = 0 ] && { echo "[run_all] 카메라 해제 완료."; return 0; }
    sleep 1
  done
  echo "[run_all][경고] 일부 프로세스가 남아 있습니다. 'pgrep -af opencv_node' 로 확인하세요."
}
free_camera

echo "[run_all] 카메라 자동 녹화 ON -> recorded_videos_new/run_*.mp4"
python3 scripts/record_topic.py &
REC_PID=$!

# 종료 시 녹화기에 SIGINT 를 보내 영상 파일을 안전하게 저장하고 정리
STOPPED=0
stop_rec() {
  [ "$STOPPED" = 1 ] && return
  STOPPED=1
  kill -INT "$REC_PID" 2>/dev/null
  wait "$REC_PID" 2>/dev/null
  echo "[run_all] 녹화 저장 완료. (recorded_videos_new/ 의 최신 run_*.mp4)"
}
trap 'stop_rec' INT TERM

ros2 launch hackathon2026 "$LAUNCH_FILE"

stop_rec
