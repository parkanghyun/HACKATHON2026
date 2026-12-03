# HACKATHON2026 - D-Racer-Kit Based

> **팀 프로젝트 · 2026 SEA:ME 자율주행 해커톤 (국민대학교 × 폭스바겐그룹코리아)**
> 원본 저장소: https://github.com/danieljyh13-jpg/HACKATHON2026 (커밋 이력 포함 그대로 가져옴)
>
> **박강현 담당: YOLO 객체 탐지**
> - 신호등·회전 표지판 학습 데이터 수집(`dataset/`)과 YOLO 모델 학습
> - `src/hackathon2026/hackathon2026/detection_node/` (`yolo_node.py`, `yolo_inference.py`): 카메라 영상 → `/detection/traffic_light`(red/green), `/detection/turn_sign`(left/right) 발행
> - 탐지 결과 예시: `cam_shots/yolo_overlay.png`
>
> 차선 주행·주행 상태 판단·장애물 회피 등 나머지 주행 로직은 팀원들과 함께 작업했습니다.

![대회 트랙](KakaoTalk_20260705_144147802_01.png)

출제자 제공 `D-Racer-Kit` 구조를 베이스로 정리한 해커톤용 프로젝트입니다.
우리가 기존에 잡은 핵심 구조인 `drive_node + detection_node`는 유지하고, 하드웨어 쪽은 공식 `topst_utils.D3Racer`를 사용하도록 맞췄습니다.

## 핵심 변경점

기존 우리 구조에서 바꾸지 않는 것:

- `drive_node`: 라인트레이싱 + 상태판단 + 하드코딩 + 모터 출력 총괄
- `detection_node`: YOLO 신호등/장애물/표지판 탐지
- `mission_hardcode.py`: 순간 하드코딩 주행
- `models/yolo/best.pt`: 학습 모델 저장 위치

출제자 베이스를 반영한 것:

- 공식 `camera` 패키지 사용
- 카메라 토픽은 `/camera/image/compressed`
- 공식 `topst_utils.d3racer.D3Racer`로 모터 제어
- 공식 설정 파일 `src/config/vehicle_config.yaml` 유지
- ROS2 워크스페이스 형태: `HACKATHON2026/src/<packages>`

## 최종 트리

```text
HACKATHON2026/
├── src/
│   ├── camera/              # 출제자 제공 카메라 패키지
│   ├── topst_utils/          # 출제자 제공 D3Racer/PCA9685/I2C 유틸
│   ├── control/              # 출제자 제공 수동/기본 제어 패키지, 참고용
│   ├── control_msgs/         # 출제자 제공 메시지
│   ├── joystick_msgs/        # 출제자 제공 메시지
│   ├── config/               # official vehicle_config + 우리 yaml
│   └── hackathon2026/        # 우리 자동주행 패키지
│       ├── hackathon2026/
│       │   ├── drive_node/
│       │   │   ├── drive_node.py
│       │   │   ├── lane_detection.py
│       │   │   ├── state_machine.py
│       │   │   ├── mission_hardcode.py
│       │   │   ├── motor_driver.py
│       │   │   └── motor_test.py
│       │   └── detection_node/
│       │       ├── yolo_node.py
│       │       └── yolo_inference.py
│       ├── launch/
│       └── models/yolo/
└── scripts/
```

## 처음 빌드

```bash
cd ~/HACKATHON2026
chmod +x scripts/*.sh
./scripts/build.sh
```

## 카메라 테스트

```bash
./scripts/run_camera.sh
```

다른 터미널에서:

```bash
cd ~/HACKATHON2026
source install/setup.bash
ros2 topic list
ros2 topic hz /camera/image/compressed
```

## 모터 단독 테스트

먼저 `src/config/hackathon2026_motor.yaml` 확인:

```yaml
dry_run: true
```

로그만 확인:

```bash
./scripts/run_motor_test.sh
```

바퀴를 공중에 띄우고 실제 테스트할 때만:

```yaml
dry_run: false
```

으로 바꾼 뒤 다시 실행합니다.

## 전체 자동주행 실행

```bash
./scripts/run_all.sh
```

또는 빌드와 실행을 한 번에:

```bash
./scripts/build_and_run.sh
```

## YOLO 모델 위치

학습 완료 모델은 여기에 넣습니다.

```text
src/hackathon2026/models/yolo/best.pt
```

용량이 크면 GitHub에는 올리지 말고, D3-G에 직접 복사해서 넣는 것을 추천합니다.

## 중요한 토픽

```text
/camera/image/compressed     # official camera_node 출력
/detection/traffic_light     # yolo_node 출력: red/green/unknown
/detection/obstacle          # yolo_node 출력: True/False
/detection/turn_sign         # yolo_node 출력: left/right/none
/drive/state                 # drive_node 현재 상태
/debug/lane_error            # 라인 중심 오차
```
