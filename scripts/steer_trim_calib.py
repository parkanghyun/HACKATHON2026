#!/usr/bin/env python3
"""조향 트림 캘리브레이션.

스로틀은 중립(바퀴 안 굴러감, 안전)으로 두고, 조향 서보만 여러 값으로 놓는다.
★ 앞바퀴가 '정확히 정면(직진)'을 보는 값을 눈으로 찾아서 그 값을 STEER_TRIM 으로 쓴다.

원리: drive_node/MotorDriver 는 컨트롤러가 '직진(0)'을 명령할 때 실제로
      set_steering_percent(steer_trim) 을 출력한다. 따라서 '바퀴가 정면인 steering%'
      가 곧 올바른 steer_trim 값이다.

사용:
  # 여러 값을 순서대로 보여줌 (기본)
  python3 scripts/steer_trim_calib.py
  # 특정 값 하나만 계속 유지하며 미세조정 확인
  python3 scripts/steer_trim_calib.py 0.02

찾은 값을 두 곳에 적는다:
  - src/config/vehicle_config.yaml  STEER_TRIM: <값>   (drive_node 가 실제로 쓰는 값)
  - src/config/hackathon2026_motor.yaml  steer_trim: <값>  (motor_test 일관성)

★ 먼저 실행 중 launch 를 Ctrl-C 로 끌 것(I2C 충돌 방지).
"""
import sys
import time
from topst_utils.d3racer import D3Racer

# motor.yaml 과 동일 채널
r = D3Racer(i2c_bus=3, pca9685_addr=0x40, steering_channel=1, throttle_channel=0)
try:
    r.set_throttle_percent(0.0)  # 중립: 안 굴러감

    if len(sys.argv) > 1:
        val = float(sys.argv[1])
        print(f"steering={val:+.3f} 고정. 앞바퀴가 정면이면 이 값이 STEER_TRIM. (Ctrl-C 종료)")
        r.set_steering_percent(val)
        while True:
            time.sleep(1.0)
    else:
        vals = [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15]
        print("각 값에서 3초간 멈춥니다. 앞바퀴가 '정면'을 보는 값을 기억하세요.\n")
        for v in vals:
            print(f"  steering = {v:+.3f}")
            r.set_steering_percent(v)
            time.sleep(3.0)
        print("\n완료. 정면이던 값 = STEER_TRIM. 그 값으로 다시:")
        print("  python3 scripts/steer_trim_calib.py <값>   으로 미세확인 가능")
finally:
    r.set_steering_percent(0.0)
    r.set_throttle_percent(0.0)
    r.close()
