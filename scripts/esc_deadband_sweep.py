#!/usr/bin/env python3
"""ESC 데드밴드/중립 드리프트 진단.

스로틀%가 아니라 '펄스폭(µs)'을 중립 1500 에서 10µs 씩 직접 올리며,
'바퀴가 처음 도는 µs'를 찾는다. -> ESC 의 실제 전진 데드밴드 끝을 측정.

판독:
  - 예전 0.18 로 잘 갔음 = 1590µs 에서 돌았다는 뜻.
  - 지금 처음 도는 µs 가 1610~1640 이면 -> ESC 중립/데드밴드가 위로 밀렸음(드리프트).
    이 경우 원인은 배터리/코드가 아니라 'ESC 캘리브레이션'. -> ESC 재캘리브레이션으로 복구.
  - 1590 근처에서 이미 돌면 -> ESC 정상. 다른 곳을 본다.

각 단계에서 화면에 µs 와 그에 해당하는 throttle% 를 찍는다.
★ 바퀴가 '처음 도는 순간'의 µs 를 눈으로 보고 기억(또는 캡처)할 것.
★ 안전: 바퀴를 띄우거나 차를 붙잡고 실행. 먼저 실행 중 launch 를 Ctrl-C 로 끌 것.
"""
import time
from topst_utils.d3racer import D3Racer

TH_CH = 0          # motor.yaml throttle_channel
ARM_US = 1500      # 중립
START_US = 1500
END_US = 1700
STEP_US = 10
HOLD_SEC = 1.2
ARM_SEC = 5.0      # 예전 잘 되던 조건과 맞춰 넉넉히 아밍


def main():
    r = D3Racer(i2c_bus=3, pca9685_addr=0x40, steering_channel=1, throttle_channel=0)
    pwm = r.pwm
    try:
        print(f"ESC 아밍: 중립({ARM_US}us) {ARM_SEC:.0f}초 유지...")
        pwm.set_pulse_us(TH_CH, ARM_US)
        time.sleep(ARM_SEC)

        print("펄스폭을 10us 씩 올립니다. '바퀴가 처음 도는 us' 를 보세요.\n")
        us = START_US
        while us <= END_US:
            pct = (us - 1500) / 500.0
            pwm.set_pulse_us(TH_CH, us)
            print(f"  {us} us   (throttle {pct:+.2f})")
            time.sleep(HOLD_SEC)
            us += STEP_US

        print("\n완료. 중립으로 복귀.")
        pwm.set_pulse_us(TH_CH, ARM_US)
        time.sleep(0.5)
    finally:
        r.close()


if __name__ == "__main__":
    main()
