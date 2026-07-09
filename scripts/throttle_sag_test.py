#!/usr/bin/env python3
"""부하 중 전압 강하(sag) 측정.

스로틀을 0.15 -> 0.35 로 단계별로 주면서, 각 단계에서 INA219 로 버스전압/전류를
읽어 '출발 임계값이 왜 올라갔는지'를 판별한다.

판독:
  - 어느 스로틀에서 전류가 확 늘고 전압이 뚝 떨어지는지 본다.
  - 낮은 스로틀(0.18)에서 전류는 흐르는데(모터가 힘쓰는데) 전압이 7.0V 밑으로
    꺼지면 -> 배터리 내부저항↑(부하 sag) = 팩 문제.
  - 낮은 스로틀에서 전류가 거의 안 흐르면 -> ESC 데드밴드/아밍 문제.

★ 안전: 반드시 바퀴를 띄우거나 차를 붙잡고 실행.
★ 먼저 실행 중인 launch(주행/수동) 를 Ctrl-C 로 끌 것 (I2C 충돌 방지).
"""
import time
from topst_utils.d3racer import D3Racer

try:
    from smbus2 import SMBus
except Exception:
    from smbus import SMBus

INA_BUS = 3
INA_ADDR = 0x42
R_SHUNT = 0.1  # ohm (보드 표준). 다르면 전류 절대값만 비례로 보정됨.


def ina_read(bus):
    d = bus.read_i2c_block_data(INA_ADDR, 0x02, 2)      # bus voltage reg
    vbus = (((d[0] << 8) | d[1]) >> 3) * 4 / 1000.0
    s = bus.read_i2c_block_data(INA_ADDR, 0x01, 2)      # shunt voltage reg (signed, 10uV)
    raw = (s[0] << 8) | s[1]
    if raw >= 0x8000:
        raw -= 0x10000
    vshunt = raw * 10e-6
    amps = vshunt / R_SHUNT
    return vbus, amps


def main():
    ina = SMBus(INA_BUS)
    r = D3Racer(i2c_bus=3, pca9685_addr=0x40, steering_channel=1, throttle_channel=0)
    try:
        v0, a0 = ina_read(ina)
        print(f"[무부하] Vbus={v0:.2f}V  I={a0*1000:.0f}mA")
        print("ESC 아밍: 중립 3초...")
        r.set_throttle_percent(0.0)
        time.sleep(3.0)

        for thr in (0.15, 0.18, 0.20, 0.25, 0.30, 0.35):
            r.set_throttle_percent(thr)
            vmin = 99.0
            amax = 0.0
            t_end = time.time() + 1.5
            while time.time() < t_end:
                v, a = ina_read(ina)
                vmin = min(vmin, v)
                amax = max(amax, a)
                time.sleep(0.05)
            moved = "전류많음(모터힘씀)" if amax > 0.5 else "전류적음"
            print(f"thr={thr:.2f}  Vbus_min={vmin:.2f}V  I_max={amax*1000:4.0f}mA  -> {moved}")
            r.set_throttle_percent(0.0)
            time.sleep(0.6)
        print("완료. 낮은 스로틀에서 전압이 7.0V 밑으로 꺼지면 배터리 부하 sag.")
    finally:
        r.set_throttle_percent(0.0)
        r.close()
        ina.close()


if __name__ == "__main__":
    main()
