"""
motor_driver.py

D-Racer 실제 차량 모터 출력만 담당하는 파일입니다.
출제자 제공 D-Racer-Kit의 `topst_utils.d3racer.D3Racer`를 사용합니다.

역할:
1. drive_node에서 계산한 throttle, steering 값을 D3-G I2C/PCA9685 기반 차량 제어로 전달합니다.
2. dry_run=True이면 실제 모터를 움직이지 않고 로그만 출력합니다.
3. D-Racer-Kit 공식 control_node와 같은 기본값을 사용합니다.
   - i2c_bus=3
   - pca9685_addr=0x40
   - steering_channel=0
   - throttle_channel=1
"""


def clamp(value: float, min_value: float = -1.0, max_value: float = 1.0) -> float:
    return max(min_value, min(max_value, float(value)))


class MotorDriver:
    def __init__(
        self,
        dry_run=True,
        logger=None,
        i2c_bus=3,
        pca9685_addr=0x40,
        steering_channel=0,
        throttle_channel=1,
        steer_trim=0.0,
        invert_steering=False,
        invert_throttle=False,
    ):
        self.dry_run = bool(dry_run)
        self.logger = logger
        self.steer_trim = float(steer_trim)
        self.invert_steering = bool(invert_steering)
        self.invert_throttle = bool(invert_throttle)
        self.driver = None
        self._closed = False   # close() 후 재-stop 방지

        if not self.dry_run:
            try:
                from topst_utils.d3racer import D3Racer
                self.driver = D3Racer(
                    i2c_bus=int(i2c_bus),
                    pca9685_addr=int(pca9685_addr),
                    steering_channel=int(steering_channel),
                    throttle_channel=int(throttle_channel),
                )
                self._log('D3Racer motor backend loaded.')
            except Exception as exc:
                self._log(f'D3Racer load failed. Fallback to dry_run. reason={exc}')
                self.dry_run = True

    def _log(self, msg):
        if self.logger is not None:
            self.logger.info(str(msg))
        else:
            print(msg)

    def set_drive(self, throttle, steering):
        # 이미 닫힌 뒤에는 아무 것도 하지 않는다(닫힌 I2C 버스 접근 에러 방지).
        if self._closed:
            return

        throttle = clamp(throttle)
        steering = clamp(steering)

        if self.invert_throttle:
            throttle = -throttle
        if self.invert_steering:
            steering = -steering

        steering = clamp(steering + self.steer_trim)

        if self.dry_run:
            self._log(f'[DRY_RUN] throttle={throttle:.3f}, steering={steering:.3f}')
            return

        if self.driver is None:
            raise RuntimeError('No D3Racer backend is configured.')

        self.driver.set_steering_percent(steering)
        self.driver.set_throttle_percent(throttle)

    def stop(self):
        try:
            self.set_drive(0.0, 0.0)
        except Exception as exc:
            self._log(f'Failed to stop motor: {exc}')

    def close(self):
        if self._closed:
            return
        try:
            if self.driver is not None and hasattr(self.driver, 'close'):
                self.driver.close()
        except Exception:
            pass
        finally:
            self._closed = True
