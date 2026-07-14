"""
drive_node.py

HACKATHON2026 차량의 핵심 주행 노드입니다.
출제자 제공 D-Racer-Kit 구조를 베이스로 하되, 우리가 정한 구조는 최대한 유지했습니다.

전체 역할:
1. official camera_node가 publish하는 `/camera/image/compressed`를 구독합니다.
2. lane_detection.py를 사용해 라인 중심 오차를 계산합니다.
3. detection_node가 publish하는 신호등/장애물/표지판 결과를 구독합니다.
4. state_machine.py로 현재 상태를 결정합니다.
5. mission_hardcode.py로 순간 하드코딩 주행을 실행할 수 있습니다.
6. motor_driver.py를 통해 D-Racer-Kit 공식 topst_utils.D3Racer 기반으로 모터를 출력합니다.

왜 이렇게 했는가:
- official D-Racer-Kit은 camera/control/topst_utils 같은 패키지를 제공합니다.
- 실제 모터 제어는 topst_utils.D3Racer가 이미 구현해두었으므로 그 방식을 사용합니다.
- 라인트레이싱 핵심 루프는 drive_node 하나 안에서 처리해 토픽 지연을 줄입니다.
"""

from pathlib import Path
from typing import Dict
import time
import math

import cv2
import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool, String, Float32

from hackathon2026.drive_node.lane_detection import LaneDetector
from hackathon2026.drive_node.state_machine import (
    StateMachine,
    TRAFFIC_RED_STOP,
    OBSTACLE_STOP,
    LANE_LOST,
    HARDCODE_MISSION,
    START_WAIT,
)
from hackathon2026.drive_node.mission_hardcode import HardcodedMission
from hackathon2026.drive_node.motor_driver import MotorDriver, clamp

# 조이스틱 비상정지(E-stop) 연동용. 워크스페이스에 joystick_msgs 가 없을 수도 있으므로
# import 실패해도 라인주행 자체는 되도록 방어적으로 처리한다.
try:
    from joystick_msgs.msg import Joystick as JoystickMsg
    _HAS_JOYSTICK_MSG = True
except Exception:  # pragma: no cover - 패키지 미빌드 환경 대비
    JoystickMsg = None
    _HAS_JOYSTICK_MSG = False


class DriveNode(Node):
    def __init__(self):
        super().__init__('drive_node')

        self.params_dict = self._load_yaml('hackathon2026_drive.yaml')
        self.motor_params = self._load_yaml('hackathon2026_motor.yaml')
        # 수동주행(joystick/control_node)이 쓰는 캘리브레이션과 동일한 조향 트림을 사용.
        # vehicle_config.yaml 의 STEER_TRIM 이 있으면 그것을 우선, 없으면 motor.yaml 값.
        self.vehicle_config = self._load_yaml('vehicle_config.yaml')
        steer_trim = float(self.motor_params.get('steer_trim', 0.0))
        if self.vehicle_config.get('STEER_TRIM') is not None:
            steer_trim = float(self.vehicle_config.get('STEER_TRIM'))

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.image_topic = str(self.params_dict.get('image_topic', '/camera/image/compressed'))
        self.lane_detector = LaneDetector(self.params_dict.get('lane', {}))
        self.state_machine = StateMachine(
            detection_timeout_sec=float(self.params_dict.get('detection_timeout_sec', 1.0)),
            # 출발 신호등 로직. 기본 False = 신호등 없이 아밍 끝나면 바로 주행(현재 테스트).
            # 대회장에선 drive.yaml 에서 start_wait_enabled: true 로 켠다.
            start_wait_enabled=bool(self.params_dict.get('start_wait_enabled', False)),
            require_red_before_green=bool(self.params_dict.get('require_red_before_green', True)),
            green_confirm_frames=int(self.params_dict.get('green_confirm_frames', 3)),
            # [테스트 토글] false 면 신호등(빨강정지/초록출발) 무시하고 차선주행만. 기본 true.
            traffic_light_enabled=bool(self.params_dict.get('traffic_light_enabled', True)),
        )
        self.hardcode = HardcodedMission()
        self.motor = MotorDriver(
            dry_run=bool(self.motor_params.get('dry_run', True)),
            logger=self.get_logger(),
            i2c_bus=int(self.motor_params.get('i2c_bus', 3)),
            pca9685_addr=int(self.motor_params.get('pca9685_addr', 0x40)),
            steering_channel=int(self.motor_params.get('steering_channel', 1)),
            throttle_channel=int(self.motor_params.get('throttle_channel', 0)),
            steer_trim=steer_trim,
            invert_steering=bool(self.motor_params.get('invert_steering', False)),
            invert_throttle=bool(self.motor_params.get('invert_throttle', False)),
        )

        # ESC 아밍: motor_test 는 중립 4초 유지 후에야 스로틀을 줘서 바퀴가 돌았다.
        # drive_node 는 첫 카메라 프레임(기동 후 ~0.1초)에 곧바로 스로틀을 쏴 ESC 가 아밍될
        # 시간이 없어 차가 안 나갔다. 부팅 후 arm_hold_sec 동안은 중립만 유지해 ESC 를 깨운다.
        self._boot_time = time.time()
        self._arm_hold_sec = float(self.motor_params.get('arm_hold_sec', 3.0))
        self._armed_logged = False

        # motor_test 와 동일 원리: 주행 스로틀을 motor.yaml 의 test_throttle 에서 직접 읽는다.
        # (drive.yaml 의 base_speed 대신 -> motor_test 로 검증된 값 그대로 모터에 전달)
        self.base_speed = float(self.motor_params.get('test_throttle', 0.06))
        # ---- [적응형 속도] 직진 빠르게 + 커브 자동 감속 ----
        #   커브 지표로 |steering| 을 쓴다(P+D 합성이라 커브 진입 순간 D항이 먼저 올라 '미리' 감속).
        #   |steering|=0(직진) -> straight_speed / |steering|=max(급커브) -> curve_speed 로 선형 감속.
        #   급변 방지 EMA(throttle_alpha)로 속도 변화를 부드럽게. enable=false 면 기존 정속(base_speed).
        self.adaptive_speed = bool(self.params_dict.get('adaptive_speed_enable', False))
        self.straight_speed = float(self.params_dict.get('straight_speed', self.base_speed))
        self.curve_speed = float(self.params_dict.get('curve_speed', self.base_speed))
        # 감속 곡선 지수(>1 = 직진속도를 더 오래 유지하다 커브에서 급감속 / 1 = 선형).
        self.curve_slow_gamma = float(self.params_dict.get('curve_slow_gamma', 1.0))
        # throttle EMA 계수(0~1). 클수록 즉각 반응, 작을수록 부드럽게. 0.35 ≈ 몇 프레임에 걸쳐 변화.
        self.throttle_alpha = float(self.params_dict.get('throttle_alpha', 0.35))
        self._throttle_ema = self.straight_speed if self.adaptive_speed else self.base_speed
        # 지그재그 탐색 속도: 주행 스로틀(base_speed) 기준. drive.yaml 로 배수 조절 가능(기본 1.0).
        self.lost_lane_speed = self.base_speed * float(self.params_dict.get('lost_speed_ratio', 1.0))
        # 차선 로스트 시: 멈추지 않고 지그재그(스윕)로 재탐색. 안전장치 다수.
        self.lost_lane_recovery = bool(self.params_dict.get('lost_lane_recovery', True))
        # 마지막 차선 쪽 스윕 진폭(0~1, max_steering 대비). 너무 크면 옆 차선 침범 위험.
        self.lost_search_amp = float(self.params_dict.get('lost_search_amp', 0.35))
        # 반대쪽 스윕은 이 비율만큼만(작게 -> 좌우 차선 뒤바뀜 방지)
        self.lost_search_away_ratio = float(self.params_dict.get('lost_search_away_ratio', 0.4))
        # 좌우 한 번 왕복하는 주기(초). 짧을수록 빨리 흔듦
        self.lost_search_period_sec = float(self.params_dict.get('lost_search_period_sec', 1.2))
        # 진폭 램프업 시간(초): 살짝 잃으면 작게, 오래 못 찾을수록 서서히 크게
        self.lost_search_ramp_sec = float(self.params_dict.get('lost_search_ramp_sec', 0.6))
        # 이 시간(초) 넘게 못 찾으면 완전 정지(안전)
        self.lost_stop_timeout_sec = float(self.params_dict.get('lost_stop_timeout_sec', 2.5))
        # [보완] 스윕을 '잃기 직전 조향' 중심으로 유지하는 비율(커브 따라가기)
        self.lost_center_hold = float(self.params_dict.get('lost_center_hold', 0.6))
        # [보완] 오래 못 찾을수록 스윕을 넓히되 이 값까지만(상한)
        self.lost_search_max_amp = float(self.params_dict.get('lost_search_max_amp', 0.5))
        # [보완] base_amp -> max_amp 로 넓히는 데 걸리는 시간(초)
        self.lost_widen_sec = float(self.params_dict.get('lost_widen_sec', 1.5))
        # [보완] 많이 흔들수록 속도 줄이는 정도(0~1)
        self.lost_slowdown = float(self.params_dict.get('lost_slowdown', 0.4))
        self._lost_start_time = None
        self._lost_dir = 0.0
        self._last_cmd_steering = 0.0
        self.steering_kp = float(self.params_dict.get('steering_kp', 0.75))
        # [중앙선 유지] D항 게인. 오차 '변화율'을 보고 이탈 전에 미리 꺾어 중앙을 계속 문다.
        self.steering_kd = float(self.params_dict.get('steering_kd', 0.8))
        self.max_steering = float(self.params_dict.get('max_steering', 0.7))
        # PD 제어용: 직전 프레임의 중앙선 이탈량(error). D항 계산에 사용.
        self._last_error = 0.0
        # 분기(fork) 집중 로직이 켜지고 꺼지는 '순간'만 로그로 남기기 위한 직전 상태.
        self._last_focus_state = 'NORMAL'
        # [신호등 로그] RUN ALL 에서도 traffic_motor_test 처럼 신호등 반응을 보기 위한 직전 상태.
        #   매 프레임이 아니라 '값이 바뀌는 순간'만 찍는다(스팸 방지). traffic_callback/image_callback 에서 사용.
        self._last_traffic_log = 'unknown'
        self._last_drive_state = None
        self._last_started_log = None
        self.debug_view = bool(self.params_dict.get('debug_view', False))
        self.auto_hardcode_when_lane_lost = bool(
            self.params_dict.get('auto_hardcode_when_lane_lost', False)
        )

        # 조이스틱 비상정지(E-stop): 수동주행처럼 게임패드 X버튼으로 언제든 정지.
        # joystick_node 가 latch 한 e_stop_en=True 를 받으면 자율주행 중에도 즉시 멈춘다.
        self.enable_joystick_estop = bool(self.params_dict.get('enable_joystick_estop', True))
        self.joystick_topic = str(self.params_dict.get('joystick_topic', '/joystick'))
        self.estop_latched = False

        self.image_sub = self.create_subscription(
            CompressedImage,
            self.image_topic,
            self.image_callback,
            qos,
        )
        self.traffic_sub = self.create_subscription(
            String,
            '/detection/traffic_light',
            self.traffic_callback,
            1,
        )
        self.obstacle_sub = self.create_subscription(
            Bool,
            '/detection/obstacle',
            self.obstacle_callback,
            1,
        )
        self.turn_sign_sub = self.create_subscription(
            String,
            '/detection/turn_sign',
            self.turn_sign_callback,
            1,
        )

        if self.enable_joystick_estop and _HAS_JOYSTICK_MSG:
            self.joystick_sub = self.create_subscription(
                JoystickMsg,
                self.joystick_topic,
                self.joystick_callback,
                1,
            )
            self.get_logger().info(
                f'Joystick E-stop enabled on {self.joystick_topic} (press X to stop).'
            )
        elif self.enable_joystick_estop and not _HAS_JOYSTICK_MSG:
            self.get_logger().warn(
                'enable_joystick_estop=true 이지만 joystick_msgs 를 import 하지 못했습니다. '
                'E-stop 없이 주행합니다.'
            )

        self.debug_lane_error_pub = self.create_publisher(Float32, '/debug/lane_error', 1)
        self.state_pub = self.create_publisher(String, '/drive/state', 1)

        self.get_logger().info(
            f'drive_node started. image_topic={self.image_topic}, base_speed={self.base_speed}'
        )

    def _workspace_src_root(self) -> Path:
        # .../HACKATHON2026/src/hackathon2026/hackathon2026/drive_node/drive_node.py
        # parents[3] == .../HACKATHON2026/src
        return Path(__file__).resolve().parents[3]

    def _load_yaml(self, filename: str) -> Dict:
        candidates = [
            self._workspace_src_root() / 'config' / filename,
            Path.cwd() / 'src' / 'config' / filename,
            Path.cwd() / 'config' / filename,
            Path.home() / 'D-Racer-Kit' / 'src' / 'config' / filename,
            Path.home() / 'HACKATHON2026' / 'src' / 'config' / filename,
        ]
        for path in candidates:
            if path.exists():
                with open(path, 'r', encoding='utf-8') as f:
                    return yaml.safe_load(f) or {}
        self.get_logger().warn(f'Config file not found: {filename}. Using defaults.')
        return {}

    def traffic_callback(self, msg: String):
        self.state_machine.update_traffic_light(msg.data)
        # [신호등 로그] 감지값이 바뀌는 순간만 찍는다. saw_red/green_streak/started 로
        #   '왜 아직 출발 안 하는지'(빨강 아직 못 봄, 초록 연속 부족 등)를 실시간으로 알 수 있다.
        sm = self.state_machine
        if sm.traffic_light != self._last_traffic_log:
            self.get_logger().info(
                f'[신호등] {self._last_traffic_log} -> {sm.traffic_light}  '
                f'(saw_red={sm._saw_red}, green_streak={sm._green_streak}, started={sm.started})'
            )
            self._last_traffic_log = sm.traffic_light

    def obstacle_callback(self, msg: Bool):
        self.state_machine.update_obstacle(msg.data)

    def joystick_callback(self, msg):
        # control_node 와 동일하게 latch: 한 번 걸리면 재시작 전까지 계속 정지.
        if bool(msg.e_stop_en) and not self.estop_latched:
            self.estop_latched = True
            self.motor.stop()
            self.get_logger().warning('E-STOP latched by joystick. Motor stopped until restart.')

    def turn_sign_callback(self, msg: String):
        self.state_machine.update_turn_sign(msg.data)
        # 필요 시 표지판을 조건으로 하드코딩 미션을 시작합니다.
        # if msg.data == 'left' and not self.hardcode.active:
        #     self.hardcode.start('roundabout_exit_left')
        # elif msg.data == 'right' and not self.hardcode.active:
        #     self.hardcode.start('roundabout_exit_right')

    def _decode_compressed_image(self, msg: CompressedImage):
        raw_data = np.frombuffer(msg.data, dtype=np.uint8)
        frame = cv2.imdecode(raw_data, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('Failed to decode compressed image')
        return frame

    def image_callback(self, msg: CompressedImage):
        # 비상정지가 걸려 있으면 어떤 명령도 내리지 않고 정지 유지.
        if self.estop_latched:
            self.motor.stop()
            self.state_pub.publish(String(data='ESTOP'))
            return

        # ESC 아밍 홀드: 부팅 직후 일정 시간은 중립만 유지해 ESC 가 깨어나게 한다.
        # (이 홀드가 없으면 ESC 가 아밍 안 돼 어떤 스로틀에도 반응하지 않는다.)
        if (time.time() - self._boot_time) < self._arm_hold_sec:
            self.motor.set_drive(0.0, 0.0)
            self.state_pub.publish(String(data='ARMING'))
            return
        if not self._armed_logged:
            self._armed_logged = True
            self.get_logger().info('ESC arming hold complete. Driving enabled.')

        try:
            frame = self._decode_compressed_image(msg)
        except Exception as exc:
            self.get_logger().error(f'image decode failed: {exc}')
            self.motor.stop()
            return

        lane = self.lane_detector.detect(frame)
        self.debug_lane_error_pub.publish(Float32(data=float(lane.error)))

        # [분기 로직 가시화] fork(갈림길) 집중 주행이 켜지고 꺼지는 순간만 로그로 남긴다.
        #   매 프레임이 아니라 '상태 전환' 때만 찍어, 어느 구간에서 fork 로직이 발동했는지
        #   실주행 로그로 바로 확인할 수 있게 한다. (진입/해제 각각 1줄)
        if lane.focus_state != self._last_focus_state:
            if lane.focus_state != 'NORMAL':
                self.get_logger().info(
                    f'[FORK] ON  -> {lane.focus_state}  '
                    f'(err={lane.error:+.2f}, mode={lane.mode}, lane_w={lane.lane_width:.0f}px)'
                )
            else:
                self.get_logger().info(
                    f'[FORK] OFF -> NORMAL 복귀  (err={lane.error:+.2f})'
                )
            self._last_focus_state = lane.focus_state

        if self.auto_hardcode_when_lane_lost and (not lane.visible) and (not self.hardcode.active):
            self.hardcode.start('lane_lost_straight')

        state = self.state_machine.decide(
            lane_visible=lane.visible,
            hardcode_active=self.hardcode.active,
        )
        throttle, steering = self._compute_drive_command(state, lane.error)

        # [신호등/상태 로그] traffic_motor_test 처럼 상태가 바뀌는 순간만 찍는다.
        #   출발(START_WAIT 해제) 순간과 빨강정지/주행 전환을 실주행 로그로 바로 확인.
        sm = self.state_machine
        if self._last_started_log is False and sm.started is True:
            self.get_logger().info(
                f'[출발] START_WAIT 해제 -> 주행 시작 (saw_red={sm._saw_red}, green_streak={sm._green_streak})'
            )
        self._last_started_log = sm.started
        if state != self._last_drive_state:
            self.get_logger().info(
                f'[상태] {self._last_drive_state} -> {state}  '
                f'신호등={sm.traffic_light} throttle={throttle:.2f} steer={steering:+.2f}'
            )
            self._last_drive_state = state

        self.motor.set_drive(throttle, steering)
        self.state_pub.publish(String(data=state))

        if self.debug_view:
            cv2.putText(lane.debug_image, f'state={state}', (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(lane.debug_image, f'thr={throttle:.2f}, steer={steering:.2f}', (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow('drive_node_debug', lane.debug_image)
            cv2.waitKey(1)

    def _compute_drive_command(self, state: str, lane_error: float):
        if state == HARDCODE_MISSION:
            output = self.hardcode.update()
            return clamp(output.throttle), clamp(output.steering)

        if state in (TRAFFIC_RED_STOP, OBSTACLE_STOP, START_WAIT):
            # START_WAIT: 출발 신호(초록불) 전까지 정지. 스로틀 0(중립)이라 ESC 아밍은 유지된다.
            return 0.0, 0.0

        if state != LANE_LOST:
            # 로스트 상태에서 벗어나면 탐색 상태 리셋(재발견 즉시 정상 복귀)
            self._lost_start_time = None

        if state == LANE_LOST:
            if not self.lost_lane_recovery:
                return clamp(self.lost_lane_speed), 0.0

            now = time.time()
            if self._lost_start_time is None:
                # 로스트 시작 순간의 마지막 차선 방향을 고정 기억.
                self._lost_start_time = now
                if lane_error > 0.02:
                    self._lost_dir = 1.0          # 차선이 오른쪽에 있었음
                elif lane_error < -0.02:
                    self._lost_dir = -1.0         # 왼쪽
                elif self._lost_dir == 0.0:
                    self._lost_dir = 1.0          # 정보 없으면 기본 오른쪽부터

            t = now - self._lost_start_time

            # [안전1] 너무 오래 못 찾으면 완전 정지(벽/코스이탈 방지)
            if t > self.lost_stop_timeout_sec:
                return 0.0, 0.0

            # [안전2] 진폭 램프업: 처음엔 아주 작게(급출발 방지)
            ramp = min(1.0, t / max(1e-3, self.lost_search_ramp_sec))
            # [보완] 시간 지날수록 스윕을 서서히 넓힘(상한 lost_search_max_amp)
            widen = min(1.0, t / max(1e-3, self.lost_widen_sec))
            cur_amp = self.lost_search_amp + (self.lost_search_max_amp - self.lost_search_amp) * widen

            # 좌우 왕복 위상 (-1 ~ 1). +면 우측 조향, -면 좌측 조향.
            phase = math.sin(2.0 * math.pi * t / max(1e-3, self.lost_search_period_sec))

            # [안전3] 마지막 차선 쪽으로 편향: 그쪽 스윕은 크게, 반대쪽은 away_ratio 만큼만.
            same_side = (phase * self._lost_dir) > 0
            amp = cur_amp if same_side else (cur_amp * self.lost_search_away_ratio)
            sweep = phase * amp * ramp  # 정규화된 스윕(-1~1 범위)

            # [보완] 스윕 중심을 '잃기 직전 조향'으로 -> 커브 중 놓쳐도 그 방향으로 돌며 탐색
            center = self._last_cmd_steering * self.lost_center_hold

            # [안전4] 항상 max_steering 안으로 제한
            steering = clamp(
                center + sweep * self.max_steering,
                -self.max_steering,
                self.max_steering,
            )
            # [안전5] 저속 전진 + 많이 흔들수록 감속(옆으로 튀는 것 방지)
            throttle = clamp(self.lost_lane_speed * (1.0 - self.lost_slowdown * abs(sweep)))
            return throttle, steering

        # ---- 중앙선 유지 PD 제어 ----
        # P: 지금 중앙선에서 벗어난 만큼 꺾는다.
        # D: 벗어나는 '속도'를 보고 미리 반대로 꺾어, 크게 이탈하기 전에 잡고 중앙을 계속 문다.
        #    (P만 쓰면 많이 벗어난 뒤에야 세게 꺾어서 늦고 좌우로 불안정해짐)
        d_error = clamp(lane_error - self._last_error, -0.3, 0.3)  # 프레임당 변화(스파이크 제한)
        self._last_error = lane_error

        steering = clamp(
            self.steering_kp * lane_error + self.steering_kd * d_error,
            -self.max_steering,
            self.max_steering,
        )
        self._last_cmd_steering = steering  # 로스트 시 스윕 중심으로 사용

        # [적응형 속도] 직진(|steering|≈0)=straight_speed, 급커브(|steering|=max)=curve_speed.
        if self.adaptive_speed:
            curve_f = min(1.0, abs(steering) / max(1e-6, self.max_steering))
            curve_f = curve_f ** self.curve_slow_gamma
            target = self.straight_speed + (self.curve_speed - self.straight_speed) * curve_f
            # EMA 로 부드럽게(1프레임 조향 스파이크로 속도가 홱 튀는 것 방지)
            self._throttle_ema += self.throttle_alpha * (target - self._throttle_ema)
            throttle = clamp(self._throttle_ema)
        else:
            throttle = clamp(self.base_speed)
        return throttle, steering

    def destroy_node(self):
        self.get_logger().info('Stopping motor before shutdown.')
        self.motor.stop()
        self.motor.close()
        if self.debug_view:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DriveNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('KeyboardInterrupt. drive_node shutting down.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()