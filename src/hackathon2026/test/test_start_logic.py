#!/usr/bin/env python3
"""
test_start_logic.py

drive_node 의 "출발 신호등 로직(START_WAIT)" 이 제대로 되는지 검증하는 테스트.

- 실제 drive_node 가 쓰는 StateMachine 클래스를 그대로 불러서 신호등 시퀀스를 흉내낸다.
  (모터/카메라/ROS 불필요 -> 하드웨어 없이 몇 밀리초면 끝난다)
- drive_node 가 drive.yaml 키를 StateMachine 에 넘기는 '배선'도 함께 검사한다
  (키 오타로 조용히 기본값이 먹는 사고를 잡는다).

실행:
    python3 src/hackathon2026/test/test_start_logic.py        # 직접 실행(요약 출력)
    pytest  src/hackathon2026/test/test_start_logic.py        # pytest 로도 동작

한 프레임 = update_traffic_light() 한 번 호출 = detection 토픽 1개 수신에 해당.
decide() 는 매 카메라 프레임마다 불리는 것과 같다.
"""

import sys
from pathlib import Path

# 스크립트 직접 실행 시 hackathon2026 패키지를 import 할 수 있게 경로 추가.
# 이 파일: .../src/hackathon2026/test/test_start_logic.py -> parents[1] == .../src/hackathon2026
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hackathon2026.drive_node.state_machine import (  # noqa: E402
    StateMachine, START_WAIT, NORMAL_DRIVE, TRAFFIC_RED_STOP, OBSTACLE_STOP,
)


# ---------------------------------------------------------------------------
# 헬퍼: 신호등 프레임 시퀀스를 흘려보내고 상태를 반환
# ---------------------------------------------------------------------------
def feed(sm, values):
    """신호등 값 리스트를 순서대로 넣고, 각 프레임의 decide() 결과 리스트를 반환."""
    out = []
    for v in values:
        sm.update_traffic_light(v)
        out.append(sm.decide(lane_visible=True))
    return out


# ---------------------------------------------------------------------------
# 테스트 케이스들 (pytest 가 자동 수집; 직접 실행 시 아래 runner 가 호출)
# ---------------------------------------------------------------------------
def test_feature_off_launches_immediately():
    """기능 OFF(테스트 기본): 신호등 무시하고 곧바로 주행."""
    sm = StateMachine(start_wait_enabled=False)
    assert sm.started is True
    assert sm.decide(lane_visible=True) == NORMAL_DRIVE, "OFF면 부팅 즉시 주행이어야 함"


def test_policy_b_full_sequence():
    """정책 B: 부팅 -> (빨강) -> 초록3 확정 시 출발."""
    sm = StateMachine(start_wait_enabled=True, require_red_before_green=True,
                      green_confirm_frames=3)
    assert sm.decide() == START_WAIT, "부팅 직후엔 대기여야 함"
    # 빨강 1프레임: 아직 대기
    assert feed(sm, ['red'])[-1] == START_WAIT
    # 초록 1,2프레임: 아직 대기(3 미만)
    assert feed(sm, ['green'])[-1] == START_WAIT
    assert feed(sm, ['green'])[-1] == START_WAIT
    # 초록 3프레임: 출발
    assert feed(sm, ['green'])[-1] == NORMAL_DRIVE, "빨강 뒤 초록3이면 출발해야 함"
    assert sm.started is True


def test_policy_b_green_without_red_blocks():
    """정책 B: 빨강을 못 본 채 초록만 오면 절대 출발 안 함(부팅 초록 오탐 방지)."""
    sm = StateMachine(start_wait_enabled=True, require_red_before_green=True,
                      green_confirm_frames=3)
    states = feed(sm, ['green'] * 10)
    assert all(s == START_WAIT for s in states), "빨강 없이 초록만이면 계속 대기여야 함"
    assert sm.started is False


def test_policy_a_green_only_launches():
    """정책 A(require_red_before_green=False): 빨강 없이 초록3이면 출발."""
    sm = StateMachine(start_wait_enabled=True, require_red_before_green=False,
                      green_confirm_frames=3)
    states = feed(sm, ['green', 'green', 'green'])
    assert states[-1] == NORMAL_DRIVE, "정책 A는 빨강 없이 초록3이면 출발"


def test_green_streak_resets_on_interrupt():
    """초록 연속이 중간에 끊기면(unknown/red) 카운트 리셋되어 다시 3연속 필요."""
    sm = StateMachine(start_wait_enabled=True, require_red_before_green=True,
                      green_confirm_frames=3)
    feed(sm, ['red'])
    feed(sm, ['green', 'green'])          # 2연속
    assert sm.decide() == START_WAIT
    feed(sm, ['unknown'])                 # 끊김 -> 리셋
    assert feed(sm, ['green', 'green'])[-1] == START_WAIT, "리셋 후 2연속으론 부족"
    assert feed(sm, ['green'])[-1] == NORMAL_DRIVE, "다시 3연속 채우면 출발"


def test_confirm_frames_boundary():
    """green_confirm_frames=1 이면 초록 1프레임에 즉시 출발."""
    sm = StateMachine(start_wait_enabled=True, require_red_before_green=False,
                      green_confirm_frames=1)
    assert feed(sm, ['green'])[-1] == NORMAL_DRIVE


def test_latch_stays_after_start():
    """한 번 출발하면(started 래치) 이후 빨강/unknown 이어도 START_WAIT 로 안 돌아감."""
    sm = StateMachine(start_wait_enabled=True, require_red_before_green=True,
                      green_confirm_frames=3)
    feed(sm, ['red', 'green', 'green', 'green'])   # 출발
    assert sm.started is True
    # 출발 후 빨강: START_WAIT 가 아니라 일반 빨강정지여야 함
    assert feed(sm, ['red'])[-1] == TRAFFIC_RED_STOP
    # 출발 후 unknown: 일반 주행 복귀(대기 아님)
    assert feed(sm, ['unknown'])[-1] == NORMAL_DRIVE


def test_obstacle_ignored_until_started():
    """대기 중엔 장애물이 있어도 상태는 START_WAIT(어차피 정지라 무해, 우선순위 확인)."""
    sm = StateMachine(start_wait_enabled=True, require_red_before_green=True,
                      green_confirm_frames=3)
    sm.update_obstacle(True)
    assert sm.decide() == START_WAIT, "출발 전엔 START_WAIT 가 최우선"
    # 출발 후엔 장애물이 정상 반영
    feed(sm, ['red', 'green', 'green', 'green'])
    sm.update_obstacle(True)
    assert sm.decide() == OBSTACLE_STOP


def test_drive_yaml_wiring():
    """drive_node 가 drive.yaml 키를 StateMachine 에 넘기는 배선 검사.

    drive_node.py 와 '똑같은 방식/키'로 StateMachine 을 만들어, 키 오타나 타입 문제로
    조용히 엉뚱한 기본값이 먹지 않는지 확인한다. (drive_node 를 import 하면 rclpy/모터가
    필요하므로, 여기선 yaml 로드 + 동일 생성만 재현한다)
    """
    import yaml
    cfg_path = Path(__file__).resolve().parents[2] / 'config' / 'hackathon2026_drive.yaml'
    assert cfg_path.exists(), f'drive.yaml 을 찾을 수 없음: {cfg_path}'
    p = yaml.safe_load(cfg_path.read_text(encoding='utf-8')) or {}

    # drive_node.py 의 생성 코드와 동일한 키/기본값
    sm = StateMachine(
        detection_timeout_sec=float(p.get('detection_timeout_sec', 1.0)),
        start_wait_enabled=bool(p.get('start_wait_enabled', False)),
        require_red_before_green=bool(p.get('require_red_before_green', True)),
        green_confirm_frames=int(p.get('green_confirm_frames', 3)),
    )
    # yaml 에 세 키가 실제로 존재하는지(오타 방지)
    for k in ('start_wait_enabled', 'require_red_before_green', 'green_confirm_frames'):
        assert k in p, f'drive.yaml 에 {k} 키가 없음(오타/누락?)'
    # 값이 StateMachine 에 반영됐는지
    assert sm.start_wait_enabled == bool(p['start_wait_enabled'])
    assert sm.green_confirm_frames == int(p['green_confirm_frames'])
    return p  # runner 에서 현재 설정 출력용


# ---------------------------------------------------------------------------
# 직접 실행용 러너 (pytest 없이도 PASS/FAIL 요약)
# ---------------------------------------------------------------------------
def _run():
    tests = [
        test_feature_off_launches_immediately,
        test_policy_b_full_sequence,
        test_policy_b_green_without_red_blocks,
        test_policy_a_green_only_launches,
        test_green_streak_resets_on_interrupt,
        test_confirm_frames_boundary,
        test_latch_stays_after_start,
        test_obstacle_ignored_until_started,
        test_drive_yaml_wiring,
    ]
    print('=' * 64)
    print(' 출발 신호등 로직(START_WAIT) 테스트')
    print('=' * 64)
    passed = 0
    for t in tests:
        try:
            t()
            print(f'  PASS  {t.__name__}')
            passed += 1
        except AssertionError as e:
            print(f'  FAIL  {t.__name__}  -> {e}')
        except Exception as e:  # noqa: BLE001
            print(f'  ERROR {t.__name__}  -> {type(e).__name__}: {e}')
    print('-' * 64)
    print(f'  결과: {passed}/{len(tests)} 통과')

    # 현재 drive.yaml 의 실제 설정도 같이 보여줌(대회장에서 뭘 켜야 하는지 확인용)
    try:
        p = test_drive_yaml_wiring()
        print('-' * 64)
        print('  [현재 drive.yaml 설정]')
        print(f'    start_wait_enabled       = {p.get("start_wait_enabled")}   '
              f'(false=신호등 무시 즉시출발 / true=대회장)')
        print(f'    require_red_before_green = {p.get("require_red_before_green")}   (정책 B)')
        print(f'    green_confirm_frames     = {p.get("green_confirm_frames")}')
    except Exception:
        pass
    print('=' * 64)
    return 0 if passed == len(tests) else 1


if __name__ == '__main__':
    sys.exit(_run())
