"""
lane_detection.py  (HACKATHON2026 - MASK BASED, v2)

기존 좌/우 절반 base + sliding window 방식은 커브에서 한쪽 차선이 화면 중앙을
넘어오면 반대쪽 절반에서 못 찾아 실패했다(오른쪽 선을 놓쳐 LEFT_ONLY로 쏠림).

이 버전은 마스크 기반이다:
  - HSV 흰/노랑 마스크 + 사다리꼴 ROI 는 그대로 사용(마스크 품질이 좋음).
  - 근거리 밴드의 "각 행"에서 흰 픽셀의 좌/우 끝(퍼센타일)을 구한다.
  - 좌우 끝의 간격(span)이 충분하면 두 차선으로 보고 중점 = 차로 중심.
  - 간격이 좁으면 한쪽 차선만 보이는 것으로 보고, 폭 기억으로 가상 중심을 만든다.
  - 좌/우 절반 가정이 없으므로 커브에서 훨씬 안정적이다.

drive_node.py 인터페이스(LaneResult: visible, error, center_x, debug_image)는 동일하다.
  from hackathon2026.drive_node.lane_detection import LaneDetector
"""

import time
from dataclasses import dataclass, field

import cv2
import numpy as np


PARAMS = {
    # ---- ROI ----
    # 값↑=가까이(정확도), 값↓=멀리(커브 미리 봄). yaml 에서 조정.
    "roi_top_ratio": 0.50,          # 위에서 자르는 비율

    # 사다리꼴 ROI (배경/장애물 흰색 제거). 가로 끝까지 넓혀 커브 가장자리 차선 확보.
    "use_trapezoid": True,
    "trap_top_left_ratio": 0.00,
    "trap_top_right_ratio": 1.00,
    "trap_bottom_left_ratio": 0.00,
    "trap_bottom_right_ratio": 1.00,

    # ---- 근거리 밴드 ----
    # ROI 하단 이 비율 구간에서 행별로 차선을 본다. 마스크 기반이라 조금 넓게.
    "ref_band_ratio": 0.50,

    # ---- 마스크 방식 ----
    # "tophat": 어두운 도로 위 얇은 밝은 줄만 남김(밝은 바닥/벽 블롭 제거). 기본.
    # "hsv":    옛 절대 밝기 임계(밝은 바닥까지 잡혀 이 트랙에선 실패). A/B 비교용.
    "mask_mode": "tophat",
    # top-hat 커널 크기(width 대비). 차선 폭보다 크고 바닥 블롭보다 작아야 함.
    "tophat_kernel_ratio": 0.09,
    # top-hat 응답을 선으로 인정할 임계(0~255). 낮으면 노이즈↑, 높으면 흐린 선 놓침.
    "tophat_thresh": 22,

    # ---- 흰색 차선 HSV (mask_mode=="hsv" 일 때만 사용) ----
    "white_h_min": 0,   "white_h_max": 180,
    "white_s_min": 0,   "white_s_max": 90,
    "white_v_min": 150, "white_v_max": 255,

    # ---- 노란색 차선 HSV ----
    "yellow_h_min": 15, "yellow_h_max": 40,
    "yellow_s_min": 80, "yellow_s_max": 255,
    "yellow_v_min": 80, "yellow_v_max": 255,

    # ---- 마스크 기반 행 분석 ----
    "row_step": 3,            # 몇 행마다 볼지(작을수록 촘촘/느림)
    "min_row_white": 4,       # 한 행에서 차선으로 인정할 최소 흰 픽셀
    "min_valid_rows": 4,      # 중심을 확정하려면 유효 행이 최소 몇 개
    # 한 행에서 흰 픽셀을 덩어리로 나눌 때, 이 간격(px) 이상 떨어지면 다른 차선으로 본다.
    # 한 줄 안 픽셀은 붙어있고(gap 작음) 좌/우 두 줄 사이는 크게 벌어짐.
    # 이걸로 "가로로 누운 한 줄"을 두 줄로 오인하는 걸 막는다.
    "row_gap_ratio": 0.05,
    "min_cluster_px": 3,      # 한 덩어리로 차선 인정할 최소 픽셀(노이즈 배제)

    # ---- 도로 폭 / 가상 차선 ----
    "default_lane_width_ratio": 0.55,  # 폭 기억 없을 때 추정(px = width * 값)
    "min_lane_width_ratio": 0.30,      # span 이 이 이상이면 "두 차선"으로 판단
    "max_lane_width_ratio": 0.95,      # 유효 도로폭 최대(이상치 무시)
    "lane_width_alpha": 0.15,          # 도로폭 EMA(작을수록 안정)
    "width_reject_ratio": 0.45,        # 기억 폭 대비 이 비율 넘게 벗어난 폭은 메모리에 반영 안 함

    # ---- 좌/우 판정 기준 (★런아웃 방지 핵심) ----
    # 한쪽 선만 보일 때 그 선이 '왼쪽 경계'인지 '오른쪽 경계'인지를 무엇을 기준으로
    #   판정하느냐. 예전엔 last_center(제어 출력의 결과)를 기준으로 써서, 한 번 틀면
    #   기준이 그쪽으로 따라가 '같은 쪽'으로만 계속 해석되는 양성 피드백 래치가 생겼다
    #   -> 부호가 안 뒤집혀 와리가리(재보정) 없이 그 방향으로 이탈.
    # True: 기준을 '차량(화면 중앙)' 으로 고정 -> 래치 제거, 항상 중앙으로 되돌리는 힘.
    "ref_from_car": True,
    # 한쪽선 좌/우 경계 판정 히스테리시스(width 대비). 선이 중앙을 살짝 넘나들 때
    #   중심이 lane_width 만큼 튀는(부호 급반전) 걸 막는다. 너무 크면 반전이 굼떠짐.
    "single_hysteresis_ratio": 0.10,

    # ---- 시간/스무딩 ----
    "hold_time_sec": 0.5,      # 둘 다 사라졌을 때 직전 중심 유지 시간
    # HOLD 중 유지 중심을 화면 중앙 쪽으로 당기는 비율(0=완전 직진 복귀, 1=옛 방식 그대로 유지).
    #   틀다가 잠깐 놓쳤을 때 '틀던 조향'을 계속 물지 않고 서서히 펴서 이탈을 막는다.
    "hold_decay": 0.5,
    "error_alpha": 0.35,       # error EMA
    "center_alpha": 0.4,       # center_x EMA
    "max_error_step": 0.15,    # 프레임당 error 최대 변화량(튐 방지)
    # [주의] 중심 이동 rate-limit. 반사 튐은 줄지만 피드백 루프에 '지연'을 넣어
    #   보정(와리가리) 응답을 늦춘다 -> 한쪽으로 틀면 못 돌아오고 이탈. 기본 비활성(0).
    #   바깥선/반사는 _pick_lane_pair 의 '차량 사이 가장 가까운 쌍' 선택으로 걸러낸다.
    "max_center_step_ratio": 0.0,

    # ---- 분기(포크)/숏컷 색-사이드 '순간' 집중 주행 ----
    # [원리] 평소엔 그냥 라인디텍션(both-lane)으로 주행한다. 갈림 신호가 뜨는 동안만 색 기반으로
    #   '어느 차선으로 갈지'를 잡아주고, 갈림 벗어나 '정상 2선'이 다시 보이면 NORMAL 로 복귀한다.
    #   (시간 타이머 없음 -> 정상 2선 복귀가 해제 신호. 한 번 그 차선에 붙으면 평소 로직이 알아서 감)
    #   좌/우 판정을 '화면 위치'가 아니라 '색-사이드'로 하므로, 숏컷 선이 화면 오른쪽으로
    #   넘어가도 '오른쪽 벽'으로 오해해 반대로 꺾던 이탈 버그가 없다.
    "fork_focus_enable": True,
    # [숏컷 트리거] ROI 노랑 총 픽셀이 이 값 이상이면 '노란선 있음'=숏컷 -> FOCUS 진입.
    #   평소 트랙엔 노랑 거의 없음(배경 박스는 샌노랑 임계로 제거) -> 낮아도 안전.
    #   너무 낮으면 반짝 노랑 오탐, 높으면 늦게 진입. yaml 로 조정.
    "fork_trigger_yellow_px": 200,
    # [FOCUS_LEFT 전용] 노랑왼/흰오 '이면서' 밴드 라인 클러스터가 이 개수 이상일 때 갈림으로 본다.
    #   이 트랙은 평소 노란선이 거의 없음 -> 노랑이 뜨는 것 자체가 갈림 신호라, 노랑+흰 2줄이면 충분(=2).
    #   (평소에도 노랑왼/흰오가 흔한 트랙이면 3 으로 올려 직진 오탐 방지. 노랑 2개=FOCUS_RIGHT 는 무관)
    "fork_min_lines": 2,
    # 색 라인(노랑/흰색)으로 인정할 밴드 내 최소 픽셀(노이즈 배제).
    "fork_color_min_px": 45,
    # 색 클러스터를 좌우로 나눌 때의 간격(width 대비). 행 gap 과 별개(색 밴드 투영용).
    "fork_color_gap_ratio": 0.06,
    # '노랑은 왼쪽, 흰색은 오른쪽' 으로 갈렸다고 볼 최소 중심 간격(width 대비).
    "fork_side_sep_ratio": 0.10,
    # 상태 전환 전 이 프레임 수만큼 후보가 연속 유지돼야 함(반사·사람 오탐 방지).
    "fork_enter_frames": 3,
    # 갈림 신호가 사라진(=정상 2선 복귀) 뒤 이 프레임 수 지나면 NORMAL 로 복귀(채터링 방지).
    "fork_exit_frames": 4,
    # 집중 시 '기준 노란선'에서 차선 안쪽(오른쪽)으로 얼마나 떨어져 주행할지(폭 대비).
    #   0.5 => 그 차선 정중앙. 작을수록 노란선에 딱 붙음(집중↑), 0 이면 선 위.
    #   이게 핵심: 중점이 아니라 '노란선 기준 offset' 이라서 평소 both-lane 주행과 달라진다.
    "fork_focus_offset_ratio": 0.5,
    # [핵심] offset 커밋(가장왼쪽노랑 붙기)을 'FOCUS 진입 초반 이 프레임 수' 동안만 쓴다.
    #   그 뒤엔 노랑을 흰선처럼 both-lane/단선-가상중심 라인디텍션으로 자율주행.
    #   숏컷에 들어가는 순간만 왼쪽으로 커밋하고, 들어간 뒤엔 노란 차로를 중앙주행.
    #   0 = 커밋 없이 처음부터 순수 노랑 라인디텍션. 크게↑ = 예전처럼 내내 왼쪽 붙기.
    "fork_commit_frames": 5,

    # ---- 정지선(노란 굵은 가로선) 카운트 -> offset 좌/우 -> 숏컷 탈출 ----
    # [핵심] 정지선은 '노란색 굵은 가로선'. FOCUS(노랑 전용) 주행 중에만 본다.
    #   노란 점선/세로 숏컷선과 구분: 한 행의 '가로 연속 노랑 run 폭'이 넓고(width_ratio),
    #   그런 두꺼운 행이 세로로 여러 줄 연속(min_rows)이며 run 이 꽉 찼을(fill) 때만 정지선.
    #   세로 숏컷선/점선은 행당 run 폭이 좁고 gap 이 커서 자연히 걸러진다.
    #   count1 -> 왼쪽으로 잠깐 붙기(계속 노랑주행), count2 -> 오른쪽 붙기 + 흰+노랑 both-lane 복귀(탈출).
    "stopline_enable": True,
    # 한 행에서 '정지선 행'으로 인정할 최소 가로 run 폭(화면폭 대비). 숏컷 세로선은 좁아 안 걸림.
    "stopline_width_ratio": 0.35,
    # 넓은 run 안에서 이 (화면폭 대비) 간격까지는 한 덩어리로 이어붙임(살짝 끊긴 굵은선 허용,
    #   점선은 gap 이 커서 안 이어짐).
    "stopline_gap_ratio": 0.03,
    # run 이 자기 폭(끝-끝) 대비 이 비율 이상 실제로 채워져 있어야 함(점선 배제, 꽉 찬 굵은선만).
    "stopline_fill_ratio": 0.6,
    # 굵기: '정지선 행'이 세로로 (밴드 높이 대비) 이만큼 이상 연속돼야 정지선(굵은 가로선).
    "stopline_min_rows_ratio": 0.08,
    # [대각선 정지선 강건화] 차가 기울어진 채 지나면 굵은 가로선이 화면에서 대각선이 되어
    #   한 행의 가로 run 이 짧아져 width_ratio 문턱을 못 넘고 놓친다(count 들쭉날쭉의 근본원인).
    #   검출 전 노랑 마스크를 세로로만 이 비율(밴드높이 대비)만큼 dilation 해서 인접 행의
    #   노랑 x 를 합쳐 대각선을 흡수한다. 세로(가로=1) 팽창이라 x 폭은 안 늘어 세로 숏컷선은
    #   그대로 걸러진다. 0=비활성(기존 동작). 값↑ = 더 큰 기울기 허용(단, 위/아래 노랑 뭉침
    #   과다병합 주의). 합성 스윕 커버 각도: 0.12=~10°, 0.18=~15°, 0.22=~20°(세로선 오탐은
    #   어느 값에서도 0). 25°+ 는 이 방식 한계. 기본 0.18(=15°까지)로 둠.
    "stopline_tilt_tol_ratio": 0.18,
    # 오탐 방지: 이만큼 연속 프레임 '정지선 있음'이어야 1개로 확정(rising-edge 카운트).
    "stopline_confirm_frames": 2,
    # 진입 직후(fork_commit_frames) 동안은 정지선 카운트 안 함(숏컷 진입부 노랑 뭉침 오탐 방지).
    "stopline_arm_after_commit": True,
    # count1=왼쪽(안으로 한 바퀴 더), count2=오른쪽(밖으로 탈출)으로 붙는 양(도로폭 대비).
    #   center_x 를 이만큼 밀어 hug. [주의] 0.25 는 kp=1.5 와 겹쳐 exit 에서 조향이 포화(0.8)되고
    #   차선을 놓쳐 그 값이 얼어붙어 좌측 이탈했다(run_24). 0.12 로 낮춰 hug 는 살리되 포화 방지.
    #   count1/count2 를 따로 주고 싶으면 아래 _count1/_count2 를 쓴다(없으면 이 값으로 폴백).
    "stopline_offset_ratio": 0.12,
    # count1(왼쪽, 한 바퀴 더)은 살짝만 붙어 주행 방해 최소화, count2(오른쪽, 탈출)는 지금대로.
    "stopline_offset_ratio_count1": 0.08,
    "stopline_offset_ratio_count2": 0.12,
    # offset 을 유지하는 시간(초). 이 시간 지나면 자동 해제 -> 다시 순수 라인주행.
    "stopline_hold_sec": 1.2,
    # [더블카운트 방지] 한 번 카운트하면 이 시간(초) 동안은 다음 카운트 금지(불응기).
    #   굵은 정지선 하나를 지나며 감지가 깜빡여 count1->count2 가 즉시 터지던 것을 막는다.
    #   숏컷 한 바퀴 도는 시간보다 짧게, 정지선 통과 순간보다 길게 잡는다(기본 3초).
    "stopline_refractory_sec": 3.0,
    # [더블카운트 방지] 카운트 후 정지선이 이만큼 연속 프레임 '없음'이어야 다음 카운트 재무장.
    "stopline_clear_frames": 5,
}


@dataclass
class LaneResult:
    # drive_node.py 가 쓰는 필수 4개
    visible: bool
    error: float
    center_x: int
    debug_image: np.ndarray
    # 디버그/대시보드용
    mode: str = "LOST"
    mask: np.ndarray = None
    lane_width: float = 0.0
    left_found: bool = False
    right_found: bool = False
    left_virtual: bool = False
    right_virtual: bool = False
    focus_state: str = "NORMAL"
    stopline: bool = False          # 이번 프레임 정지선(노란 굵은 가로선) 감지 여부
    stopline_count: int = 0         # 지금까지 센 정지선 개수


class LaneDetector:
    def __init__(self, params=None):
        p = dict(PARAMS)
        if params:
            p.update(params)
        self.p = p
        self._rebuild_color_ranges()

        # 시간적 상태
        self.lane_width_px = None
        self.last_center_x = None
        self.last_seen_time = 0.0
        self.smoothed_error = 0.0
        self.smoothed_center = None
        # 한쪽선 좌/우 판정 히스테리시스 상태(0=미정, -1=왼쪽경계, +1=오른쪽경계)
        self._single_side = 0

        # 분기(포크)/숏컷 집중 주행 상태머신.
        #   NORMAL: 평소(기존 로직 그대로) / FOCUS_LEFT: 왼선 집중 / FOCUS_RIGHT: 오른선 집중
        self._focus_state = "NORMAL"
        self._focus_cand = "NORMAL"    # 이번 프레임 후보(연속 카운트용)
        self._focus_enter_cnt = 0      # 후보 연속 프레임 수
        self._focus_exit_cnt = 0       # 갈림 신호 사라진(=정상 2선 복귀) 뒤 경과 프레임 수
        # FOCUS 중 마지막으로 성립한 '왼쪽 갈래 목표'. 갈림에서 왼쪽 가지가 한두 프레임
        #   깜빡여 사라져도 이 값을 홀드해 BOTH_LANES(메인선)로 재탈취되지 않게 한다.
        self._last_focus_center = None
        # FOCUS 가 연속으로 활성인 프레임 수. offset 커밋(왼쪽 노랑 붙기)을 '진입 초반'
        #   fork_commit_frames 동안만 쓰고, 그 뒤엔 노랑을 흰선처럼 라인디텍션 주행시키기 위함.
        self._focus_commit_cnt = 0
        # [1회성 진입 커밋] 숏컷에 '왼쪽으로 붙어 들어가는' 좌커밋은 주행 중 딱 한 번만.
        #   FOCUS 가 깜빡이며 재진입할 때마다 _focus_commit_cnt 가 0 으로 리셋돼 좌커밋이
        #   반복되던 것을 막는다. 첫 진입 커밋창을 다 쓰면 True 로 래치되어 이후엔 재커밋 안 함.
        self._fork_commit_done = False
        # 색 마스크 캐시(_make_mask 가 채움; 색-사이드 분석용)
        self._last_white = None
        self._last_yellow = None

        # ---- 정지선(노란 굵은 가로선) 카운트/offset 상태 ----
        self._stopline_prev = False        # 직전 프레임 '정지선 확정' 상태(rising-edge 카운트용)
        self._stopline_confirm = 0         # 연속 '정지선 있음' 프레임 수
        self._stopline_count = 0           # 지금까지 센 정지선 개수
        self._offset_dir = 0.0             # 현재 offset 방향(-1 왼쪽 / +1 오른쪽 / 0 없음)
        self._offset_mag = 0.0             # 현재 offset 세기(count1/count2 별로 다르게 세팅)
        self._offset_until = 0.0           # 이 시각(monotonic)까지 offset 유지
        # count2(두 번째 정지선) 뒤 숏컷 탈출: FOCUS 끄고 흰+노랑 both-lane 라인디텍션으로 복귀 래치.
        self._exit_shortcut = False
        # [더블카운트 방지] 한 번 세면 이 시각(monotonic)까지 새 카운트를 막는다(불응기).
        #   하나의 굵은 정지선이 밴드를 지나며 감지가 깜빡(있음→없음→있음)여도 rising-edge 가
        #   두 번 잡혀 count1→count2 가 0.2초만에 연달아 터지던 문제를 막는다.
        self._stopline_lockout_until = -1e9
        # [더블카운트 방지] 다음 카운트를 세려면 정지선이 '확실히 사라진'(연속 absent) 걸 먼저 봐야 함.
        self._stopline_absent = 0
        self._stopline_rearmed = True      # 라인이 충분히 사라져 다음 카운트 준비됨

        # ---- [both-lane 래치] 의도 설계: 양옆(both) 한 번 잡으면 '정지선 전까지 어떤 일이
        #   있어도 both_lane' 로 간다. 한 줄이 깜빡 사라져도 화면중앙 기준으로 좌/우를 뒤집는
        #   가상차로(=whipsaw 원인)로 떨어지지 않고, '직전 좌/우 경계 위치(연속성)'로 그 선이
        #   어느 경계인지 정해 both-lane 중심을 재구성한다. 정지선 카운트가 나면 래치를 푼다.
        self._both_latched = False
        self._last_left_x = None           # 마지막 both 프레임의 왼쪽 경계 x(연속성 기준)
        self._last_right_x = None          # 마지막 both 프레임의 오른쪽 경계 x

    def _rebuild_color_ranges(self):
        p = self.p
        self.white_lower = np.array(
            [p["white_h_min"], p["white_s_min"], p["white_v_min"]], np.uint8)
        self.white_upper = np.array(
            [p["white_h_max"], p["white_s_max"], p["white_v_max"]], np.uint8)
        self.yellow_lower = np.array(
            [p["yellow_h_min"], p["yellow_s_min"], p["yellow_v_min"]], np.uint8)
        self.yellow_upper = np.array(
            [p["yellow_h_max"], p["yellow_s_max"], p["yellow_v_max"]], np.uint8)

    # -----------------------------------------------------------------
    def detect(self, frame):
        h, w = frame.shape[:2]
        frame_cx = w / 2.0
        roi_top = int(h * self.p["roi_top_ratio"])
        roi = frame[roi_top:h, :]
        rh = roi.shape[0]

        mask = self._make_mask(roi)
        white_m = self._last_white
        yellow_m = self._last_yellow
        trap = self._trapezoid_polygon(w, rh)
        if trap is not None:
            trap_mask = np.zeros((rh, w), np.uint8)
            cv2.fillPoly(trap_mask, [trap], 255)
            mask = cv2.bitwise_and(mask, trap_mask)
            if white_m is not None:
                white_m = cv2.bitwise_and(white_m, trap_mask)
            if yellow_m is not None:
                yellow_m = cv2.bitwise_and(yellow_m, trap_mask)

        # ---- 근거리 밴드에서 행별 좌/우 끝 수집 ----
        band_top = int(rh * (1.0 - self.p["ref_band_ratio"]))
        band_top = max(0, min(band_top, rh - 1))
        step = max(1, int(self.p["row_step"]))
        min_white = int(self.p["min_row_white"])
        gap_px = max(2, int(w * self.p["row_gap_ratio"]))
        min_cluster = int(self.p["min_cluster_px"])
        min_lane_w = w * self.p["min_lane_width_ratio"]
        max_lane_w = w * self.p["max_lane_width_ratio"]

        # ---- 숏컷(노란선) 집중 주행 상태 갱신 (행분석 '전'에 결정) ----
        #   트리거를 '노랑선 존재'로 완화한다: 이 트랙은 평소 노랑이 거의 없고
        #   (배경 박스는 '샌 노랑' 임계로 걸러짐) 노란선 = 숏컷 신호이기 때문.
        #   Y자 기하 판정은 실제 트랙 숏컷(왼솔리드+흰점선+오른점선)에서 한 번도 성립
        #   안 해 FOCUS 가 아예 안 켜졌다(run_094357 geo 0회) -> '노랑 있으면 진입'.
        color_gap = max(2, int(w * self.p["fork_color_gap_ratio"]))
        color_min = int(self.p["fork_color_min_px"])
        yellow_cl_full = self._band_clusters(yellow_m, color_gap, color_min)
        if self._exit_shortcut:
            # [탈출 래치] 두 번째 정지선 이후: FOCUS 재진입을 막고 흰+노랑 both-lane 으로 복귀.
            #   노랑이 아직 보여도 FOCUS 로 되돌아가지 않는다(숏컷을 완전히 빠져나감).
            self._focus_state = "NORMAL"
        else:
            self._update_focus_state(yellow_cl_full, w)

        # [숏컷 = 노랑만 보고 주행] FOCUS(노란선) 중엔 흰선을 빼고 '노랑만' 행분석에 쓴다.
        #   -> 갈림에서 직진 흰 메인선을 물지 않고 노란 숏컷으로 커밋. 조향(중심)은 아래
        #   both-lane/offset 로직이 정한다. NORMAL 이면 예전처럼 흰+노랑 합친 mask 사용.
        focus_active = (self.p.get("fork_focus_enable", True)
                        and not self._exit_shortcut
                        and self._focus_state in ("FOCUS_LEFT", "FOCUS_RIGHT"))
        analysis_mask = yellow_m if (focus_active and yellow_m is not None) else mask
        # FOCUS 연속 활성 프레임 카운트(진입 초반 offset 커밋 창 판정용).
        if focus_active:
            self._focus_commit_cnt += 1
        else:
            self._focus_commit_cnt = 0

        # ---- 정지선(노란 굵은 가로선) 감지 + 카운트 ----
        #   FOCUS(노랑 전용) 주행 중, 진입 커밋창을 지난 뒤부터만 센다.
        #   count1 -> 왼쪽 offset, count2 -> 오른쪽 offset + 숏컷 탈출(흰+노랑 both-lane 복귀).
        stopline_now = False
        if (self.p.get("stopline_enable", True) and focus_active
                and yellow_m is not None):
            commit_win = int(self.p.get("fork_commit_frames", 5))
            armed = ((not self.p.get("stopline_arm_after_commit", True))
                     or self._focus_commit_cnt > commit_win)
            if armed:
                stopline_now = self._detect_yellow_stopline(
                    yellow_m, band_top, rh, w)
        self._update_stopline_count(stopline_now)

        both_centers = []      # (center_x, width)
        both_left = []         # (x, y) for debug
        both_right = []
        single_x = []          # x values of one-line rows
        single_pts = []        # (x, y) for debug

        # [가까운 두 선] 기준점. ref_from_car=True 면 '차량(화면 중앙)' 고정 ->
        #   제어 출력(last_center)을 기준으로 쓰지 않아 양성 피드백 래치가 없다.
        #   이 기준을 사이에 둔 좌/우 '가장 가까운' 클러스터만 골라 3선/바깥선 무시.
        if self.p.get("ref_from_car", True):
            ref_x = frame_cx
        else:
            ref_x = self.last_center_x if self.last_center_x is not None else frame_cx

        for y in range(rh - 1, band_top - 1, -step):
            xs = np.where(analysis_mask[y] > 0)[0]
            if xs.size < min_white:
                continue
            # 흰 픽셀을 gap 기준으로 덩어리(run)로 분할
            splits = np.where(np.diff(xs) > gap_px)[0]
            runs = np.split(xs, splits + 1)
            runs = [r for r in runs if r.size >= min_cluster]
            if not runs:
                continue
            centers = [float(np.mean(r)) for r in runs]

            if len(centers) >= 2:
                left, right, span = self._pick_lane_pair(
                    centers, ref_x, min_lane_w, max_lane_w)
                if left is not None:
                    both_centers.append(((left + right) / 2.0, span))
                    both_left.append((int(left), y))
                    both_right.append((int(right), y))
                    continue
            # 좌/우로 감싸는 쌍이 없음 -> 한쪽 선 취급.
            # 가장 큰 덩어리가 아니라 '기준에 가장 가까운' 클러스터를 대표로.
            sx = min(centers, key=lambda c: abs(c - ref_x))
            single_x.append(sx)
            single_pts.append((int(sx), y))

        now = time.monotonic()
        min_rows = int(self.p["min_valid_rows"])
        center_roi_x = None
        visible = False
        mode = "LOST"
        lane_w_now = 0.0
        left_found = right_found = False
        left_virtual = right_virtual = False

        # ---- FOCUS(숏컷) 조향: 양옆 잡히면 '일반주행', 아직 한쪽뿐이면 'offset 커밋' ----
        #   [핵심 수정] 예전엔 FOCUS 내내 '가장 왼쪽 노랑 + offset' 을 강제해, 노란선 양옆이
        #   멀쩡히 잡히는 커브에서도 목표가 계속 우측으로 밀려 '내내 좌조향' 이탈이 났다.
        #   이제 offset 은 '갈림 진입 순간(노랑 한쪽만 보일 때)' 왼쪽으로 커밋하는 용도로만
        #   쓰고, 노랑 '양옆(both-lane)' 이 잡히면 offset 을 떼고 아래 both-lane 중점 주행
        #   (흰선 주행과 동일)으로 넘어간다. -> 커브에서 양쪽 노랑을 보며 중앙을 물고 감.
        #   [붙기 창 제한] offset 커밋은 'FOCUS 진입 초반 fork_commit_frames' 동안만 쓴다.
        #   그 창을 지나면 focus_center=None 으로 두어 아래 both/단선-가상중심(흰선과 동일한
        #   라인디텍션)이 노랑을 그대로 주행하게 한다 -> 숏컷 진입만 좌커밋, 이후는 노랑 자율주행.
        commit_window = int(self.p.get("fork_commit_frames", 5))
        focus_center = None
        if (focus_active and len(both_centers) < min_rows
                and self._focus_commit_cnt <= commit_window
                and not self._fork_commit_done):
            focus_center = self._focus_center(
                self._focus_state, yellow_cl_full, None, w)
            # [라인 재탈취 방지] 왼쪽 노랑이 한두 프레임 사라져(1개로 합쳐져) None 이 되면
            #   커밋이 풀린다. 직전 왼쪽 목표를 홀드.
            if focus_center is None:
                focus_center = self._last_focus_center
            if focus_center is not None:
                self._last_focus_center = focus_center
        else:
            self._last_focus_center = None

        # [1회성 래치] 첫 FOCUS 진입에서 좌커밋 창(commit_window)을 다 쓰면 진입 완료로 보고
        #   이후엔 FOCUS 가 다시 켜져도 좌커밋을 하지 않는다(진입은 딱 한 번).
        if focus_active and self._focus_commit_cnt > commit_window:
            self._fork_commit_done = True

        # 우선순위: 노랑 양옆(both) > offset 커밋 > 한쪽선 가상중심 > 홀드
        if len(both_centers) >= min_rows:
            cs = np.array([c for c, _ in both_centers])
            ws = np.array([wd for _, wd in both_centers])
            center_roi_x = float(np.median(cs))
            lane_w_now = float(np.median(ws))
            # 도로폭 EMA (기억 폭과 크게 다른 이상치는 반영 안 해서 메모리 보호)
            if self.lane_width_px is None:
                self.lane_width_px = lane_w_now
            else:
                rej = self.p["width_reject_ratio"]
                if abs(lane_w_now - self.lane_width_px) <= rej * self.lane_width_px:
                    a = self.p["lane_width_alpha"]
                    self.lane_width_px = a * lane_w_now + (1 - a) * self.lane_width_px
            visible = True
            mode = "BOTH_LANES"
            left_found = right_found = True
            self.last_seen_time = now
            # [래치 ON + 경계 기억] 이후 한 줄만 보여도 이 좌/우 경계 위치를 기준으로
            #   연속성 판정해 both-lane 중심을 재구성한다(화면중앙 뒤집기 금지).
            self._both_latched = True
            if both_left:
                self._last_left_x = float(np.median([x for x, _ in both_left]))
            if both_right:
                self._last_right_x = float(np.median([x for x, _ in both_right]))

        elif focus_center is not None:
            # 노랑 양옆이 아직 안 잡힘(갈림 진입) -> 왼쪽 노랑 + offset 으로 좌커밋.
            center_roi_x = float(np.clip(focus_center, 0, w - 1))
            lane_w_now = self._lane_width_guess(w)
            visible = True
            mode = self._focus_state
            left_found = right_found = True
            self.last_seen_time = now

        elif len(single_x) >= min_rows:
            sx = float(np.median(single_x))
            lw = self._lane_width_guess(w)
            # [의도 설계 반영] 한 줄만 보일 때의 좌/우 판정을 '화면중앙 기준 뒤집기'에서
            #   두 가지 결정론적 규칙으로 바꾼다(whipsaw 근본 제거).
            if self._both_latched and self._last_left_x is not None \
                    and self._last_right_x is not None:
                # (A) 래치 중: 이 선이 직전 좌/우 경계 중 '더 가까운' 쪽이라고 본다(연속성).
                #   화면중앙을 넘나들어도 뒤집히지 않고, 커브에서 경계가 이동해도 따라간다.
                if abs(sx - self._last_left_x) <= abs(sx - self._last_right_x):
                    center_roi_x = sx + lw / 2.0      # 이 선=왼쪽경계 -> 중심은 오른쪽
                    right_virtual = True
                    left_found = True
                    mode = "LEFT_ONLY_VIRTUAL_RIGHT"
                    self._last_left_x = sx
                else:
                    center_roi_x = sx - lw / 2.0      # 이 선=오른쪽경계 -> 중심은 왼쪽
                    left_virtual = True
                    right_found = True
                    mode = "RIGHT_ONLY_VIRTUAL_LEFT"
                    self._last_right_x = sx
            else:
                # (B) 비래치(양옆 잡기 전): '항상 왼쪽 hug' 고정. 이 선을 왼쪽 경계로 보고
                #   그 오른쪽에 붙어 달린다(single_hug_side=right 로 두면 반대). 뒤집힘 없음.
                if self.p.get("single_hug_side", "left") == "left":
                    center_roi_x = sx + lw / 2.0
                    right_virtual = True
                    left_found = True
                    mode = "LEFT_ONLY_VIRTUAL_RIGHT"
                else:
                    center_roi_x = sx - lw / 2.0
                    left_virtual = True
                    right_found = True
                    mode = "RIGHT_ONLY_VIRTUAL_LEFT"
            lane_w_now = lw
            visible = True
            self.last_seen_time = now

        else:
            # 둘 다 없음 -> 잠깐 직전 중심 유지하되, 화면 중앙 쪽으로 서서히 당겨(hold_decay)
            #   '틀던 조향'을 계속 물고 이탈하지 않게 한다.
            if self.last_center_x is not None and \
               (now - self.last_seen_time) <= self.p["hold_time_sec"]:
                decay = float(self.p.get("hold_decay", 0.5))
                center_roi_x = frame_cx + (self.last_center_x - frame_cx) * decay
                visible = True
                mode = "HOLD_LAST_CENTER"
            else:
                center_roi_x = None
                visible = False
                mode = "LOST"
                # [안전밸브] 진짜로 다 놓쳤으면 래치를 풀어 새로 both 를 잡을 수 있게 한다
                #   (그래야 실제 이탈 후 엉뚱한 both 재구성에 묶이지 않는다).
                self._both_latched = False
                self._last_left_x = self._last_right_x = None

        # ---- 정지선 offset: count1=왼쪽 / count2=오른쪽으로 잠깐 hug ----
        #   center 계산(both/FOCUS/단선)이 끝난 뒤, 유지시간 안에서만 목표 중심을 좌/우로 민다.
        #   기존 라인 로직은 그대로 두고 '결과 목표'만 오프셋 -> 정상주행에는 영향 없음.
        if (center_roi_x is not None and self._offset_dir != 0.0
                and now < self._offset_until):
            off = (self._offset_dir
                   * self._offset_mag
                   * self._lane_width_guess(w))
            center_roi_x = float(np.clip(center_roi_x + off, 0, w - 1))

        # ---- error 계산 + 스무딩 ----
        if center_roi_x is not None:
            raw_center = float(np.clip(center_roi_x, 0, w - 1))
            if self.smoothed_center is None:
                self.smoothed_center = raw_center
            # [반사 튐 방지] 프레임당 중심 이동을 폭 대비로 제한한 뒤 EMA.
            #   반사로 한 프레임에 중심이 확 튀어도 여기서 잘려서 조향이 급변하지 않는다.
            step_ratio = self.p.get("max_center_step_ratio", 0.0)
            if step_ratio > 0:
                w_ref = self.lane_width_px if self.lane_width_px \
                    else w * self.p["default_lane_width_ratio"]
                max_step = step_ratio * w_ref
                target = self.smoothed_center + np.clip(
                    raw_center - self.smoothed_center, -max_step, max_step)
            else:
                target = raw_center
            self.smoothed_center = (
                self.p["center_alpha"] * target
                + (1 - self.p["center_alpha"]) * self.smoothed_center
            )
            center_full_x = int(self.smoothed_center)

            raw_error = (center_full_x - frame_cx) / frame_cx
            raw_error = float(np.clip(raw_error, -1.0, 1.0))
            target = (self.p["error_alpha"] * raw_error
                      + (1 - self.p["error_alpha"]) * self.smoothed_error)
            stepv = np.clip(target - self.smoothed_error,
                            -self.p["max_error_step"], self.p["max_error_step"])
            self.smoothed_error += stepv
            self.last_center_x = center_full_x
        else:
            center_full_x = self.last_center_x

        error = float(np.clip(self.smoothed_error, -1.0, 1.0))

        debug = self._draw_debug(
            frame, mask, roi_top, band_top,
            both_left, both_right, single_pts,
            center_full_x, visible, error, mode,
            left_virtual, right_virtual,
        )

        return LaneResult(
            visible=visible,
            error=error,
            center_x=center_full_x if center_full_x is not None else w // 2,
            debug_image=debug,
            mode=mode,
            mask=mask,
            lane_width=lane_w_now,
            left_found=left_found,
            right_found=right_found,
            left_virtual=left_virtual,
            right_virtual=right_virtual,
            focus_state=self._focus_state,
            stopline=stopline_now,
            stopline_count=self._stopline_count,
        )

    # -----------------------------------------------------------------
    def _pick_lane_pair(self, centers, ref, min_w, max_w):
        """한 행의 덩어리 중심들에서 '내 차로를 감싸는 가장 가까운' 좌/우 쌍.

        [핵심] 기준점 ref(직전 차로 중심)를 사이에 두고,
          - 왼쪽에서 ref 에 가장 가까운 클러스터 = 왼쪽 차선,
          - 오른쪽에서 ref 에 가장 가까운 클러스터 = 오른쪽 차선.
        3선 이상이면 바깥 선은 자연히 무시되고, 도로가 2차선일 때
        불필요한 선을 물지 않는다. '가장 바깥' 을 잡던 옛 방식과 반대.

        span 이 도로폭 상/하한을 벗어나면(반대편 벽 경계 등) 쌍으로 안 봄.

        return: (left_x, right_x, span) 또는 없으면 (None, None, 0.0)
        """
        left = None   # ref 왼쪽에서 가장 가까운(=최댓값)
        right = None  # ref 오른쪽에서 가장 가까운(=최솟값)
        for c in centers:
            if c <= ref:
                if left is None or c > left:
                    left = c
            else:
                if right is None or c < right:
                    right = c
        if left is None or right is None:
            return None, None, 0.0
        span = right - left
        if span < min_w or span > max_w:
            return None, None, 0.0
        return left, right, span

    # -----------------------------------------------------------------
    def _band_clusters(self, band, gap_px, min_px):
        """밴드 마스크를 열 투영해 서로 떨어진 라인 덩어리 목록 [(cx, size), ...] 반환.

        행별 분석과 별개로, '이 색 라인이 밴드에 몇 개 있고 어디에 있는지'를
        안정적으로 세기 위한 용도(포크 판정 + 색-사이드).
        """
        if band is None or band.size == 0:
            return []
        col = (band > 0).sum(0)              # 열별 픽셀 수
        xs = np.where(col > 0)[0]
        if xs.size == 0:
            return []
        splits = np.where(np.diff(xs) > gap_px)[0]
        runs = np.split(xs, splits + 1)
        out = []
        for r in runs:
            w = col[r]
            sz = int(w.sum())
            if sz >= min_px:
                cx = float((r * w).sum() / max(1, sz))   # 픽셀 가중 중심
                out.append((cx, sz))
        return out

    # -----------------------------------------------------------------
    def _update_focus_state(self, yellow_cl_full, w):
        """숏컷(노란선) 집중 주행 상태머신 — 노란선이 보이면 FOCUS_LEFT.

        [트리거 = 노란선 존재] 이 트랙은 평소 노랑이 거의 없고(배경 박스는 '샌 노랑'
          임계로 제거됨), 노란선 = 숏컷 신호다. 그래서 '충분한 노랑 픽셀이 잡히면'
          바로 FOCUS 로 진입해, 행분석을 노랑 전용으로 돌려 흰 점선(메인 중앙선)을
          무시하고 노란선(좌/우)만으로 숏컷을 따라간다.

        [왜 Y자 기하 판정을 버렸나] 실제 트랙 숏컷은 '밑동+2갈래 Y자'가 아니라
          '왼쪽 솔리드 노랑 + (가운데 흰 점선) + 오른쪽 노랑 점선'이라, Y자 straddle
          조건이 한 번도 성립 안 해(run_094357 geo 0회) FOCUS 가 아예 안 켜졌다.
          반면 '노랑 전용 행분석'은 이 구간에서 -0.35~-0.66 로 정확히 좌조향(검증).
          그래서 판정을 '노랑 존재'로 단순화하고, 방향/조향은 노랑 전용 차선 로직에 맡긴다.

        연속 fork_enter_frames 만족해야 진입(반짝 노랑 오탐 방지),
        노랑이 사라지고 fork_exit_frames 지나면 NORMAL 복귀.
        """
        if not self.p.get("fork_focus_enable", True):
            self._focus_state = "NORMAL"
            return
        enter = int(self.p["fork_enter_frames"])
        exit_frames = int(self.p["fork_exit_frames"])
        # 노랑 총 픽셀이 임계 이상이면 '노란선 있음' = 숏컷.
        yellow_px = int(sum(sz for _, sz in yellow_cl_full))
        cand = "FOCUS_LEFT" if yellow_px >= int(self.p["fork_trigger_yellow_px"]) else "NORMAL"

        if cand != "NORMAL":
            if cand == self._focus_cand:
                self._focus_enter_cnt += 1
            else:
                self._focus_cand = cand
                self._focus_enter_cnt = 1
            self._focus_exit_cnt = 0
            if self._focus_enter_cnt >= enter:
                self._focus_state = cand
        else:
            self._focus_cand = "NORMAL"
            self._focus_enter_cnt = 0
            if self._focus_state != "NORMAL":
                self._focus_exit_cnt += 1
                if self._focus_exit_cnt >= exit_frames:
                    self._focus_state = "NORMAL"
                    self._focus_exit_cnt = 0

    # -----------------------------------------------------------------
    def _is_y_fork(self, yellow_band, yellow_top, sep, w):
        """Y자 갈림 기하 판정. band=밑동(stem), top=두 갈래.

        조건: (1) 밴드에 밑동 노랑이 있고, (2) 위 영역에 sep 이상 벌어진 노랑 2개,
             (3) 밑동이 그 두 갈래 사이에 낀다(margin 여유). 셋 다 만족해야 fork.
        위쪽 벽/배경 노랑 오탐을 '밑동을 감싸는 Y자' 조건으로 걸러낸다.
        """
        if not yellow_band or len(yellow_top) < 2:
            return False
        ty = sorted(c for c, _ in yellow_top)
        if (ty[-1] - ty[0]) <= sep:
            return False
        stem = max(yellow_band, key=lambda cs: cs[1])[0]   # 밴드 최대 덩어리 = 밑동
        margin = 0.03 * w
        return (ty[0] < stem - margin) and (ty[-1] > stem + margin)

    # -----------------------------------------------------------------
    def _focus_center(self, state, yellow_cl, white_cl, w):
        """숏컷 조향 목표 x = '가장 왼쪽 노란선 + offset'. 계산 불가면 None(→홀드).

        노랑 클러스터가 1개든 2개든 '가장 왼쪽 노랑'을 왼쪽 숏컷 경계로 삼아 그
        안쪽(오른쪽)으로 offset(폭×ratio) 만큼 들어간 지점을 목표로 한다. 항상
        왼쪽 노랑을 물고 가므로 fork 지오메트리와 무관하게 일관되게 좌조향한다.
        (두 노랑의 '중앙'을 잡는 방식은 fork 모양에 따라 우조향이 나와 폐기)

        [우측튐 방지] '가장 왼쪽 노랑'이 화면 중앙보다 오른쪽이면 = 왼쪽 갈래를 잃고
          오른쪽 stem 만 남은 것. 그걸 왼쪽 경계로 삼으면 offset 이 더해져 우측으로
          튄다(예: 185+off). 이 경우 None 을 돌려(→직전 왼쪽 목표 홀드) 우측튐을 막는다.
        offset_ratio: 작을수록 노란선에 딱 붙어 더 세게 좌커밋(0.2 권장), 0.5면 그 차선 중앙.
        """
        ys = sorted(c for c, _ in yellow_cl)
        if not ys:
            return None
        ref = ys[0]                       # 가장 왼쪽 노랑 = 왼쪽 숏컷 경계
        if ref > w / 2.0:                 # 왼쪽 노랑을 잃음(우측 stem 만) -> 홀드로 넘김
            return None
        lw = self._lane_width_guess(w)
        off = self.p["fork_focus_offset_ratio"] * lw
        return float(ref + off)

    # -----------------------------------------------------------------
    def _detect_yellow_stopline(self, yellow_m, band_top, rh, w):
        """노란 '굵은 가로선'(정지선)만 감지. 노란 세로 숏컷선/점선과 구분한다.

        각 행에서 '가장 넓은 연속 노랑 run'의 끝-끝 폭을 본다.
          - 폭이 stopline_width_ratio*w 이상이고(가로로 김),
          - run 이 자기 폭 대비 stopline_fill_ratio 이상 채워졌으면(꽉 참=점선 아님)
          그 행을 '정지선 행'으로 본다.
        이런 정지선 행이 세로로 need_rows 이상 연속(굵음)이면 정지선으로 판정한다.
        세로 숏컷선/점선은 행당 run 폭이 좁아(또는 gap 이 커서) 자연히 걸러진다.

        [대각선 정지선 강건화 - 2026-07-13]
          차가 기울어진 채 정지선을 지나면 굵은 가로선이 화면에서 '대각선'으로 보인다.
          그러면 한 행(수평 스캔라인)이 막대를 조금만 가로질러 run 이 짧아지고 min_width
          문턱을 못 넘어 정지선을 놓친다(=통과마다 잡히는 프레임 수가 들쭉날쭉).
          → 검출 전 노랑 마스크를 '세로로만'(가로=1 커널) 살짝 dilation 한다. 대각선 막대는
            인접 행의 x 가 한 행으로 합쳐져 run 이 다시 넓어지고, 세로 숏컷선은 세로 팽창으로
            x 폭이 안 늘어나 그대로 걸러진다. 폭(tilt_rows)은 stopline_tilt_tol_ratio 로 조절.
        """
        if yellow_m is None:
            return False
        gap = max(1, int(w * self.p.get("stopline_gap_ratio", 0.03)))
        min_width = self.p.get("stopline_width_ratio", 0.35) * w
        fill_need = self.p.get("stopline_fill_ratio", 0.6)
        need_rows = max(2, int(rh * self.p.get("stopline_min_rows_ratio", 0.08)))

        # 세로 전용 dilation 으로 대각선(기울어진) 정지선 흡수. x 폭은 그대로라 세로선은 안 걸림.
        m = yellow_m
        tilt_rows = int(rh * self.p.get("stopline_tilt_tol_ratio", 0.0))
        if tilt_rows > 0:
            vker = np.ones((2 * tilt_rows + 1, 1), np.uint8)   # (세로, 가로=1)
            m = cv2.dilate(yellow_m, vker)

        streak = 0
        best = 0
        for y in range(rh - 1, band_top - 1, -1):
            xs = np.where(m[y] > 0)[0]
            wide = False
            if xs.size >= 2:
                splits = np.where(np.diff(xs) > gap)[0]
                runs = np.split(xs, splits + 1)
                widest = max(runs, key=lambda r: (r[-1] - r[0]))
                span = float(widest[-1] - widest[0] + 1)
                fill = widest.size / max(1.0, span)
                if span >= min_width and fill >= fill_need:
                    wide = True
            if wide:
                streak += 1
                best = max(best, streak)
            else:
                streak = 0
        return best >= need_rows

    # -----------------------------------------------------------------
    def _update_stopline_count(self, present):
        """정지선 rising-edge 카운트 + offset/탈출 상태 갱신.

        연속 stopline_confirm_frames 프레임 '있음'이어야 1개로 확정하고,
        '없음->확정' 전환에서만 count +1(한 정지선 중복 카운트 방지).
        count1 -> 왼쪽 offset, count2 -> 오른쪽 offset + 숏컷 탈출 래치.
        """
        conf = int(self.p.get("stopline_confirm_frames", 2))
        if present:
            self._stopline_confirm += 1
            self._stopline_absent = 0
        else:
            self._stopline_confirm = 0
            self._stopline_absent += 1
        confirmed = self._stopline_confirm >= conf

        now = time.monotonic()
        # [재무장] 카운트 후, 정지선이 연속 clear_frames 프레임 '없음'으로 확실히 사라져야
        #   다음 카운트를 허용한다. (한 정지선의 감지 깜빡임으로 rising-edge 가 다시 잡혀도
        #   아직 재무장 전이면 카운트하지 않음.)
        clear_frames = int(self.p.get("stopline_clear_frames", 5))
        if self._stopline_absent >= clear_frames:
            self._stopline_rearmed = True

        # [불응기] 한 번 세면 refractory_sec 동안은 새 카운트 금지. 굵은 정지선 하나가
        #   밴드를 지나며 깜빡여 count1→count2 가 0.2초만에 연달아 터지던 것을 막는다.
        refractory = float(self.p.get("stopline_refractory_sec", 10.0))
        lockout = now < self._stopline_lockout_until

        rising = confirmed and not self._stopline_prev
        if rising and self._stopline_rearmed and not lockout:
            self._stopline_count += 1
            self._stopline_lockout_until = now + refractory
            self._stopline_rearmed = False       # 라인이 사라질 때까지 다음 카운트 잠금
            # [래치 해제] "양옆 잡으면 정지선 전까지 both_lane" 의 종료 조건 = 정지선.
            #   여기서 both 래치를 풀어 offset(count1=좌/count2=우) 거동으로 넘어간다.
            self._both_latched = False
            self._last_left_x = self._last_right_x = None
            hold = float(self.p.get("stopline_hold_sec", 1.2))
            fallback = self.p.get("stopline_offset_ratio", 0.12)
            if self._stopline_count == 1:
                self._offset_dir = -1.0          # 왼쪽으로 붙기(계속 노랑 주행)
                self._offset_mag = float(self.p.get("stopline_offset_ratio_count1", fallback))
                self._offset_until = now + hold
            elif self._stopline_count == 2:
                self._offset_dir = +1.0          # 오른쪽으로 붙기
                self._offset_mag = float(self.p.get("stopline_offset_ratio_count2", fallback))
                self._offset_until = now + hold
                self._exit_shortcut = True       # 흰+노랑 both-lane 라인디텍션으로 복귀
        self._stopline_prev = confirmed

    # -----------------------------------------------------------------
    def _make_mask(self, roi):
        blurred = cv2.GaussianBlur(roi, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)

        if self.p.get("mask_mode", "tophat") == "tophat":
            # [핵심] 차선 = 어두운 도로 위 '얇은 밝은 줄'. white top-hat 은
            #   커널보다 얇은 밝은 구조만 남기므로, 커널보다 넓은 밝은 바닥/벽
            #   블롭은 통째로 사라진다. 절대 밝기 임계(hsv)가 바닥까지 잡아
            #   실패하던 문제를 근본적으로 없앤다.
            v = hsv[:, :, 2]
            w = roi.shape[1]
            ksz = max(3, int(w * self.p["tophat_kernel_ratio"]))
            if ksz % 2 == 0:
                ksz += 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
            tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, kernel)
            _, white = cv2.threshold(
                tophat, int(self.p["tophat_thresh"]), 255, cv2.THRESH_BINARY)
            # 채도 낮은(회백) 응답만 남겨 색 있는 물체 반사를 배제(느슨하게).
            low_sat = cv2.inRange(hsv[:, :, 1], 0, int(self.p["white_s_max"]))
            white = cv2.bitwise_and(white, low_sat)
        else:
            white = cv2.inRange(hsv, self.white_lower, self.white_upper)

        mask = cv2.bitwise_or(white, yellow)
        open_k = np.ones((3, 3), np.uint8)
        close_k = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
        # 색-사이드 분석용으로 흰/노랑 마스크를 따로 보관(합친 mask 로직은 그대로).
        self._last_white = cv2.morphologyEx(white, cv2.MORPH_OPEN, open_k)
        self._last_yellow = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, open_k)
        return mask

    # -----------------------------------------------------------------
    def _trapezoid_polygon(self, w, rh):
        if not self.p.get("use_trapezoid", True):
            return None
        tl = int(w * self.p["trap_top_left_ratio"])
        tr = int(w * self.p["trap_top_right_ratio"])
        bl = int(w * self.p["trap_bottom_left_ratio"])
        br = int(w * self.p["trap_bottom_right_ratio"])
        pts = np.array([
            [bl, rh - 1], [br, rh - 1], [tr, 0], [tl, 0],
        ], np.int32)
        return pts

    # -----------------------------------------------------------------
    def _lane_width_guess(self, w):
        if self.lane_width_px is not None:
            return self.lane_width_px
        return w * self.p["default_lane_width_ratio"]

    # -----------------------------------------------------------------
    def _draw_debug(self, frame, mask, roi_top, band_top,
                    both_left, both_right, single_pts,
                    center_x, visible, error, mode,
                    left_virtual, right_virtual):
        h, w = frame.shape[:2]
        frame_cx = w // 2
        result = frame.copy()

        # ROI 음영 + 경계선
        overlay = result.copy()
        cv2.rectangle(overlay, (0, roi_top), (w, h), (30, 120, 30), -1)
        result = cv2.addWeighted(overlay, 0.15, result, 0.85, 0)
        cv2.line(result, (0, roi_top), (w, roi_top), (255, 180, 0), 2)

        # 사다리꼴 ROI
        rh = h - roi_top
        trap = self._trapezoid_polygon(w, rh)
        if trap is not None:
            trap_full = trap.copy()
            trap_full[:, 1] += roi_top
            cv2.polylines(result, [trap_full], True, (255, 255, 0), 1)

        # 근거리 밴드 상단선
        by = roi_top + band_top
        cv2.line(result, (0, by), (w, by), (120, 120, 120), 1)

        # 검출된 좌/우 끝 점 (파랑=왼, 초록=오른)
        for (x, y) in both_left:
            cv2.circle(result, (x, y + roi_top), 2, (255, 0, 0), -1)
        for (x, y) in both_right:
            cv2.circle(result, (x, y + roi_top), 2, (0, 255, 0), -1)
        # 한쪽만 잡힌 행 (주황)
        for (x, y) in single_pts:
            cv2.circle(result, (x, y + roi_top), 2, (0, 165, 255), -1)

        # 차량 중앙 기준선(빨강)
        cv2.line(result, (frame_cx, roi_top), (frame_cx, h), (0, 0, 255), 2)

        # 차로 중심선(노랑) + 오프셋 화살표
        if center_x is not None:
            cx = int(np.clip(center_x, 0, w - 1))
            cv2.line(result, (cx, roi_top), (cx, h), (0, 255, 255), 2)
            ay = h - 20
            cv2.arrowedLine(result, (frame_cx, ay), (cx, ay),
                            (0, 255, 255), 3, tipLength=0.3)

        # 상태 텍스트
        if mode.startswith("FOCUS"):
            col = (255, 0, 255)
        elif "VIRTUAL" in mode:
            col = (0, 165, 255)
        elif mode == "LOST":
            col = (0, 0, 255)
        elif mode == "HOLD_LAST_CENTER":
            col = (0, 255, 255)
        else:
            col = (0, 255, 0)
        cv2.putText(result, f"mode: {mode}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        cv2.putText(result, f"err: {error:+.3f}", (8, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        lw = self.lane_width_px if self.lane_width_px else 0
        cv2.putText(result, f"lane_w: {lw:.0f}px", (8, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 2)
        # 정지선 카운트 / offset 방향(정지선 로직 가시화)
        if self._stopline_count > 0 or self._offset_dir != 0.0:
            off_txt = ("L" if self._offset_dir < 0 else
                       "R" if self._offset_dir > 0 else "-")
            exit_txt = " EXIT" if self._exit_shortcut else ""
            cv2.putText(result,
                        f"stopline: {self._stopline_count}  off:{off_txt}{exit_txt}",
                        (8, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        return result
