"""
lane_detection.py  (HACKATHON2026 production module)

drive_node.py 가 import 해서 쓰는 차선 인식 모듈.
  from hackathon2026.drive_node.lane_detection import LaneDetector
  detector = LaneDetector(params_dict['lane'])   # yaml lane: 섹션
  result = detector.detect(frame)                # LaneResult 반환

LaneResult:
  visible      : 라인 보임 여부 (False 면 drive_node 가 LANE_LOST 로 정지)
  error        : -1.0~1.0, (lane_center_x - frame_center)/frame_center
  center_x     : 라인 중심 x (px)
  debug_image  : 디버그 오버레이 (debug_view=true 일 때 imshow)

단독 튜닝은 lane_detection_tuning.py 로 하고, 튜닝이 끝난 값은
아래 PARAMS 또는 config/hackathon2026_drive.yaml 의 lane: 섹션에 반영한다.
(주의: yaml 의 lane: 키는 아래 PARAMS 기본값을 런타임에 덮어쓴다.
 트랙바로 맞춘 roi_top_ratio / HSV / 사다리꼴 값은 yaml 에도 똑같이 넣을 것.)
"""

import time
from dataclasses import dataclass, field

import cv2
import numpy as np


# =====================================================================
# 튜닝 파라미터 (여기만 만지면 됨)
# =====================================================================


PARAMS = {
    # ---- ROI (사다리꼴; 버드아이뷰 대신) ----
    # 화면 위에서 이 비율만큼 잘라내고 아래쪽만 본다. 0.55 = 아래 45% 사용.
    # 이 값이 사다리꼴 "윗변"의 높이(소실점/지평선 근처)가 된다.
    "roi_top_ratio": 0.55,

    # 사다리꼴 4점 (모두 화면 width 대비 비율).
    # 카메라가 낮아 차선이 아래는 넓고 위로 모이므로 윗변은 좁게, 아랫변은 넓게.
    # 디버그 화면에 CYAN 사다리꼴로 그려지니 그걸 보며 맞추면 됨.
    "use_trapezoid": True,
    "trap_top_left_ratio": 0.05,     # 윗변 왼쪽 x (거의 화면 왼쪽 끝)
    "trap_top_right_ratio": 0.95,    # 윗변 오른쪽 x (거의 화면 오른쪽 끝)
    "trap_bottom_left_ratio": 0.00,  # 아랫변 왼쪽 x
    "trap_bottom_right_ratio": 1.00, # 아랫변 오른쪽 x

    # ---- 근거리 기준 밴드 (조향 안정용) ----
    # ROI 하단 이 비율 구간의 평균으로 차선 중심/도로폭을 계산.
    # 소실점 근처 상단은 원근 때문에 불안정 -> 차에 가까운 아래쪽만 신뢰.
    "ref_band_ratio": 0.28,

    # ---- 흰색 차선 HSV ----
    "white_h_min": 0,   "white_h_max": 180,
    "white_s_min": 0,   "white_s_max": 70,
    "white_v_min": 170, "white_v_max": 255,

    # ---- 노란색 차선 HSV ----
    "yellow_h_min": 15, "yellow_h_max": 40,
    "yellow_s_min": 80, "yellow_s_max": 255,
    "yellow_v_min": 80, "yellow_v_max": 255,

    # ---- sliding window ----
    "n_windows": 12,          # ROI를 세로로 몇 칸으로 나눌지
    "window_margin_ratio": 0.09,      # 아랫쪽(차 근처) 창 반너비 = width * 값
    "window_margin_top_ratio": 0.05,  # 윗쪽(수렴부) 창 반너비 = width * 값(더 좁게)
    "min_pixels_recenter": 20,    # 이 픽셀 이상이면 다음 창을 재중심
    "min_lane_pixels": 60,        # 한쪽 차선으로 인정할 최소 총 픽셀 수
    "base_band_ratio": 0.35,      # 히스토그램 base 탐색용 하단 밴드 비율
    "base_min_strength": 20,      # base 피크가 이 값 이상이어야 유효(얇은/점선 대비)
    "prev_base_search_px": 90,    # 직전 base 근처 탐색 반경(px)

    # ---- 도로 폭 / 가상 차선 ----
    "default_lane_width_ratio": 0.55,  # 최근 폭 없을 때 폭 추정(px = width * 이 값)
    "min_lane_width_ratio": 0.25,      # 유효 도로폭 최소
    "max_lane_width_ratio": 0.95,      # 유효 도로폭 최대
    "lane_width_alpha": 0.15,          # 도로폭 EMA 계수(작을수록 안정)

    # ---- 시간/스무딩 ----
    "hold_time_sec": 0.5,      # 둘 다 사라졌을 때 직전 중심 유지 시간
    "error_alpha": 0.35,       # error EMA
    "center_alpha": 0.4,       # center_x EMA
    "max_error_step": 0.15,    # 프레임당 error 최대 변화량(튐 방지)

    # ---- 피팅 ----
    "poly_degree": 2,          # 차선 곡선 피팅 차수(픽셀 적으면 자동 1차)
}


@dataclass
class LaneResult:
    # drive_node.py 가 쓰는 필수 4개
    visible: bool
    error: float
    center_x: int
    debug_image: np.ndarray
    # 디버그/대시보드용 추가 정보
    mode: str = "LOST"
    mask: np.ndarray = None
    lane_width: float = 0.0
    left_fit_x: np.ndarray = None
    right_fit_x: np.ndarray = None
    plot_y: np.ndarray = None
    left_found: bool = False
    right_found: bool = False
    left_virtual: bool = False
    right_virtual: bool = False
    windows: list = field(default_factory=list)


class LaneDetector:
    def __init__(self, params=None):
        p = dict(PARAMS)
        if params:
            p.update(params)
        self.p = p

        self.white_lower = np.array(
            [p["white_h_min"], p["white_s_min"], p["white_v_min"]], np.uint8)
        self.white_upper = np.array(
            [p["white_h_max"], p["white_s_max"], p["white_v_max"]], np.uint8)
        self.yellow_lower = np.array(
            [p["yellow_h_min"], p["yellow_s_min"], p["yellow_v_min"]], np.uint8)
        self.yellow_upper = np.array(
            [p["yellow_h_max"], p["yellow_s_max"], p["yellow_v_max"]], np.uint8)

        # 시간적 상태(temporal memory)
        self.prev_left_base = None    # ROI x좌표
        self.prev_right_base = None
        self.lane_width_px = None     # 좌우 base 간격 EMA
        self.last_center_x = None     # 전체 프레임 x좌표
        self.last_seen_time = 0.0
        self.smoothed_error = 0.0
        self.smoothed_center = None

    # -----------------------------------------------------------------
    def detect(self, frame):
        h, w = frame.shape[:2]
        frame_cx = w / 2.0
        roi_top = int(h * self.p["roi_top_ratio"])
        roi = frame[roi_top:h, :]
        rh = roi.shape[0]

        mask = self._make_mask(roi)

        # 사다리꼴 ROI: 도로 모양대로 잘라 위쪽 코너의 배경/장애물 픽셀 제거
        trap = self._trapezoid_polygon(w, rh)
        if trap is not None:
            trap_mask = np.zeros((rh, w), np.uint8)
            cv2.fillPoly(trap_mask, [trap], 255)
            mask = cv2.bitwise_and(mask, trap_mask)

        # 1) 좌/우 base 찾기 (직전 프레임 근처 우선 탐색)
        left_base = self._find_base(mask, side="left")
        right_base = self._find_base(mask, side="right")

        # 2) sliding window 로 각 차선 픽셀 수집
        lx, ly, left_win = self._sliding_window(mask, left_base)
        rx, ry, right_win = self._sliding_window(mask, right_base)

        left_found = len(lx) >= self.p["min_lane_pixels"]
        right_found = len(rx) >= self.p["min_lane_pixels"]

        # 3) 다항식 피팅 -> 세로 전체에 대한 x 곡선
        plot_y = np.linspace(0, rh - 1, rh)
        left_fit_x = self._fit(lx, ly, plot_y) if left_found else None
        right_fit_x = self._fit(rx, ry, plot_y) if right_found else None

        # base로 쓸 기준: ROI 하단 근거리 밴드의 평균 (단일 행보다 안정적)
        ref_lo = int(rh * (1.0 - self.p["ref_band_ratio"]))
        ref_lo = max(0, min(ref_lo, rh - 1))

        left_x_bottom = (float(np.mean(left_fit_x[ref_lo:rh]))
                         if left_found else None)
        right_x_bottom = (float(np.mean(right_fit_x[ref_lo:rh]))
                          if right_found else None)

        # 4) 중심 계산 (+ 한쪽 소실 시 가상 차선)
        (center_roi_x, visible, mode,
         left_virtual, right_virtual,
         used_left_x, used_right_x, lane_width) = self._compute_center(
            left_x_bottom, right_x_bottom, w)

        # base 기억 갱신 (재획득 도움)
        self.prev_left_base = used_left_x if used_left_x is not None else None
        self.prev_right_base = used_right_x if used_right_x is not None else None

        # 5) error 계산 + 스무딩
        if center_roi_x is not None:
            center_full_x = int(np.clip(center_roi_x, 0, w - 1))

            if self.smoothed_center is None:
                self.smoothed_center = center_full_x
            self.smoothed_center = (
                self.p["center_alpha"] * center_full_x
                + (1 - self.p["center_alpha"]) * self.smoothed_center
            )
            center_full_x = int(self.smoothed_center)

            raw_error = (center_full_x - frame_cx) / frame_cx
            raw_error = float(np.clip(raw_error, -1.0, 1.0))

            target = (self.p["error_alpha"] * raw_error
                      + (1 - self.p["error_alpha"]) * self.smoothed_error)
            # 프레임당 변화량 제한
            step = np.clip(target - self.smoothed_error,
                           -self.p["max_error_step"], self.p["max_error_step"])
            self.smoothed_error += step

            self.last_center_x = center_full_x
        else:
            center_full_x = self.last_center_x

        error = float(np.clip(self.smoothed_error, -1.0, 1.0))

        debug = self._draw_debug(
            frame, mask, roi_top, plot_y,
            left_fit_x, right_fit_x,
            left_found, right_found,
            left_virtual, right_virtual,
            used_left_x, used_right_x,
            center_full_x, visible, error, mode,
            left_win, right_win,
        )

        return LaneResult(
            visible=visible,
            error=error,
            center_x=center_full_x if center_full_x is not None else w // 2,
            debug_image=debug,
            mode=mode,
            mask=mask,
            lane_width=lane_width if lane_width else 0.0,
            left_fit_x=left_fit_x,
            right_fit_x=right_fit_x,
            plot_y=plot_y,
            left_found=left_found,
            right_found=right_found,
            left_virtual=left_virtual,
            right_virtual=right_virtual,
            windows=left_win + right_win,
        )

    # -----------------------------------------------------------------
    def _make_mask(self, roi):
        blurred = cv2.GaussianBlur(roi, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        white = cv2.inRange(hsv, self.white_lower, self.white_upper)
        yellow = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)
        mask = cv2.bitwise_or(white, yellow)

        # 가벼운 정리만: open으로 점 노이즈 제거, 작은 close로 차선 내부 메움.
        # 큰 커널 close 금지(좌우 차선 붙어서 통째로 사라지는 원인).
        open_k = np.ones((3, 3), np.uint8)
        close_k = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
        return mask

    # -----------------------------------------------------------------
    def _trapezoid_polygon(self, w, rh):
        """ROI 좌표계(높이 rh, 너비 w)에서 사다리꼴 4점 반환. 위=0, 아래=rh-1."""
        if not self.p.get("use_trapezoid", True):
            return None
        tl = int(w * self.p["trap_top_left_ratio"])
        tr = int(w * self.p["trap_top_right_ratio"])
        bl = int(w * self.p["trap_bottom_left_ratio"])
        br = int(w * self.p["trap_bottom_right_ratio"])
        pts = np.array([
            [bl, rh - 1],   # 아래 왼쪽
            [br, rh - 1],   # 아래 오른쪽
            [tr, 0],        # 위 오른쪽
            [tl, 0],        # 위 왼쪽
        ], np.int32)
        return pts

    # -----------------------------------------------------------------
    def _find_base(self, mask, side):
        """히스토그램으로 차선 시작 x를 찾는다.
        직전 프레임 base가 있으면 그 근처만 좁게 본다(점선 안정화)."""
        rh, w = mask.shape
        band = int(rh * (1.0 - self.p["base_band_ratio"]))
        hist = np.sum(mask[band:, :] > 0, axis=0).astype(np.float32)

        if hist.max() < 1:
            return None

        prev = self.prev_left_base if side == "left" else self.prev_right_base
        r = self.p["prev_base_search_px"]

        if prev is not None:
            lo = int(max(0, prev - r))
            hi = int(min(w, prev + r))
            window = hist[lo:hi]
            if window.size > 0 and window.max() >= self.p["base_min_strength"]:
                return lo + int(np.argmax(window))
            # 직전 근처에서 못 찾으면 전체 반쪽에서 재탐색으로 폴백

        mid = w // 2
        if side == "left":
            seg = hist[:mid]
            if seg.size == 0 or seg.max() < self.p["base_min_strength"]:
                return None
            return int(np.argmax(seg))
        else:
            seg = hist[mid:]
            if seg.size == 0 or seg.max() < self.p["base_min_strength"]:
                return None
            return mid + int(np.argmax(seg))

    # -----------------------------------------------------------------
    def _sliding_window(self, mask, base_x):
        """base_x에서 시작해 위로 창을 쌓으며 차선 픽셀을 모은다."""
        if base_x is None:
            return np.array([]), np.array([]), []

        rh, w = mask.shape
        n = self.p["n_windows"]
        win_h = rh // n
        margin_bottom = int(w * self.p["window_margin_ratio"])
        margin_top = int(w * self.p["window_margin_top_ratio"])
        minpix = self.p["min_pixels_recenter"]

        nonzero = mask.nonzero()
        nz_y = nonzero[0]
        nz_x = nonzero[1]

        cur_x = int(base_x)
        lane_idx = []
        windows = []

        for i in range(n):
            # i=0 이 맨 아래. 위로 갈수록(수렴부) margin 을 좁힌다.
            frac = i / max(1, n - 1)
            margin = int(margin_bottom + (margin_top - margin_bottom) * frac)
            y_lo = rh - (i + 1) * win_h
            y_hi = rh - i * win_h
            x_lo = max(0, cur_x - margin)
            x_hi = min(w, cur_x + margin)
            windows.append((x_lo, y_lo, x_hi, y_hi))

            good = ((nz_y >= y_lo) & (nz_y < y_hi)
                    & (nz_x >= x_lo) & (nz_x < x_hi)).nonzero()[0]
            lane_idx.append(good)

            if len(good) > minpix:
                cur_x = int(np.mean(nz_x[good]))

        if lane_idx:
            lane_idx = np.concatenate(lane_idx)
            return nz_x[lane_idx], nz_y[lane_idx], windows
        return np.array([]), np.array([]), windows

    # -----------------------------------------------------------------
    def _fit(self, xs, ys, plot_y):
        deg = self.p["poly_degree"]
        # 픽셀이 적으면 저차 다항식으로(과적합/폭주 방지)
        if len(np.unique(ys)) < 3:
            deg = 1
        if len(np.unique(ys)) < 2:
            # 세로로 거의 한 줄 -> 상수
            return np.full_like(plot_y, np.mean(xs))
        try:
            coef = np.polyfit(ys, xs, deg)
        except Exception:
            coef = np.polyfit(ys, xs, 1)
        fit_x = np.polyval(coef, plot_y)
        return fit_x

    # -----------------------------------------------------------------
    def _lane_width_guess(self, w):
        if self.lane_width_px is not None:
            return self.lane_width_px
        return w * self.p["default_lane_width_ratio"]

    def _compute_center(self, left_x, right_x, w):
        now = time.monotonic()
        min_lw = w * self.p["min_lane_width_ratio"]
        max_lw = w * self.p["max_lane_width_ratio"]

        # 둘 다 보임
        if left_x is not None and right_x is not None:
            lane_w = right_x - left_x
            if min_lw < lane_w < max_lw:
                # 도로폭 EMA 갱신
                if self.lane_width_px is None:
                    self.lane_width_px = lane_w
                else:
                    a = self.p["lane_width_alpha"]
                    self.lane_width_px = a * lane_w + (1 - a) * self.lane_width_px
                center = (left_x + right_x) / 2.0
                self.last_seen_time = now
                return (center, True, "BOTH_LANES",
                        False, False, left_x, right_x, lane_w)
            else:
                # 폭이 비정상이면 더 신뢰되는 쪽(직전 폭 기준) 하나만 사용
                lane_w = self._lane_width_guess(w)
                # 화면 중앙에 가까운 쪽을 실선으로 채택
                if abs(left_x - w / 2) <= abs(right_x - w / 2):
                    vr = left_x + lane_w
                    center = (left_x + vr) / 2.0
                    self.last_seen_time = now
                    return (center, True, "BOTH_BAD_WIDTH_USE_LEFT",
                            False, True, left_x, vr, lane_w)
                else:
                    vl = right_x - lane_w
                    center = (vl + right_x) / 2.0
                    self.last_seen_time = now
                    return (center, True, "BOTH_BAD_WIDTH_USE_RIGHT",
                            True, False, vl, right_x, lane_w)

        # 왼쪽만 -> 오른쪽 가상
        if left_x is not None:
            lane_w = self._lane_width_guess(w)
            vr = left_x + lane_w
            center = (left_x + vr) / 2.0
            self.last_seen_time = now
            return (center, True, "LEFT_ONLY_VIRTUAL_RIGHT",
                    False, True, left_x, vr, lane_w)

        # 오른쪽만 -> 왼쪽 가상
        if right_x is not None:
            lane_w = self._lane_width_guess(w)
            vl = right_x - lane_w
            center = (vl + right_x) / 2.0
            self.last_seen_time = now
            return (center, True, "RIGHT_ONLY_VIRTUAL_LEFT",
                    True, False, vl, right_x, lane_w)

        # 둘 다 없음 -> 잠깐 직전 중심 유지 (visible=True 유지해서 계속 주행)
        if self.last_center_x is not None:
            if (now - self.last_seen_time) <= self.p["hold_time_sec"]:
                return (self.last_center_x, True, "HOLD_LAST_CENTER",
                        False, False, None, None, 0.0)

        return (None, False, "LOST", False, False, None, None, 0.0)

    # -----------------------------------------------------------------
    def _draw_debug(self, frame, mask, roi_top, plot_y,
                    left_fit_x, right_fit_x,
                    left_found, right_found,
                    left_virtual, right_virtual,
                    used_left_x, used_right_x,
                    center_x, visible, error, mode,
                    left_win, right_win):
        h, w = frame.shape[:2]
        frame_cx = w // 2
        result = frame.copy()

        # ROI 음영
        overlay = result.copy()
        cv2.rectangle(overlay, (0, roi_top), (w, h), (30, 120, 30), -1)
        result = cv2.addWeighted(overlay, 0.15, result, 0.85, 0)
        cv2.line(result, (0, roi_top), (w, roi_top), (255, 180, 0), 2)

        # 사다리꼴 ROI 윤곽 (튜닝용)
        trap = self._trapezoid_polygon(w, h - roi_top)
        if trap is not None:
            trap_full = trap.copy()
            trap_full[:, 1] += roi_top
            cv2.polylines(result, [trap_full], True, (255, 255, 0), 2)

        # sliding window 박스
        for (x_lo, y_lo, x_hi, y_hi) in left_win:
            cv2.rectangle(result, (x_lo, y_lo + roi_top),
                          (x_hi, y_hi + roi_top), (120, 120, 120), 1)
        for (x_lo, y_lo, x_hi, y_hi) in right_win:
            cv2.rectangle(result, (x_lo, y_lo + roi_top),
                          (x_hi, y_hi + roi_top), (120, 120, 120), 1)

        # 피팅 곡선 (실제로 잡힌 쪽만)
        if left_found and left_fit_x is not None:
            pts = np.array([np.transpose(np.vstack(
                [left_fit_x, plot_y + roi_top]))], np.int32)
            cv2.polylines(result, pts, False, (255, 0, 0), 4)
        if right_found and right_fit_x is not None:
            pts = np.array([np.transpose(np.vstack(
                [right_fit_x, plot_y + roi_top]))], np.int32)
            cv2.polylines(result, pts, False, (0, 255, 0), 4)

        # 가상 차선: 실선 쪽 피팅 곡선을 도로폭만큼 평행 이동시키되,
        # 위로 갈수록(수렴부) 간격을 좁혀서 원근에 맞춘다.
        top_w = self.p["trap_top_right_ratio"] - self.p["trap_top_left_ratio"]
        bot_w = self.p["trap_bottom_right_ratio"] - self.p["trap_bottom_left_ratio"]
        taper = (top_w / bot_w) if bot_w > 0 else 0.5
        taper = float(np.clip(taper, 0.15, 1.0))

        def _draw_virtual(base_fit, sign):
            if base_fit is None:
                return
            width_ref = self.lane_width_px if self.lane_width_px else (
                w * self.p["default_lane_width_ratio"])
            # plot_y: index 0 = 위(ROI top), 마지막 = 아래. 아래=full width, 위=taper.
            n = len(plot_y)
            fr = plot_y / max(1, (n - 1))  # 0(위)~1(아래)
            offset = width_ref * (taper + (1.0 - taper) * fr)
            vx = base_fit + sign * offset
            pts = np.array([np.transpose(np.vstack(
                [np.clip(vx, 0, w - 1), plot_y + roi_top]))], np.int32)
            cv2.polylines(result, pts, False, (0, 180, 255), 3)

        if left_virtual and right_fit_x is not None:
            _draw_virtual(right_fit_x, -1)   # 오른쪽 실선 기준 왼쪽 가상
        if right_virtual and left_fit_x is not None:
            _draw_virtual(left_fit_x, +1)    # 왼쪽 실선 기준 오른쪽 가상

        # 실선이 아예 없고 폭만으로 세운 가상(가장자리 케이스)은 세로선으로 표기
        if left_virtual and right_fit_x is None and used_left_x is not None:
            vx = int(np.clip(used_left_x, 0, w - 1))
            cv2.line(result, (vx, roi_top), (vx, h), (0, 180, 255), 2)
        if right_virtual and left_fit_x is None and used_right_x is not None:
            vx = int(np.clip(used_right_x, 0, w - 1))
            cv2.line(result, (vx, roi_top), (vx, h), (0, 180, 255), 2)

        # 차량 중앙 기준선
        cv2.line(result, (frame_cx, roi_top), (frame_cx, h), (0, 0, 255), 2)

        # 차선 중심선 + 오프셋 화살표
        if center_x is not None:
            cx = int(np.clip(center_x, 0, w - 1))
            cv2.line(result, (cx, roi_top), (cx, h), (0, 255, 255), 3)
            ay = h - 50
            cv2.arrowedLine(result, (frame_cx, ay), (cx, ay),
                            (0, 255, 255), 4, tipLength=0.25)
            cv2.circle(result, (cx, ay), 7, (0, 255, 255), -1)

        # 상태 텍스트
        if "VIRTUAL" in mode or "BAD_WIDTH" in mode:
            mode_color = (0, 180, 255)
        elif mode == "LOST":
            mode_color = (0, 0, 255)
        elif mode == "HOLD_LAST_CENTER":
            mode_color = (0, 255, 255)
        else:
            mode_color = (0, 255, 0)

        cv2.putText(result, f"mode: {mode}", (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, mode_color, 2)
        cv2.putText(result, f"visible: {visible}", (25, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (0, 255, 0) if visible else (0, 0, 255), 2)
        cv2.putText(result, f"error: {error:+.3f}", (25, 114),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        lw = self.lane_width_px if self.lane_width_px else 0
        cv2.putText(result, f"lane_w: {lw:.0f}px", (25, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        return result

