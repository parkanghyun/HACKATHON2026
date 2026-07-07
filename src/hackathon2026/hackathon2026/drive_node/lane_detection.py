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
        trap = self._trapezoid_polygon(w, rh)
        if trap is not None:
            trap_mask = np.zeros((rh, w), np.uint8)
            cv2.fillPoly(trap_mask, [trap], 255)
            mask = cv2.bitwise_and(mask, trap_mask)

        # ---- 근거리 밴드에서 행별 좌/우 끝 수집 ----
        band_top = int(rh * (1.0 - self.p["ref_band_ratio"]))
        band_top = max(0, min(band_top, rh - 1))
        step = max(1, int(self.p["row_step"]))
        min_white = int(self.p["min_row_white"])
        gap_px = max(2, int(w * self.p["row_gap_ratio"]))
        min_cluster = int(self.p["min_cluster_px"])
        min_lane_w = w * self.p["min_lane_width_ratio"]
        max_lane_w = w * self.p["max_lane_width_ratio"]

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
            xs = np.where(mask[y] > 0)[0]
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

        elif len(single_x) >= min_rows:
            sx = float(np.median(single_x))
            lw = self._lane_width_guess(w)
            # [런아웃 방지] 이 한 줄이 '왼쪽 경계'인지 '오른쪽 경계'인지를
            #   화면 중앙(차량) 기준 + 히스테리시스로 판정한다. last_center(제어 출력)를
            #   기준으로 쓰지 않으므로, 한 번 틀어도 기준이 따라오지 않아 부호가 정상적으로
            #   뒤집혀 중앙으로 되돌아온다(와리가리 복원).
            #   히스테리시스: 선이 중앙을 살짝 넘나들 때 좌/우가 즉시 뒤집혀 중심이
            #   lane_width 만큼 튀는 것을 막는다(과거 판정 유지, 확실히 넘어야만 전환).
            h = self.p["single_hysteresis_ratio"] * w
            if sx < frame_cx - h:
                side = -1                     # 확실히 왼쪽 -> 왼쪽 경계
            elif sx > frame_cx + h:
                side = +1                     # 확실히 오른쪽 -> 오른쪽 경계
            elif self._single_side != 0:
                side = self._single_side      # 애매 구간: 직전 판정 유지(채터링 방지)
            else:
                side = -1 if sx <= frame_cx else +1
            self._single_side = side

            if side < 0:
                # 왼쪽 경계만 보임 -> 차로 중심은 그 오른쪽 -> 오른쪽 가상
                center_roi_x = sx + lw / 2.0
                right_virtual = True
                left_found = True
                mode = "LEFT_ONLY_VIRTUAL_RIGHT"
            else:
                # 오른쪽 경계만 보임 -> 차로 중심은 그 왼쪽 -> 왼쪽 가상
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
        if "VIRTUAL" in mode:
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
        return result
