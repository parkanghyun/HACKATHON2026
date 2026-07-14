"""
aruco_detection.py

ArUco 마커 검출 보조 모듈입니다. (ROS2 노드가 아니며 yolo_node.py에서 import해서 사용)

용도: "마커가 보이면 정지" 만 판단합니다.
- 마커 ID는 구분하지 않습니다 (아무 마커나 보이면 정지 신호).
- 3D 포즈/거리/카메라 캘리브레이션은 사용하지 않습니다 (이 용도엔 불필요).
- OpenCV 5.0 호환: 5.0에서 제거된 estimatePoseSingleMarkers 등은 쓰지 않습니다.

두 단계로 판단합니다:
1) 정식 디코딩(strict): cv2.aruco.detectMarkers 로 ID까지 정확히 읽으면 confidence=1.0.
2) 느슨한 판단(loose): 정식 디코딩에 실패해도, OpenCV가 찾은 "마커 후보 사각형"(rejected)
   중에 "검은 테두리 + 내부 흑백 패턴" 점수가 min_confidence 이상이면 마커로 인정.
   -> 각도가 급하거나 화질이 나빠 ID를 못 읽어도 "마커처럼 생겼으면" 정지시킬 수 있습니다.
"""

from dataclasses import dataclass, field
import cv2
import numpy as np


# 문자열 설정값 -> OpenCV 딕셔너리 상수
_DICT_MAP = {
    '4X4_50': cv2.aruco.DICT_4X4_50,
    '4X4_100': cv2.aruco.DICT_4X4_100,
    '4X4_250': cv2.aruco.DICT_4X4_250,
    '5X5_50': cv2.aruco.DICT_5X5_50,
    '5X5_100': cv2.aruco.DICT_5X5_100,
    '6X6_50': cv2.aruco.DICT_6X6_50,
    '6X6_100': cv2.aruco.DICT_6X6_100,
    '6X6_250': cv2.aruco.DICT_6X6_250,
    '7X7_50': cv2.aruco.DICT_7X7_50,
    'ARUCO_ORIGINAL': cv2.aruco.DICT_ARUCO_ORIGINAL,
}


@dataclass
class ArucoResult:
    stop: bool = False           # 마커(또는 마커같은 후보) 보임 + 조건 충족 -> 정지
    detected: bool = False       # 마커 또는 후보가 하나라도 잡혔는지
    decoded: bool = False        # 정식 디코딩(정확한 ID)까지 성공했는지
    confidence: float = 0.0      # 0.0~1.0 (디코딩되면 1.0, 아니면 후보 점수)
    max_marker_px: int = 0       # 화면상 가장 큰 마커/후보의 변 길이(px)
    ids: list = field(default_factory=list)


class ArucoStopDetector:
    def __init__(self, dictionary='6X6_50', min_marker_px=0, logger=None,
                 loose=True, min_confidence=0.6, loose_min_px=24):
        """
        loose         : True면 디코딩 실패해도 "마커같은 후보"를 confidence로 판정.
        min_confidence: loose 판정 임계값(0~1). 기본 0.6 = 60% 이상이면 정지.
        loose_min_px  : loose 후보로 인정할 최소 변 길이(px). 너무 작은 노이즈 사각형 배제.
        """
        self.logger = logger
        dict_key = str(dictionary).upper()
        dict_id = _DICT_MAP.get(dict_key)
        if dict_id is None:
            self._log(f"unknown aruco dictionary '{dictionary}', fallback to 6X6_50")
            dict_id = cv2.aruco.DICT_6X6_50
            dict_key = '6X6_50'
        self.dictionary_name = dict_key

        aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        params = cv2.aruco.DetectorParameters()
        # 저해상도 / 비스듬한 각도에서도 검출률을 높이는 파라미터 (실측 기반 튜닝)
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 53
        params.adaptiveThreshWinSizeStep = 6
        params.minMarkerPerimeterRate = 0.02
        params.maxMarkerPerimeterRate = 4.0
        params.polygonalApproxAccuracyRate = 0.06
        # --- [safe 튜닝] 각도/블러 마커 판독률 개선 (녹화 3편 검증) ---
        #   run_99 619->637, run_100 52->64 (진짜 마커 더 잡음),
        #   run_101(마커 없음) 0->0 (오검출 안 늘어남). 계산비용 미미(aruco는 가벼움).
        #   [주의] errorCorrectionRate/border 관대화는 마커 없는 영상에서 헛디코딩(0->51)이
        #          나와서 일부러 넣지 않았다. 정확도만 높이는 두 가지만 사용한다.
        # 코너 위치를 서브픽셀로 보정 -> 각지거나 흐릴 때 판독 안정.
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        # 셀당 표본 픽셀 상향(기본 4) -> 원근으로 찌그러진 마커 비트 판독 정확도↑.
        params.perspectiveRemovePixelPerCell = 8
        self.detector = cv2.aruco.ArucoDetector(aruco_dict, params)

        self.min_marker_px = max(0, int(min_marker_px))
        self.loose = bool(loose)
        self.min_confidence = float(min_confidence)
        self.loose_min_px = max(8, int(loose_min_px))

        # 디버그 이미지에 그릴 수 있도록 마지막 검출 결과를 보관
        self._last_corners = None
        self._last_ids = None
        self._last_loose_quad = None    # loose로 잡힌 후보(디코딩 실패) 사각형
        self._last_confidence = 0.0

    def _log(self, msg):
        if self.logger is not None:
            self.logger.info(str(msg))
        else:
            print(msg)

    @staticmethod
    def _quad_side_px(quad):
        pts = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
        w = pts[:, 0].max() - pts[:, 0].min()
        h = pts[:, 1].max() - pts[:, 1].min()
        return int(round(max(w, h)))

    def _score_candidate(self, gray, quad):
        """마커 후보 사각형이 '아루코 마커처럼' 생겼는지 0.0~1.0 점수로 반환.

        후보를 정사각형으로 펴서 8x8 칸으로 나눠 평가한다.
        점수 = 0.4*(테두리 검은비율) + 0.3*(내부 흑백 다양성) + 0.3*(내부 칸 또렷함)
        - 테두리: 바깥 1칸 링이 검은지 (진짜 마커는 검은 테두리).
        - 다양성: 내부가 흑/백 섞여 있는지 (전부 검거나 흰 사각형 배제).
        - 또렷함: 내부 칸들이 '확실한 흑' 또는 '확실한 백'인지. 그림자진 어두운 물체는
                  회색 그라데이션이라 이 값이 낮아 오검출로 걸러진다(핵심).
        """
        # 정사각형 게이트: 진짜 마커는 정사각형이라 네 변 길이가 비슷하다.
        # 길쭉한 물체(케이블 몰딩, 책 모서리 등)는 여기서 걸러진다.
        pts = np.asarray(quad, dtype=np.float32).reshape(4, 2)
        sides = [float(np.linalg.norm(pts[i] - pts[(i + 1) % 4])) for i in range(4)]
        smin, smax = min(sides), max(sides)
        if smax < 1e-3 or (smin / smax) < 0.55:
            return 0.0

        S = 64
        grid = 8
        cell = S // grid
        dst = np.array([[0, 0], [S - 1, 0], [S - 1, S - 1], [0, S - 1]], dtype=np.float32)
        src = np.asarray(quad, dtype=np.float32).reshape(4, 2)
        try:
            M = cv2.getPerspectiveTransform(src, dst)
            warp = cv2.warpPerspective(gray, M, (S, S)).astype(np.float32) / 255.0
        except cv2.error:
            return 0.0

        # 8x8 칸 평균값(0=검정 ~ 1=흰색). 국소 대비를 위해 전체 min-max 정규화.
        cells = warp.reshape(grid, cell, grid, cell).mean(axis=(1, 3))
        lo, hi = float(cells.min()), float(cells.max())
        if hi - lo < 0.15:                 # 대비가 거의 없으면 마커 아님
            return 0.0
        cells = (cells - lo) / (hi - lo)

        border = np.ones((grid, grid), dtype=bool)
        border[1:-1, 1:-1] = False
        inner = cells[1:-1, 1:-1]

        border_black = float((cells[border] < 0.5).mean())
        inner_black_ratio = float((inner < 0.5).mean())
        inner_div = 2.0 * min(inner_black_ratio, 1.0 - inner_black_ratio)   # 0.5:0.5 -> 1.0
        # 또렷함: 내부 칸이 확실한 흑(<0.3) 또는 확실한 백(>0.7)인 비율
        decisive = float(((inner < 0.3) | (inner > 0.7)).mean())

        return float(0.4 * border_black + 0.3 * inner_div + 0.3 * decisive)

    def detect(self, frame):
        """BGR(또는 gray) 프레임을 받아 ArucoResult를 반환한다."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners, ids, rejected = self.detector.detectMarkers(gray)
        self._last_corners = corners
        self._last_ids = ids
        self._last_loose_quad = None
        self._last_confidence = 0.0

        # 1) 정식 디코딩 성공 -> confidence 1.0
        if ids is not None and len(ids) > 0:
            max_px = 0
            for c in corners:
                max_px = max(max_px, self._quad_side_px(c))
            id_list = [int(i) for i in ids.flatten()]
            stop = max_px >= self.min_marker_px
            self._last_confidence = 1.0
            return ArucoResult(stop=stop, detected=True, decoded=True,
                               confidence=1.0, max_marker_px=max_px, ids=id_list)

        # 2) 느슨한 판단: 버려진 후보 사각형을 점수화
        if self.loose and rejected:
            best_conf = 0.0
            best_px = 0
            best_quad = None
            for cand in rejected:
                px = self._quad_side_px(cand)
                if px < max(self.loose_min_px, self.min_marker_px):
                    continue
                conf = self._score_candidate(gray, cand)
                if conf > best_conf:
                    best_conf, best_px, best_quad = conf, px, cand

            self._last_confidence = best_conf
            if best_conf >= self.min_confidence:
                self._last_loose_quad = best_quad
                return ArucoResult(stop=True, detected=True, decoded=False,
                                   confidence=best_conf, max_marker_px=best_px, ids=[])
            # 임계값엔 못 미쳤지만 후보 자체는 있었음(디버그 참고용)
            if best_quad is not None:
                return ArucoResult(stop=False, detected=True, decoded=False,
                                   confidence=best_conf, max_marker_px=best_px, ids=[])

        return ArucoResult()

    def draw(self, frame):
        """마지막 detect() 결과를 프레임 위에 그린다 (디버그용). detectMarkers를 다시 부르지 않음."""
        if self._last_ids is not None and len(self._last_ids) > 0:
            cv2.aruco.drawDetectedMarkers(frame, self._last_corners, self._last_ids)
        elif self._last_loose_quad is not None:
            pts = np.asarray(self._last_loose_quad, dtype=np.int32).reshape(-1, 2)
            cv2.polylines(frame, [pts], True, (0, 165, 255), 2)
            cv2.putText(frame, f'{self._last_confidence * 100:.0f}%',
                        (pts[:, 0].min(), max(12, pts[:, 1].min() - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
        return frame
