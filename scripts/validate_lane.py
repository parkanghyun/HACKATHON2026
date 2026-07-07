#!/usr/bin/env python3
"""
validate_lane.py - 여러 녹화에서 프레임 단위 '지각(perception)' 지표로 후보 파라미터를
베이스라인과 비교한다. (overfit 방지 = 여러 영상 동시 검증)

[중요] hold/lost 지속시간·deadmax 같은 '시간 기반' 지표는 오프라인(프레임을 빠르게 처리)에서
       벽시계 시간이 거의 안 흘러 신뢰 불가. 그래서 여기서는 시간 무관한 프레임 지표만 쓴다:
  both%    : 양쪽차선 프레임 비율
  single%  : 한쪽차선(가상중심) 프레임 비율
  nodet%   : 둘 다 못 찾은 프레임 비율  ★진짜 지각 실패. 낮을수록 좋음(커브에서 놓침)
  flips    : |err|>0.15 에서 부호 반전 횟수(단선 좌/우 오판 요동). 낮을수록 좋음
  |e|p90   : |error| 90퍼센타일(참고)

영상 1회 로드 후 베이스라인+모든 후보를 한 번에 평가한다.
사용: python3 scripts/validate_lane.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'hackathon2026'))
from hackathon2026.drive_node.lane_detection import LaneDetector, PARAMS  # noqa: E402

DRIVE_YAML = ROOT / 'src' / 'config' / 'hackathon2026_drive.yaml'
VID = ROOT / 'recorded_videos'
CAM_WIDTH = 320

VALSET = [
    ('run_050540.mp4', 'left-curve(문제)'),
    ('run_045448.mp4', 'curve/best'),
    ('run_105332.mp4', 'long/curve'),
    ('run_061838.mp4', 'long/curve'),
    ('run_035302.mp4', 'curve'),
    ('run_103316.mp4', 'straight(회귀)'),
    ('run_034659.mp4', 'straight(회귀)'),
]

# 2차: 1차에서 이득 확인된 sparse 고정 + 부호반전(flips) 억제용 히스테리시스 확대.
SPARSE = {'min_valid_rows': 3, 'min_row_white': 3}
CANDIDATES = {
    'sparse':         dict(SPARSE),
    'hys15':          {'single_hysteresis_ratio': 0.15},
    'hys20':          {'single_hysteresis_ratio': 0.20},
    'hys25':          {'single_hysteresis_ratio': 0.25},
    'sparse+hys15':   {**SPARSE, 'single_hysteresis_ratio': 0.15},
    'sparse+hys20':   {**SPARSE, 'single_hysteresis_ratio': 0.20},
    'sparse+hys25':   {**SPARSE, 'single_hysteresis_ratio': 0.25},
}


def baseline_params():
    p = dict(PARAMS)
    d = yaml.safe_load(open(DRIVE_YAML, encoding='utf-8')) or {}
    p.update((d.get('lane', {}) or {}))
    return p


def load(path):
    cap = cv2.VideoCapture(str(path))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if w != CAM_WIDTH:
            f = cv2.resize(f, (CAM_WIDTH, int(round(h * CAM_WIDTH / w))))
        fr.append(f)
    cap.release()
    return fr


def metrics(frames, params):
    det = LaneDetector(params=params)
    modes, errs = [], []
    for f in frames:
        r = det.detect(f)
        modes.append(r.mode)
        errs.append(r.error)
    n = max(len(frames), 1)
    errs = np.asarray(errs)
    both = sum(m == 'BOTH_LANES' for m in modes)
    single = sum('ONLY' in m for m in modes)
    # nodet: 이번 프레임에 실제 검출 실패(HOLD/LOST 둘 다 = 라인 못 찾음). 시간무관.
    nodet = sum(m in ('HOLD_LAST_CENTER', 'LOST') for m in modes)
    flips = 0
    last = 0
    for e in errs:
        if abs(e) > 0.15:
            s = 1 if e > 0 else -1
            if last != 0 and s != last:
                flips += 1
            last = s
    p90 = float(np.percentile(np.abs(errs), 90)) if errs.size else 0.0
    return dict(both=both / n, single=single / n, nodet=nodet / n,
                flips=flips, p90=p90)


def main():
    base = baseline_params()
    names = ['baseline'] + list(CANDIDATES)
    paramsets = {'baseline': base}
    for k, ov in CANDIDATES.items():
        pp = dict(base); pp.update(ov); paramsets[k] = pp

    # video -> variant -> metrics
    table = {}
    for vname, tag in VALSET:
        p = VID / vname
        if not p.exists() or p.stat().st_size == 0:
            print(f'skip {vname}'); continue
        frames = load(p)
        table[(vname, tag)] = {k: metrics(frames, paramsets[k]) for k in names}
        print(f'  loaded+scored {vname} ({len(frames)}f)', flush=True)

    # 후보별 요약: 문제영상 nodet 개선 + 회귀셋 both 유지 + flips
    print('\n' + '=' * 78)
    print('후보별 결과 (Δ = baseline 대비, 문제영상=run_050540)')
    print('=' * 78)
    prob = ('run_050540.mp4', 'left-curve(문제)')
    straights = [k for k in table if '회귀' in k[1]]
    curves = [k for k in table if k != prob and '회귀' not in k[1]]

    def avg(keys, variant, field):
        return sum(table[k][variant][field] for k in keys) / max(len(keys), 1)

    hdr = f"{'variant':13} {'문제nodet%':>9} {'Δ':>6} {'문제both%':>9} {'커브both%':>9} {'직진both%':>9} {'전체flips':>8}"
    print(hdr); print('-' * 78)
    for v in names:
        pn = table[prob][v]['nodet'] * 100 if prob in table else 0
        pn0 = table[prob]['baseline']['nodet'] * 100 if prob in table else 0
        pb = table[prob][v]['both'] * 100 if prob in table else 0
        cb = avg(curves, v, 'both') * 100
        sb = avg(straights, v, 'both') * 100
        fl = sum(table[k][v]['flips'] for k in table)
        d = pn - pn0
        print(f"{v:13} {pn:9.1f} {d:+6.1f} {pb:9.1f} {cb:9.1f} {sb:9.1f} {fl:8d}")
    print('=' * 78)
    print('해석: 문제nodet%↓ 이면서 커브both%/직진both% 유지, flips 안 늘어야 채택 가치.')


if __name__ == '__main__':
    main()
