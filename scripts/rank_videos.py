#!/usr/bin/env python3
"""각 녹화 영상에 LaneDetector 를 돌려 '라인 인식이 잘 되는' 영상 순위를 매긴다."""
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'hackathon2026'))
from hackathon2026.drive_node.lane_detection import LaneDetector, PARAMS  # noqa: E402

DRIVE_YAML = ROOT / 'src' / 'config' / 'hackathon2026_drive.yaml'
VID_DIR = ROOT / 'recorded_videos'
CAM_WIDTH = 320


def baseline_params():
    p = dict(PARAMS)
    with open(DRIVE_YAML, 'r', encoding='utf-8') as f:
        d = yaml.safe_load(f) or {}
    p.update((d.get('lane', {}) or {}))
    return p


def analyze(path, params):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    det = LaneDetector(params=params)
    errs, both, vis, lost, n = [], 0, 0, 0, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if w != CAM_WIDTH:
            f = cv2.resize(f, (CAM_WIDTH, int(round(h * CAM_WIDTH / w))))
        r = det.detect(f)
        both += r.mode == 'BOTH_LANES'
        vis += bool(r.visible)
        lost += r.mode == 'LOST'
        errs.append(r.error)
        n += 1
    cap.release()
    if n == 0:
        return None
    errs = np.asarray(errs, dtype=np.float64)
    d = np.diff(errs) if errs.size > 1 else np.zeros(1)
    return {
        'frames': n,
        'both': both / n,
        'vis': vis / n,
        'lost': lost / n,
        'jitter': float(np.std(d)),
        'err_std': float(np.std(errs)),
        'bias': float(np.mean(errs)),
    }


def quality(m):
    # 라인 인식 품질: 양쪽차선/가시 높고, lost/떨림/스윙 낮을수록 좋음
    return (1.0 * m['both'] + 0.3 * m['vis']
            - 0.6 * m['lost'] - 2.0 * m['jitter'] - 0.8 * m['err_std'])


def main():
    params = baseline_params()
    if len(sys.argv) > 1:
        vids = [Path(a) for a in sys.argv[1:]]
    else:
        vids = sorted(VID_DIR.glob('*.mp4'))
    rows = []
    for v in vids:
        if v.stat().st_size == 0:
            print(f'[skip] {v.name} (0 bytes)')
            continue
        m = analyze(v, params)
        if m is None:
            print(f'[skip] {v.name} (열기 실패/프레임 없음)')
            continue
        m['name'] = v.name
        m['q'] = quality(m)
        rows.append(m)

    rows.sort(key=lambda r: r['q'], reverse=True)
    print('\n' + '=' * 92)
    print(f"{'순위':>3} {'영상':32} {'품질':>6} {'both':>6} {'vis':>6} {'lost':>6} "
          f"{'jit':>6} {'errStd':>7} {'bias':>7} {'frames':>6}")
    print('-' * 92)
    for i, r in enumerate(rows, 1):
        print(f"{i:>3} {r['name']:32} {r['q']:6.3f} {r['both']*100:5.1f}% "
              f"{r['vis']*100:5.1f}% {r['lost']*100:5.1f}% {r['jitter']:6.3f} "
              f"{r['err_std']:7.3f} {r['bias']:+7.3f} {r['frames']:6d}")
    print('=' * 92)


if __name__ == '__main__':
    main()
