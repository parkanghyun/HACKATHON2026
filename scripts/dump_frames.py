#!/usr/bin/env python3
"""특정 프레임 구간의 debug_image + mask 를 나란히 저장(눈으로 인식 확인용)."""
import sys
from pathlib import Path
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'hackathon2026'))
from hackathon2026.drive_node.lane_detection import LaneDetector, PARAMS  # noqa

DRIVE_YAML = ROOT / 'src' / 'config' / 'hackathon2026_drive.yaml'
CAM_WIDTH = 320


def baseline_params():
    p = dict(PARAMS)
    d = yaml.safe_load(open(DRIVE_YAML, encoding='utf-8')) or {}
    p.update((d.get('lane', {}) or {}))
    return p


def main():
    video = sys.argv[1]
    lo = int(sys.argv[2]); hi = int(sys.argv[3]); step = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    outdir = ROOT / 'lane_analysis'
    outdir.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(video)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if w != CAM_WIDTH:
            f = cv2.resize(f, (CAM_WIDTH, int(round(h * CAM_WIDTH / w))))
        frames.append(f)
    cap.release()
    det = LaneDetector(params=baseline_params())
    for i, f in enumerate(frames):
        r = det.detect(f)
        if lo <= i <= hi and (i - lo) % step == 0:
            dbg = r.debug_image
            msk = r.mask
            if msk is not None:
                if msk.ndim == 2:
                    msk = cv2.cvtColor(msk, cv2.COLOR_GRAY2BGR)
                if msk.shape[:2] != dbg.shape[:2]:
                    msk = cv2.resize(msk, (dbg.shape[1], dbg.shape[0]))
                combo = np.hstack([dbg, msk])
            else:
                combo = dbg
            combo = cv2.resize(combo, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
            cv2.putText(combo, f'f{i} {r.mode} err{r.error:+.3f} lw{r.lane_width:.0f}',
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            out = outdir / f'rc_{i:04d}.png'
            cv2.imwrite(str(out), combo)
            print('saved', out)
        if i > hi:
            break


if __name__ == '__main__':
    main()
