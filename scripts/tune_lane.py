#!/usr/bin/env python3
"""
tune_lane.py

녹화 주행 영상으로 lane_detection.py 의 "인식(perception) 파라미터"를 자동 튜닝한다.
(제어 게인 steering_kp/kd/base_speed 는 닫힌 루프라 녹화만으론 튜닝 불가 -> 대상 아님)

방법: 랜덤 서치. 각 파라미터 조합으로 LaneDetector 를 영상 전체에 돌려 지표를 재고,
      "인식률 + 부드러움 균형" 점수가 가장 높은 조합을 고른다.

지표:
  both_lane_rate  : mode==BOTH_LANES 프레임 비율 (양쪽 차선 인식)   [높을수록 ↑]
  visible_rate    : visible=True 비율                              [높을수록 ↑]
  lost_rate       : mode==LOST 비율                                [낮을수록 ↑]
  jitter          : 프레임간 error 변화 std (와리가리/떨림)         [낮을수록 ↑]
  abs_mean_error  : |평균 error| (센터 주행이면 0이어야)            [낮을수록 ↑]

점수 = W_BOTH*both + W_VIS*vis - W_LOST*lost - W_JITTER*jitter - W_BIAS*abs_mean_error

사용:
  python3 scripts/tune_lane.py recorded_videos/run_061838.mp4 --trials 200
  python3 scripts/tune_lane.py recorded_videos/run_061838.mp4 --trials 200 --annotate
  python3 scripts/tune_lane.py <video> --write     # 최적값을 drive.yaml 에 반영
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'hackathon2026'))
from hackathon2026.drive_node.lane_detection import LaneDetector, PARAMS  # noqa: E402

DRIVE_YAML = ROOT / 'src' / 'config' / 'hackathon2026_drive.yaml'
CAM_WIDTH = 320   # 실제 카메라 폭에 맞춰 리사이즈

# ---- "인식률 + 부드러움 균형" 가중치 ----
W_BOTH = 1.0
W_VIS = 0.3
W_LOST = 0.5
W_JITTER = 2.0     # 프레임간 떨림
W_ERRSTD = 0.8     # 전체 error 변동(대형 좌우 스윙 = 좌우반전 flip). 차 홱 틀림 억제.
W_BIAS = 0.5

# ---- 탐색 공간 ----  name -> ('float'|'int', low, high)
SEARCH_SPACE = {
    'roi_top_ratio':            ('float', 0.40, 0.56),
    'ref_band_ratio':           ('float', 0.40, 0.62),
    'white_v_min':              ('int',   120,  190),
    'white_s_max':              ('int',   60,   120),
    'row_gap_ratio':            ('float', 0.03, 0.10),
    'min_row_white':            ('int',   2,    8),
    'min_cluster_px':           ('int',   2,    6),
    'min_valid_rows':           ('int',   2,    7),
    'min_lane_width_ratio':     ('float', 0.20, 0.45),
    'default_lane_width_ratio': ('float', 0.45, 0.70),
    'error_alpha':              ('float', 0.30, 0.80),
    'center_alpha':             ('float', 0.30, 0.80),
    'max_error_step':           ('float', 0.20, 0.60),
}


def load_frames(paths, width=CAM_WIDTH, stride=1, maxf=100000):
    frames = []
    for p in paths:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            print(f'  [warn] 열기 실패: {p}')
            continue
        i = 0
        while len(frames) < maxf:
            ok, f = cap.read()
            if not ok:
                break
            if i % stride == 0:
                h, w = f.shape[:2]
                if w != width:
                    f = cv2.resize(f, (width, int(round(h * width / w))))
                frames.append(f)
            i += 1
        cap.release()
    return frames


def evaluate(params, frames):
    det = LaneDetector(params=params)      # 프레임별 시간 상태 때문에 매번 새로 생성
    errs = []
    both = vis = lost = 0
    for f in frames:
        r = det.detect(f)
        if r.mode == 'BOTH_LANES':
            both += 1
        if r.visible:
            vis += 1
        if r.mode == 'LOST':
            lost += 1
        errs.append(r.error)
    n = max(len(frames), 1)
    errs = np.asarray(errs, dtype=np.float64)
    d = np.diff(errs) if errs.size > 1 else np.zeros(1)
    return {
        'both_lane_rate': both / n,
        'visible_rate': vis / n,
        'lost_rate': lost / n,
        'jitter': float(np.std(d)),
        'err_std': float(np.std(errs)) if errs.size else 0.0,
        'mean_error': float(np.mean(errs)) if errs.size else 0.0,
        'abs_mean_error': float(abs(np.mean(errs))) if errs.size else 0.0,
        'n': n,
    }


def score(m):
    return (W_BOTH * m['both_lane_rate'] + W_VIS * m['visible_rate']
            - W_LOST * m['lost_rate'] - W_JITTER * m['jitter']
            - W_ERRSTD * m['err_std'] - W_BIAS * m['abs_mean_error'])


def fmt(m):
    return (f"both={m['both_lane_rate']*100:4.1f}% vis={m['visible_rate']*100:4.1f}% "
            f"lost={m['lost_rate']*100:4.1f}% jit={m['jitter']:.3f} "
            f"errStd={m['err_std']:.3f} bias={m['mean_error']:+.3f}")


def sample(rng, base):
    out = dict(base)
    for k, (t, a, b) in SEARCH_SPACE.items():
        out[k] = round(rng.uniform(a, b), 3) if t == 'float' else rng.randint(a, b)
    return out


def load_baseline_lane():
    with open(DRIVE_YAML, 'r', encoding='utf-8') as f:
        d = yaml.safe_load(f) or {}
    return d.get('lane', {}) or {}


def annotate(params, frames, out_path, fps=15.0):
    det = LaneDetector(params=params)
    writer = None
    for f in frames:
        r = det.detect(f)
        vis = r.debug_image
        if writer is None:
            h, w = vis.shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        writer.write(vis)
    if writer is not None:
        writer.release()


def write_yaml_block(best_params, out_path):
    """탐색한 키만 추린 lane: 블록을 파일로 저장(검토용)."""
    lines = ['# tune_lane.py 자동 튜닝 결과 (인식 파라미터). drive.yaml 의 lane: 블록에 반영.',
             'lane:']
    for k in SEARCH_SPACE:
        lines.append(f'  {k}: {best_params[k]}')
    out_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('videos', nargs='+', help='녹화 주행 영상(mp4)')
    ap.add_argument('--trials', type=int, default=200)
    ap.add_argument('--stride', type=int, default=1, help='N프레임마다 1장(속도)')
    ap.add_argument('--maxf', type=int, default=100000, help='최대 프레임 수')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--annotate', action='store_true', help='최적 파라미터로 디버그 영상 저장')
    ap.add_argument('--write', action='store_true', help='최적값을 drive.yaml lane 블록에 반영')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    frames = load_frames([Path(p) for p in args.videos], stride=args.stride, maxf=args.maxf)
    if not frames:
        print('프레임 없음. 경로 확인.')
        sys.exit(1)
    print(f'frames={len(frames)}  videos={len(args.videos)}  trials={args.trials}')
    print('=' * 70)

    base_full = dict(PARAMS)
    base_full.update(load_baseline_lane())
    bm = evaluate(base_full, frames)
    bs = score(bm)
    print(f'[baseline] score={bs:.3f}  {fmt(bm)}')
    print('-' * 70)

    best = (bs, dict(base_full), bm)   # 베이스라인을 못 이기면 그대로 둠
    improved = 0
    for i in range(args.trials):
        cand = sample(rng, base_full)
        m = evaluate(cand, frames)
        s = score(m)
        if s > best[0]:
            best = (s, cand, m)
            improved += 1
            print(f'  trial {i:3d}: NEW BEST score={s:.3f}  {fmt(m)}', flush=True)
        elif (i + 1) % 25 == 0:
            print(f'  ...trial {i+1}/{args.trials}  (best={best[0]:.3f})', flush=True)

    print('=' * 70)
    print(f'[baseline] score={bs:.3f}  {fmt(bm)}')
    print(f'[best]     score={best[0]:.3f}  {fmt(best[2])}   (개선 {improved}회)')
    print('-' * 70)
    print('바뀐 인식 파라미터 (baseline -> best):')
    for k in SEARCH_SPACE:
        b0 = base_full.get(k)
        b1 = best[1][k]
        flag = '' if b0 == b1 else '  <-- 변경'
        print(f'  {k:26s}: {b0} -> {b1}{flag}')

    out_yaml = ROOT / 'scripts' / 'tuned_lane_params.yaml'
    write_yaml_block(best[1], out_yaml)
    print(f'\n최적 파라미터 저장: {out_yaml}')

    if args.annotate:
        out_vid = ROOT / 'recorded_videos' / 'tuned_lane_preview.mp4'
        annotate(best[1], frames, out_vid)
        print(f'디버그 미리보기 영상: {out_vid}')

    if args.write:
        _apply_to_drive_yaml(best[1])
        print(f'drive.yaml lane 블록에 반영 완료: {DRIVE_YAML}')


def _apply_to_drive_yaml(best_params):
    """drive.yaml 의 lane: 하위 키 중 탐색한 것만 값 치환(다른 주석/키 보존은 단순 교체)."""
    text = DRIVE_YAML.read_text(encoding='utf-8').splitlines()
    searched = set(SEARCH_SPACE)
    out = []
    in_lane = False
    for line in text:
        stripped = line.strip()
        if stripped == 'lane:' or line.rstrip() == 'lane:':
            in_lane = True
            out.append(line)
            continue
        if in_lane and line and not line[0].isspace() and stripped:
            in_lane = False   # lane 블록 끝(들여쓰기 없는 새 키)
        if in_lane and ':' in stripped:
            key = stripped.split(':', 1)[0].strip()
            if key in searched:
                indent = line[:len(line) - len(line.lstrip())]
                out.append(f'{indent}{key}: {best_params[key]}')
                continue
        out.append(line)
    DRIVE_YAML.write_text('\n'.join(out) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
