#!/usr/bin/env python3
"""
play_lane.py - 녹화 영상에 LaneDetector 를 프레임별로 돌려 인식 결과를 본다.

두 가지 모드:
  1) 기본: imshow 대화형 뷰어 (직접 눈으로 확인)
       space=재생/일시정지  d=다음  a=이전  s=현재프레임 저장  q=종료
       재생 중에도 프레임 인덱스/시간/mode/error 오버레이가 보인다.
  2) --report: imshow 없이 프레임별 mode/error 타임라인을 텍스트로 출력.
       (커브 구간에서 무슨 인식을 했는지 로그로 확인)

예:
  python3 scripts/play_lane.py recorded_videos/run_050540.mp4
  python3 scripts/play_lane.py recorded_videos/run_050540.mp4 --report
  python3 scripts/play_lane.py recorded_videos/run_050540.mp4 --scale 2.5 --start 120
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'hackathon2026'))
from hackathon2026.drive_node.lane_detection import LaneDetector, PARAMS  # noqa: E402

DRIVE_YAML = ROOT / 'src' / 'config' / 'hackathon2026_drive.yaml'
CAM_WIDTH = 320


def baseline_params():
    p = dict(PARAMS)
    with open(DRIVE_YAML, 'r', encoding='utf-8') as f:
        d = yaml.safe_load(f) or {}
    p.update((d.get('lane', {}) or {}))
    return p


def read_frames(path, width=CAM_WIDTH):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if w != width:
            f = cv2.resize(f, (width, int(round(h * width / w))))
        frames.append(f)
    cap.release()
    return frames, fps


def run_report(frames, fps, params):
    det = LaneDetector(params=params)
    print(f'frames={len(frames)}  fps={fps:.1f}')
    print(f"{'idx':>5} {'t(s)':>6} {'mode':26} {'err':>7} {'lane_w':>7}")
    print('-' * 60)
    prev_mode = None
    errs = []
    for i, f in enumerate(frames):
        r = det.detect(f)
        errs.append(r.error)
        t = i / fps
        # 상태가 바뀌거나 error 가 큰(|err|>0.2) 프레임만 눈에 띄게 출력
        mark = ''
        if r.mode != prev_mode:
            mark = '  <-- mode 변화'
        big = abs(r.error) > 0.20
        if mark or big or i % 15 == 0:
            flag = mark or ('  <-- |err| 큼(틀어야 함)' if big else '')
            print(f'{i:5d} {t:6.2f} {r.mode:26} {r.error:+7.3f} '
                  f'{r.lane_width:7.1f}{flag}')
        prev_mode = r.mode
    errs = np.asarray(errs)
    print('-' * 60)
    print(f'error 요약: min={errs.min():+.3f}  max={errs.max():+.3f}  '
          f'mean={errs.mean():+.3f}  std={errs.std():.3f}')
    print('(err<0=좌회전 지령, err>0=우회전 지령. 왼쪽 커브면 err 가 음수로 커져야 함)')


def run_viewer(frames, fps, params, scale, start, save_dir):
    det = LaneDetector(params=params)
    # 시간 상태 때문에 처음부터 순차 처리해 debug 프레임을 미리 만들어 둔다.
    debugs, infos = [], []
    for f in frames:
        r = det.detect(f)
        debugs.append(r.debug_image)
        infos.append((r.mode, r.error))

    n = len(debugs)
    i = max(0, min(start, n - 1))
    playing = True
    delay = max(1, int(1000 / fps))
    win = 'lane (space=play/pause  d=next  a=prev  s=save  q=quit)'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        img = debugs[i].copy()
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_NEAREST)
        mode, err = infos[i]
        cv2.putText(img, f'frame {i}/{n-1}  t={i/fps:.2f}s',
                    (8, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 255), 2)
        cv2.imshow(win, img)
        key = cv2.waitKey(delay if playing else 0) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord(' '):
            playing = not playing
        elif key == ord('d'):
            playing = False
            i = min(i + 1, n - 1)
        elif key == ord('a'):
            playing = False
            i = max(i - 1, 0)
        elif key == ord('s'):
            out = Path(save_dir) / f'frame_{i:04d}.png'
            cv2.imwrite(str(out), debugs[i])
            print(f'saved {out}')
        elif playing:
            if i < n - 1:
                i += 1
            else:
                playing = False
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('--report', action='store_true', help='imshow 없이 타임라인 텍스트')
    ap.add_argument('--scale', type=float, default=2.5, help='뷰어 확대 배율')
    ap.add_argument('--start', type=int, default=0, help='시작 프레임')
    ap.add_argument('--save-dir', default=str(ROOT / 'recorded_videos'))
    args = ap.parse_args()

    frames, fps = read_frames(args.video)
    if not frames:
        print('프레임 없음/열기 실패:', args.video)
        sys.exit(1)
    params = baseline_params()
    if args.report:
        run_report(frames, fps, params)
    else:
        run_viewer(frames, fps, params, args.scale, args.start, args.save_dir)


if __name__ == '__main__':
    main()
