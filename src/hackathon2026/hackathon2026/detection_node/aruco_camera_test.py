#!/usr/bin/env python3
"""
aruco_camera_test.py

카메라만 열어서 aruco_detection.ArucoStopDetector 로 "마커 보임=정지" 판단이
잘 되는지 눈/귀로 확인하는 단독 실행 스크립트입니다. (ROS2 불필요)

- 매 프레임 detect() 를 돌리고, 마커가 새로 잡히는 "순간"(rising edge)에 삐- 소리를 냅니다.
  (매 프레임마다 울리면 시끄러우므로 새로 검출될 때만 울립니다.)
- 터미널에는 검출 상태/마커 크기/ID 를 실시간으로 출력합니다.
- 화면이 있으면(--show) 검출 박스를 그린 창을 띄우고, 없으면(헤드리스) 그냥 로그만 냅니다.

실행:
    python3 aruco_camera_test.py                 # 기본(설정파일에서 카메라 읽음)
    python3 aruco_camera_test.py --show          # 디버그 창 표시
    python3 aruco_camera_test.py --min-px 60     # 60px 이상 커야 정지로 인정
    python3 aruco_camera_test.py --device /dev/video1 --width 320 --height 180
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

# 같은 폴더의 모듈을 import (스크립트 단독 실행 대비 경로 보정)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aruco_detection import ArucoStopDetector  # noqa: E402
from beeper import Beeper  # noqa: E402


# ---------------------------------------------------------------------------
# 설정 로드 / 카메라 열기 (camera_node.py 와 동일한 로직 축약본)
# ---------------------------------------------------------------------------
def find_config_path():
    for base in Path(__file__).resolve().parents:
        candidate = base / 'src' / 'config' / 'vehicle_config.yaml'
        if candidate.exists():
            return candidate
    return None


def load_config():
    cfg = {}
    path = find_config_path()
    if path is None:
        return cfg
    try:
        import yaml
        with open(path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as exc:
        print(f'[warn] config 읽기 실패({path}): {exc}')
    return cfg


def build_pipelines(device, width, height, use_usb, flip_method='rotate-180'):
    if use_usb:
        mjpg = (
            f"v4l2src device={device} io-mode=2 ! "
            "image/jpeg,framerate=30/1 ! jpegdec ! "
            "videoconvert ! videoscale ! "
            f"video/x-raw,format=BGR,width={width},height={height},framerate=30/1 ! "
            "appsink sync=false drop=true max-buffers=1"
        )
        raw = (
            f"v4l2src device={device} io-mode=2 ! "
            "videoconvert ! videoscale ! "
            f"video/x-raw,format=BGR,width={width},height={height},framerate=30/1 ! "
            "appsink sync=false drop=true max-buffers=1"
        )
        return [mjpg, raw]
    mipi = (
        f"v4l2src device={device} io-mode=2 ! "
        f"video/x-raw,format=NV12,width={width},height={height},framerate=30/1 ! "
        f"videoconvert ! videoflip method={flip_method} ! "
        "video/x-raw,format=BGR ! appsink sync=false drop=true max-buffers=1"
    )
    return [mipi]


def open_capture(device, width, height, use_usb):
    for pipeline in build_pipelines(device, width, height, use_usb):
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            print(f'[camera] GStreamer 파이프라인으로 열림')
            return cap
        cap.release()

    print('[camera] GStreamer 실패 -> OpenCV V4L2 로 폴백')
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if cap.isOpened():
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, 30)
        except Exception:
            pass
        print(f'[camera] OpenCV V4L2 로 열림: {device}')
        return cap
    cap.release()
    return None


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    cfg = load_config()

    ap = argparse.ArgumentParser(description='ArUco 카메라 단독 테스트 (검출 시 삐- 소리)')
    ap.add_argument('--device', default=None, help='카메라 장치 (기본: 설정파일)')
    ap.add_argument('--width', type=int, default=None, help='캡처 폭 (기본: 설정파일)')
    ap.add_argument('--height', type=int, default=None, help='캡처 높이 (기본: 설정파일)')
    ap.add_argument('--dictionary', default=None, help='ArUco 딕셔너리 (기본: 6X6_50)')
    ap.add_argument('--min-px', type=int, default=0, help='정지로 인정할 최소 마커 크기(px)')
    ap.add_argument('--min-conf', type=float, default=0.6,
                    help='loose 판정 임계값(0~1). 기본 0.6 = "마커같음 60%%+" 이면 정지')
    ap.add_argument('--strict', action='store_true',
                    help='loose 판단 끄고 정식 디코딩(정확한 ID)만 사용')
    ap.add_argument('--show', action='store_true', help='디버그 창 표시')
    ap.add_argument('--no-beep', action='store_true', help='소리 끄기')
    args = ap.parse_args()

    use_usb = bool(cfg.get('USB_CAM', True))
    if use_usb:
        device = args.device or str(cfg.get('USB_CAM_DEVICE', '/dev/video1'))
    else:
        device = args.device or str(cfg.get('MIPI_CAM_DEVICE', '/dev/video0'))
    width = args.width or int(cfg.get('IMAGE_WIDTH', 320))
    height = args.height or int(cfg.get('IMAGE_HEIGHT', 180))
    dictionary = args.dictionary or '6X6_50'

    mode = 'strict(정식 디코딩만)' if args.strict else f'loose(마커같음 >= {args.min_conf*100:.0f}%)'
    print('=' * 60)
    print(f'[설정] device={device}  size={width}x{height}  usb={use_usb}')
    print(f'[설정] dictionary={dictionary}  min_marker_px={args.min_px}')
    print(f'[설정] 판정모드={mode}')
    print(f'[설정] show={args.show}  beep={not args.no_beep}')
    print('=' * 60)

    cap = open_capture(device, width, height, use_usb)
    if cap is None:
        print(f'[error] 카메라를 열 수 없습니다: {device}')
        sys.exit(1)

    detector = ArucoStopDetector(
        dictionary=dictionary,
        min_marker_px=args.min_px,
        loose=not args.strict,
        min_confidence=args.min_conf,
    )
    beeper = None if args.no_beep else Beeper()

    prev_stop = False          # 직전 프레임의 정지 상태 (rising edge 감지용)
    frame_count = 0
    detect_count = 0
    t0 = time.time()

    print('[run] 시작. Ctrl+C 로 종료.\n')
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print('[warn] 프레임 읽기 실패')
                time.sleep(0.05)
                continue

            frame_count += 1
            result = detector.detect(frame)

            # rising edge: 이전엔 정지 아님 -> 이번엔 정지 => 새로 검출된 순간
            if result.stop and not prev_stop:
                detect_count += 1
                kind = f'ID={result.ids}' if result.decoded else '마커같음(디코딩X)'
                print(
                    f'  >>> 정지 감지! {kind}  conf={result.confidence*100:.0f}%  '
                    f'max_px={result.max_marker_px} (#{detect_count})'
                )
                if beeper is not None:
                    beeper.beep()
            elif not result.stop and prev_stop:
                print('  <<< 마커 사라짐 (해제)')
            prev_stop = result.stop

            # 1초마다 상태 요약
            if frame_count % 30 == 0:
                fps = frame_count / (time.time() - t0)
                state = 'STOP' if result.stop else 'go  '
                print(
                    f'[{frame_count:5d}] {state} '
                    f'conf={result.confidence*100:3.0f}% detected={result.detected} '
                    f'decoded={result.decoded} max_px={result.max_marker_px} '
                    f'ids={result.ids} fps={fps:.1f}'
                )

            if args.show:
                vis = detector.draw(frame.copy())
                color = (0, 0, 255) if result.stop else (0, 200, 0)
                label = 'STOP' if result.stop else 'GO'
                cv2.putText(vis, f'{label} {result.confidence*100:.0f}% px={result.max_marker_px}',
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.imshow('aruco_camera_test', vis)
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break
    except KeyboardInterrupt:
        print('\n[run] 종료 요청.')
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()
        dt = time.time() - t0
        print(f'\n[요약] frames={frame_count} detections={detect_count} '
              f'elapsed={dt:.1f}s')


if __name__ == '__main__':
    main()
