#!/usr/bin/env python3
"""
annotate_detection.py

동영상(또는 이미지)에 detection_node와 동일한 탐지를 그려 넣어 결과 영상을 저장합니다.
헤드리스 보드용: 화면 창(imshow)을 띄우지 않고 mp4/jpg 파일로 저장합니다.

사용법:
  python3 scripts/annotate_detection.py <입력영상> [-o 출력.mp4] [--stride N] [--max M] [--width W]

예:
  python3 scripts/annotate_detection.py src/hackathon2026/test_media/IMG_7306.mov
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'hackathon2026'))

from hackathon2026.detection_node.yolo_inference import YoloInference          # noqa: E402
from hackathon2026.detection_node.aruco_detection import ArucoStopDetector      # noqa: E402

MODEL = ROOT / 'src' / 'hackathon2026' / 'models' / 'yolo' / 'best.onnx'


def build_detectors():
    yolo = YoloInference(model_path=str(MODEL), confidence_threshold=0.4, image_size=320,
                         fallback_color_detection=False)
    aruco = ArucoStopDetector(dictionary='6X6_50', min_marker_px=0)
    # class별 박스 색을 위해 ultralytics 모델을 직접 쓰는 대신, yolo.model로 예측한다.
    return yolo, aruco


def annotate_frame(frame, yolo, aruco):
    """프레임에 YOLO 박스 + ArUco 마커를 그리고, 상단에 상태 텍스트를 얹는다."""
    # YOLO: 박스를 직접 그리기 위해 모델 예측 결과를 사용
    tl = 'unknown'
    if yolo.model is not None:
        out = yolo.model.predict(frame, imgsz=320, conf=0.4, verbose=False)
        if out:
            names = yolo.class_names
            for b in out[0].boxes:
                cid = int(b.cls[0]); cf = float(b.conf[0]); nm = str(names.get(cid, cid))
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                color = (0, 0, 255) if 'red' in nm else (0, 255, 0) if 'green' in nm else (255, 180, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f'{nm} {cf:.2f}', (x1, max(14, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                if 'red' in nm:
                    tl = 'red'
                elif 'green' in nm and tl != 'red':
                    tl = 'green'

    # ArUco: 마커 그리기 + 정지 판단
    ar = aruco.detect(frame)
    aruco.draw(frame)

    # 상단 상태 배너
    banner = f'traffic_light={tl}   aruco_stop={ar.stop}(ids={ar.ids})'
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(frame, banner, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('-o', '--output', default=None)
    ap.add_argument('--stride', type=int, default=2, help='N프레임마다 1장 처리(속도)')
    ap.add_argument('--max', type=int, default=200, help='최대 처리 프레임 수')
    ap.add_argument('--width', type=int, default=640, help='처리 해상도 폭(다운스케일)')
    ap.add_argument('--fps', type=float, default=10.0, help='출력 영상 fps')
    args = ap.parse_args()

    inp = Path(args.input)
    out = Path(args.output) if args.output else inp.with_name(inp.stem + '_annotated.mp4')

    yolo, aruco = build_detectors()

    cap = cv2.VideoCapture(str(inp))
    if not cap.isOpened():
        print(f'ERROR: cannot open {inp}')
        return

    writer = None
    i = 0
    written = 0
    while written < args.max:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.stride == 0:
            h, w = frame.shape[:2]
            if w > args.width:
                frame = cv2.resize(frame, (args.width, int(h * args.width / w)))
            frame = annotate_frame(frame, yolo, aruco)
            if writer is None:
                fh, fw = frame.shape[:2]
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'),
                                         args.fps, (fw, fh))
            writer.write(frame)
            written += 1
            if written % 20 == 0:
                print(f'  ...{written} frames', flush=True)
        i += 1
    cap.release()
    if writer is not None:
        writer.release()
    print(f'DONE: {written} frames -> {out}')


if __name__ == '__main__':
    main()
