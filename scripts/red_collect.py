#!/usr/bin/env python3
"""빨간불 파인튜닝용 데이터 수집: 카메라 원본(320x180) 프레임을 폴더에 연속 저장.

- 박스/확대 없는 '깨끗한 원본' 프레임 (차가 실제 보는 해상도 = 학습/배포 일치)
- 0.3초마다 1장, 목표 장수까지. 대는 동안 각도/거리/밝기/위치를 다양하게 바꿀 것.
- 폴더에 이미 파일이 있으면 다음 번호부터 이어서 저장(여러 번 돌려 누적 가능).
"""
import sys, time, os, glob
import cv2

DEVICE = '/dev/video1'; W, H = 320, 180
OUT = os.path.expanduser('~/HACKATHON2026/dataset/red_light')
TARGET = 150          # 이번 실행에서 모을 장수
INTERVAL = 0.3        # 저장 간격(초)
os.makedirs(OUT, exist_ok=True)

# 기존 파일 번호 이어받기
existing = glob.glob(f'{OUT}/red_*.png')
start_idx = 0
for p in existing:
    try:
        n = int(os.path.basename(p).split('_')[1].split('.')[0])
        start_idx = max(start_idx, n)
    except Exception:
        pass
start_idx += 1

cap = cv2.VideoCapture(DEVICE, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
if not cap.isOpened():
    print('[error] 카메라 못 엶'); sys.exit(1)

# 워밍업
for _ in range(5):
    cap.read()

print(f'[collect] 시작. {start_idx}번부터 {TARGET}장 저장 -> {OUT}', flush=True)
print('[collect] 빨간불을 각도/거리/밝기 바꿔가며 대세요. Ctrl+C 로 조기종료.', flush=True)

saved = 0
idx = start_idx
last = 0.0
try:
    while saved < TARGET:
        ok, f = cap.read()
        if not ok or f is None:
            continue
        now = time.time()
        if now - last < INTERVAL:
            continue
        last = now
        path = f'{OUT}/red_{idx:04d}.png'
        cv2.imwrite(path, f)          # 원본 그대로(320x180)
        saved += 1; idx += 1
        if saved % 10 == 0:
            print(f'[collect] {saved}/{TARGET} 저장 (최근: {os.path.basename(path)})', flush=True)
except KeyboardInterrupt:
    print('\n[collect] 조기 종료.')
finally:
    cap.release()
    total = len(glob.glob(f'{OUT}/red_*.png'))
    print(f'[collect] 이번 {saved}장 저장. 폴더 총 {total}장. 위치: {OUT}')
    print('done')
