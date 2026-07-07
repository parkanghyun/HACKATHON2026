"""
beeper.py

마커 검출 시 "삐-" 소리를 내는 재사용 모듈.
- aruco_camera_test.py(단독 스크립트)와 yolo_node.py(ROS) 양쪽에서 import해서 사용.
- 우선순위: aplay(생성한 wav) -> 터미널 벨('\\a').
- 재생은 백그라운드 스레드에서 하므로 호출부(프레임 처리/콜백)를 막지 않는다.
- 중복 재생 방지: 이미 재생 중이면 새 재생을 건너뛴다.
- min_interval: 최소 재생 간격(초). 너무 자주 울리지 않게 rate limit.
"""

import os
import subprocess
import sys
import threading
import time
import wave

import numpy as np


class Beeper:
    def __init__(self, freq=1200.0, duration=0.15, volume=0.5, min_interval=0.7):
        self._lock = threading.Lock()
        self._playing = False
        self._last_time = 0.0
        self.min_interval = float(min_interval)
        self._wav_path = None
        self._has_aplay = self._which('aplay')
        if self._has_aplay:
            self._wav_path = self._make_wav(freq, duration, volume)

    @staticmethod
    def _which(cmd):
        for p in os.environ.get('PATH', '').split(os.pathsep):
            if os.path.isfile(os.path.join(p, cmd)):
                return True
        return False

    def _make_wav(self, freq, duration, volume):
        rate = 16000
        n = int(rate * duration)
        path = os.path.join('/tmp', 'aruco_beep.wav')
        try:
            t = np.arange(n) / rate
            wave_data = (np.sin(2 * np.pi * freq * t) * volume * 32767).astype('<i2')
            with wave.open(path, 'w') as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(wave_data.tobytes())
            return path
        except Exception:
            return None

    def _play_blocking(self):
        try:
            if self._has_aplay and self._wav_path:
                subprocess.run(
                    ['aplay', '-q', self._wav_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                )
            else:
                sys.stdout.write('\a')
                sys.stdout.flush()
        except Exception:
            sys.stdout.write('\a')
            sys.stdout.flush()
        finally:
            with self._lock:
                self._playing = False

    def beep(self):
        now = time.time()
        with self._lock:
            if self._playing:
                return
            if now - self._last_time < self.min_interval:
                return
            self._playing = True
            self._last_time = now
        threading.Thread(target=self._play_blocking, daemon=True).start()
