"""The webcam (TouchDesigner: MediaPipe's own browser opened it; Video Source = MediaPipe Video).
Frames are read on a thread, so the main loop always gets the newest frame without waiting.
Source can also be a video file (played in a loop) or a still image, for tests without the abacus.

Camera numbers differ from PC to PC (a laptop: 0 = its own camera, 1 = the USB camera; a desktop: 0 = the
USB camera), so for a camera number (2026-12-02, どのPCでも動くように):
  - At the start, when camera.Source sends no picture for NO_PICTURE_S (it cannot be opened, or it opens but
    sends nothing - e.g. a laptop camera behind its privacy shutter), the next numbers are tried
    (Source+1 .. MAX_INDEX, then from 0) and the first one that sends pictures is used.  config camera.Autoswitch
    (default true) turns this off.  Once a camera has sent pictures it is never left on its own: if it stops
    (unplugged), the same camera is opened again - a session must not go on with another camera's picture.
  - switch() ([v] in main.py) moves to the next camera that sends pictures.
  - pop_events() tells main.py which camera is used after a search, to show it and save it in config.json.
A camera is opened on the thread (with a time limit: MSMF may take very long on a number with no camera),
so the window keeps working while cameras are tried; `busy` and `error` say what is going on."""
import os
import threading
import time

import cv2
import numpy as np

BACKENDS = {'dshow': cv2.CAP_DSHOW, 'msmf': cv2.CAP_MSMF, 'any': cv2.CAP_ANY}
IMAGE_EXT = ('.png', '.jpg', '.jpeg', '.bmp')
NO_PICTURE_S = 3.0          # a camera that sends no picture this long after it is opened is passed over
OPEN_TIMEOUT_S = 6.0        # opening a camera number takes at most this long (else: no camera there)
MAX_INDEX = 3               # camera numbers that are tried: 0 .. MAX_INDEX
RETRY_S = 3.0               # after a round of numbers without a picture, wait this long and start again


try:
    _LOG_LEVEL = cv2.getLogLevel()          # 3 = WARNING (OpenCV's numbers: 2 = ERROR)
except Exception:                           # noqa: BLE001
    _LOG_LEVEL = 3


def _quiet(on):
    """While a camera is tried, OpenCV prints a warning for every frame it cannot get and for every number
    without a camera: keep them out of the console (errors still show)."""
    try:
        cv2.setLogLevel(min(_LOG_LEVEL, 2) if on else _LOG_LEVEL)
    except Exception:                       # noqa: BLE001
        pass


class Camera:
    def __init__(self, cfg):
        c = cfg['camera']
        self.cfg = c
        self.size = (int(c['Width']), int(c['Height']))
        self.mirror = bool(c.get('Mirror', False))
        self.frame, self.stamp, self.count = None, 0.0, 0
        self.error = ''
        self.busy = False                        # a camera is being opened / tried (no picture to show)
        self.index = None                        # the camera number in use (None: a file)
        self.autoswitch = bool(c.get('Autoswitch', True))
        self._lock = threading.Lock()
        self._stop = False
        self._still = None
        self._events = []
        self._want_switch = False
        self.cap = None
        self.loop = False
        src = c['Source']
        if isinstance(src, str) and not src.isdigit():
            from . import path
            p = path(src)
            if p.lower().endswith(IMAGE_EXT):
                img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    self.error = 'image not found: %s' % p
                else:
                    self._still = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
            else:
                self.cap = cv2.VideoCapture(p)
                self.loop = True
                if not self.cap.isOpened():
                    self.error = 'video not found: %s' % p
            self._thread = threading.Thread(target=self._run_file, daemon=True)
        else:
            self.index = int(src)
            self.busy = True
            self.error = 'カメラ %d を開いています…' % self.index
            self._thread = threading.Thread(target=self._run_camera, daemon=True)
        self._thread.start()

    # ---- a still image or a video file (as before) ----------------------------------------------------
    def _run_file(self):
        period = 1.0 / max(1.0, float(self.cfg.get('Fps', 30)))
        while not self._stop:
            if self._still is not None:
                self._put(self._still.copy())
                time.sleep(period)
                continue
            if self.cap is None or not self.cap.isOpened():
                time.sleep(0.2)
                continue
            ok, img = self.cap.read()
            if not ok or img is None:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)    # a video file: start again
                continue
            time.sleep(period)                              # a file plays at its frame rate, not as fast as it decodes
            self._deliver(img)

    # ---- a camera number ------------------------------------------------------------------------------
    def _open(self, index):
        backend = str(self.cfg.get('Backend', 'msmf')).lower()
        cap = cv2.VideoCapture(index, BACKENDS.get(backend, cv2.CAP_ANY))
        if cap.isOpened():
            if backend == 'dshow':                      # asked for, but the C922 stayed YUY2 (10 fps at 720p)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
            cap.set(cv2.CAP_PROP_FPS, float(self.cfg.get('Fps', 30)))
        return cap

    def _open_in_time(self, index):
        """_open on a helper thread; None when it takes longer than OPEN_TIMEOUT_S (it is released later)."""
        box = {}
        lock = threading.Lock()

        def work():
            try:
                cap = self._open(index)
            except Exception:                           # noqa: BLE001 - any failure means "no camera here"
                cap = None
            with lock:
                if box.get('late'):                     # given up on: do not keep the camera open
                    if cap is not None:
                        cap.release()
                else:
                    box['cap'] = cap

        threading.Thread(target=work, daemon=True).start()
        deadline = time.time() + OPEN_TIMEOUT_S
        while time.time() < deadline and not self._stop:
            with lock:
                if 'cap' in box:
                    return box['cap']
            time.sleep(0.05)
        with lock:
            if 'cap' in box:
                return box['cap']
            box['late'] = True
        return None

    def _next(self, index, tried):
        nums = list(range(MAX_INDEX + 1))
        if index not in nums:
            nums.append(index)
        k = nums.index(index)
        for n in nums[k + 1:] + nums[:k]:
            if n not in tried:
                return n
        return None

    def _run_camera(self):
        idx = first = self.index
        tried = []                                  # numbers without a picture in this search
        manual = False                              # this search was asked for with switch()
        ever = False                                # a camera has sent pictures in this run
        while not self._stop:
            self.busy = True
            _quiet(True)
            cap = self._open_in_time(idx)
            why = 'を開けません'
            if cap is not None and cap.isOpened():
                self.cap = cap
                why = self._stream(cap, idx, tried, manual)
                self.cap = None
                cap.release()
                if why == 'stop':
                    break
                if why == 'picture':                # it sent pictures, then switch() or a lost camera
                    ever = True
                    tried = []
                    manual = False
                    first = idx                     # the camera that worked is where a failed search ends
                    if self._want_switch:
                        self._want_switch = False
                        manual = True
                        tried = [idx]
                        nxt = self._next(idx, tried)
                        if nxt is None:
                            continue                # only one number to try: open it again
                        self.error = 'カメラ %d に切り替えています…' % nxt
                        idx = nxt
                    else:
                        self.error = 'カメラ %d から映像が来なくなりました。つなぎ直しています…' % idx
                        time.sleep(1.0)
                    continue
                why = 'が映りません'
            elif cap is not None:
                cap.release()
            tried.append(idx)
            nxt = self._next(idx, tried) if (manual or (self.autoswitch and not ever)) else None
            if nxt is None:
                if len(tried) > 1:
                    self.error = ('どのカメラも映りません（カメラ %s を試しました）。カメラがつながっているか、'
                                  'ほかのアプリ（TouchDesigner、Zoom など）が使っていないか確かめてください'
                                  % '・'.join(map(str, tried)))
                else:
                    self.error = ('カメラ %d %s。カメラがつながっているか、ほかのアプリが使っていないか確かめてください'
                                  % (idx, why))
                time.sleep(RETRY_S)
                tried = []
                idx = first
                continue
            self.error = 'カメラ %d %s。カメラ %d を試しています…' % (idx, why, nxt)
            idx = nxt
        _quiet(False)

    def _stream(self, cap, idx, tried, manual):
        """Read from an opened camera.  -> 'picture' (it sent pictures, then switch() was asked or it stopped
        sending), 'none' (nothing within NO_PICTURE_S), 'stop'."""
        opened = time.time()
        last = None
        while not self._stop:
            if last is not None and self._want_switch:
                return 'picture'
            ok, img = cap.read()
            now = time.time()
            if ok and img is not None:
                if last is None:                    # the first picture from this camera
                    _quiet(False)
                    self.index = idx
                    self.busy = False
                    self.error = ''
                    if tried or manual:
                        if manual:
                            text = 'カメラ %d に切り替えました' % idx
                        else:
                            text = 'カメラ %s が映らないので、カメラ %d を使います' % ('・'.join(map(str, tried)), idx)
                        with self._lock:
                            self._events.append({'index': idx, 'manual': manual, 'skipped': list(tried), 'text': text})
                last = now
                self._deliver(img)
                continue
            if last is None and now - opened >= NO_PICTURE_S:
                return 'none'
            if last is not None and now - last >= NO_PICTURE_S:
                return 'picture'
            if last is None and self._want_switch:  # [v] while a camera is still being tried: go on
                self._want_switch = False
            time.sleep(0.05)
        return 'stop'

    # ---- for main.py -------------------------------------------------------------------------------------
    def switch(self):
        """Move to the next camera number that sends pictures ([v]).  False for a file."""
        if self.index is None:
            return False
        self._want_switch = True
        return True

    def pop_events(self):
        """[{'index', 'manual', 'skipped', 'text'}] since the last call: a camera chosen after a search."""
        with self._lock:
            ev, self._events = self._events, []
        return ev

    def _deliver(self, img):
        if (img.shape[1], img.shape[0]) != self.size:
            img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        if self.mirror:
            img = cv2.flip(img, 1)
        self._put(img)

    def _put(self, img):
        with self._lock:
            self.frame, self.stamp = img, time.time()
            self.count += 1

    def read(self):
        """(newest frame BGR uint8 1280x720 or None, its number)."""
        with self._lock:
            return self.frame, self.count

    def close(self):
        self._stop = True
        self._thread.join(timeout=1.0)
        cap = self.cap
        if cap is not None:
            cap.release()
