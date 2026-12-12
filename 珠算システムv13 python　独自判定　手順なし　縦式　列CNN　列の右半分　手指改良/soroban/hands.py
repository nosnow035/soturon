"""Hand landmarks with MediaPipe -> one (21, 2) array per hand, normalised image coordinates, origin
top-left, y down (the same as abacus_lib.parse_hands gave in TouchDesigner after Flip Horizontally).

v10 (2026-12-10): the hand tracking of pythonハンドトラック\\hand.py
  - MediaPipe Tasks HandLandmarker in VIDEO mode (models\\hand_landmarker.task, kept in the folder:
    no download at run time).  The model is handed over as bytes, so the folder may have Japanese
    characters in its path.
  - confidences 0.7 (detection) / 0.5 (presence) / 0.5 (tracking) instead of 0.2: unsure detections
    (beads, shadows) are dropped.
  - a moving average of the last Smooth frames per hand (left / right), thrown away when the wrist
    jumps more than one palm, when the hand was lost for more than Maxgap frames, or when two hands
    get the same label.
config.json hands.Api = "solutions" brings back the v9 way (mp.solutions.hands); Smooth 1 = no smoothing."""
import collections
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Smoother:
    """Moving average per hand label (hand.py LandmarkSmoother, image coordinates only)."""

    def __init__(self, size, max_gap, reset_ratio):
        self.size = max(1, int(size))
        self.max_gap = int(max_gap)
        self.reset_ratio = float(reset_ratio)
        self.history = {}        # label -> deque of (21, 2)
        self.last = {}           # label -> frame number
        self.n = 0

    def update(self, hands, w, h):
        """hands: list of (label, (21, 2) array).  Returns the smoothed arrays."""
        self.n += 1
        if self.size <= 1:
            return [pts for _, pts in hands]
        labels = [lab for lab, _ in hands]
        scale = np.array([w, h], dtype=np.float64)
        out = []
        for lab, pts in hands:
            if lab is None or labels.count(lab) > 1:      # two hands with one label: do not mix them
                self.history.pop(lab, None)
                self.last.pop(lab, None)
                out.append(pts)
                continue
            dq = self.history.setdefault(lab, collections.deque(maxlen=self.size))
            if lab in self.last and self.n - self.last[lab] > self.max_gap:
                dq.clear()
            if dq:
                jump = float(np.linalg.norm((pts[0] - dq[-1][0]) * scale))
                palm = float(np.linalg.norm((pts[9] - pts[0]) * scale))
                if jump > self.reset_ratio * palm:        # another hand, or the label swapped
                    dq.clear()
            dq.append(pts)
            self.last[lab] = self.n
            out.append(np.mean(dq, axis=0))
        return out


class Hands:
    def __init__(self, cfg):
        import mediapipe as mp                   # imported here: it is slow to load and prints a lot
        where = os.path.dirname(mp.__file__)
        if not where.isascii():
            raise SystemExit('MediaPipe is installed under a path with non-ASCII characters:\n  %s\n'
                             'It cannot load its hand model from there.  Start with run.bat (it puts the Python '
                             'environment in %%LOCALAPPDATA%%\\soroban_coach_v3\\venv).' % where)
        self._mpmod = mp
        h = cfg['hands']
        self.api = str(h.get('Api', 'tasks')).lower()
        self._smooth = _Smoother(h.get('Smooth', 3), h.get('Maxgap', 6), h.get('Resetratio', 1.0))
        if self.api == 'solutions':
            self._mp = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=int(h['Maxhands']),
                model_complexity=int(h['Modelcomplexity']),
                min_detection_confidence=float(h['Detectconf']),
                min_tracking_confidence=float(h['Trackconf']))
            return
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        model = h.get('Model', 'models/hand_landmarker.task')
        if not os.path.isabs(model):
            model = os.path.join(HERE, model)
        if not os.path.exists(model):
            raise SystemExit('The hand model is missing: %s\n'
                             'Put hand_landmarker.task there, or set hands.Api to "solutions" in config.json.' % model)
        with open(model, 'rb') as f:
            buf = f.read()                       # bytes, not a path: the path may have Japanese characters
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=buf),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=int(h['Maxhands']),
            min_hand_detection_confidence=float(h['Detectconf']),
            min_hand_presence_confidence=float(h.get('Presenceconf', 0.5)),
            min_tracking_confidence=float(h['Trackconf']))
        self._mp = mp_vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = -1

    def find(self, bgr):
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        hgt, wid = rgb.shape[:2]
        found = []                               # (label, (21, 2))
        if self.api == 'solutions':
            rgb.flags.writeable = False
            res = self._mp.process(rgb)
            lms = res.multi_hand_landmarks or []
            hds = res.multi_handedness or []
            for i, lm in enumerate(lms):
                lab = hds[i].classification[0].label if i < len(hds) else None
                found.append((lab, np.array([[p.x, p.y] for p in lm.landmark], dtype=np.float64)))
        else:
            ts = int((time.monotonic() - self._t0) * 1000)
            if ts <= self._last_ts:              # VIDEO mode needs rising time stamps
                ts = self._last_ts + 1
            self._last_ts = ts
            img = self._mpmod.Image(image_format=self._mpmod.ImageFormat.SRGB, data=rgb)
            res = self._mp.detect_for_video(img, ts)
            for i, lm in enumerate(res.hand_landmarks):
                lab = res.handedness[i][0].category_name if i < len(res.handedness) and res.handedness[i] else None
                found.append((lab, np.array([[p.x, p.y] for p in lm], dtype=np.float64)))
        return self._smooth.update(found, wid, hgt)

    def close(self):
        self._mp.close()
