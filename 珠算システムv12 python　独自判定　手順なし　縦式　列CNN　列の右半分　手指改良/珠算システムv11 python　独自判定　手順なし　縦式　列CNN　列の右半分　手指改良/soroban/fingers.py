"""Finger marks (珠算システムv3 DAT abacus_coach/finger_marks): a small round badge with a hand at the tail of
every arrow, and the finger legend under the camera.
  orange ring, thumb up        親指             - 一珠を入れる
  blue ring, index finger down 人差し指の腹     - 一珠を払う, 五珠を入れる
  white ring, nail side        人差し指の爪の方 - 五珠を払う
珠算システムv5 (2026-12-01): only the drawn pictures (v4: Fingerstyle draw) and the nail / pad guide (v4:
Nailguide on) - the emoji and photo pictures and the sweep cards are not in assets/ any more."""
import cv2
import numpy as np

from . import path

FILES = {'thumb': 'finger_draw_thumb.png', 'index_down': 'finger_draw_index_down.png',
         'index_nail': 'finger_draw_index_nail.png'}
# The legend under the camera (v7, 2026-12-03): made from the three finger pictures and drawn text, not one
# ready-made picture (finger_draw_legend_guide.png is gone) - sharp text that can be changed here.
LEGEND = [('thumb', 'おやゆびで入れる'), ('index_down', 'ひとさしゆびのはらでさげる'), ('index_nail', 'ひとさしゆびのつめであげる')]
LEGEND_ROW = 54                  # 2026-12-06 (the user: 「行を変えたり…一つづつ」): one finger a line
LEGEND_SIZE = (580, LEGEND_ROW * len(LEGEND))   # w, h: the place under the camera panel (render.py lay_f)
LEGEND_RGB = (235.0, 238.0, 242.0)
KEY = {('earth', 'in'): 'thumb', ('earth', 'out'): 'index_down',
       ('heaven', 'in'): 'index_down', ('heaven', 'out'): 'index_nail'}
SCALE = 1.6                      # the drawings are finer than the old emoji glyphs: shown 1.3 x as big


class Fingers:
    def __init__(self, cfg=None):
        self._cache = {}

    def picture(self, name):
        """The picture as premultiplied RGBA float32 (read once), or None when it is missing.
        'legend': the finger legend, made by legend()."""
        if name == 'legend':
            return self.legend()
        key = ('file', name)
        if key not in self._cache:
            img = None
            try:
                img = cv2.imdecode(np.fromfile(path('assets', FILES[name]), np.uint8), cv2.IMREAD_UNCHANGED)
            except Exception:
                img = None
            if img is not None and img.ndim == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA).astype(np.float32)
                img[:, :, :3] *= img[:, :, 3:4] / 255.0
            else:
                img = None
            self._cache[key] = img
        return self._cache[key]

    def _patch(self, name, size, flip):
        key = (name, int(size), bool(flip))
        if key not in self._cache:
            img = self.picture(name)
            p = None
            if img is not None:
                p = cv2.resize(img, (int(size), int(size)), interpolation=cv2.INTER_AREA)
                if flip:
                    p = p[::-1, ::-1]
                p = np.ascontiguousarray(p)
            self._cache[key] = p
        return self._cache[key]

    def paste(self, canvas, name, cx, cy, size, flip=False):
        """Alpha-over the mark, centred at (cx, cy), on a uint8 RGBA canvas (y down)."""
        size = int(round(size * SCALE))
        p = self._patch(name, size, flip)
        if p is None:
            return False
        h, w = canvas.shape[:2]
        x0, y0 = int(round(cx - size / 2.0)), int(round(cy - size / 2.0))
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + size), min(h, y0 + size)
        if xb <= xa or yb <= ya:
            return False
        s = p[ya - y0:yb - y0, xa - x0:xb - x0]
        d = canvas[ya:yb, xa:xb].astype(np.float32)
        a = s[:, :, 3:4] / 255.0
        out = np.empty_like(d)
        out[:, :, :3] = s[:, :, :3] + d[:, :, :3] * (1.0 - a)
        out[:, :, 3] = np.maximum(d[:, :, 3], s[:, :, 3])
        canvas[ya:yb, xa:xb] = np.clip(out, 0, 255).astype(np.uint8)
        return True

    def mark(self, canvas, part, direction, cx, cy, size, flip=False):
        return self.paste(canvas, KEY[(part, direction)], cx, cy, size, flip)

    def legend(self):
        """The finger legend: each finger picture with its words, one finger a line (2026-12-06; side by side
        before), as premultiplied RGBA float32 of LEGEND_SIZE (made once).  The text gets smaller if it would
        not fit."""
        key = ('legend',)
        if key in self._cache:
            return self._cache[key]
        from . import text
        W, H = LEGEND_SIZE
        icon, gap_in = LEGEND_ROW - 4, 10
        for pt in (18.0, 17.0, 16.0, 15.0, 14.0, 12.0, 10.0):
            words = [text.patch(s, pt, LEGEND_RGB) for _, s in LEGEND]
            if max(icon + gap_in + w.shape[1] for w in words) <= W:
                break
        out = np.zeros((H, W, 4), np.float32)
        for i, ((name, _), w) in enumerate(zip(LEGEND, words)):
            y = i * LEGEND_ROW
            p = self.picture(name)
            if p is not None:
                p = cv2.resize(p, (icon, icon), interpolation=cv2.INTER_AREA)
                _over(out, p, 0, y + (LEGEND_ROW - icon) // 2)
            _over(out, w, icon + gap_in, y + (LEGEND_ROW - w.shape[0]) // 2)
        self._cache[key] = out
        return out


def _over(dst, src, x, y):
    """Premultiplied src over premultiplied dst (both float32 RGBA 0..255), clipped to dst."""
    H, W = dst.shape[:2]
    h, w = min(src.shape[0], H - y), min(src.shape[1], W - x)
    if h <= 0 or w <= 0:
        return
    s = src[:h, :w]
    a = s[:, :, 3:4] / 255.0
    dst[y:y + h, x:x + w] = s + dst[y:y + h, x:x + w] * (1.0 - a)
