"""色のお手本で盤面を読む（CNN を使わない読み取り、2026-12-05）.

The idea, in short (the user's plan, 「[c] 較正時の 0 の盤面を見本として記憶・比較する」):

  1. Each column is cut into 7 slots, as for the CNN before: 2 in the heaven deck (top -> beam) and
     5 in the earth deck (beam -> bottom).  Every slot shows either a bead or the bare rod (the gap).
  2. [c], with every column at 0: which slots show a bead and which the rod is known for certain
     (heaven: bead at the top, rod next to the beam; earth: rod next to the beam, 4 beads below).
     The colour of each slot is measured, and for every column and deck the colour of 'a bead' and of
     'the gap' is kept as the お手本 (models/board_geometry_<n>.json, key 'colors').
  3. While coaching, each slot's colour is compared with the column's two お手本: the nearer one
     decides.  In a deck there is exactly one gap, so the slot most like the gap is the gap, and the
     digit follows from where it is (as with the CNN).

What is measured (tried on the 150 labelled 7-digit boards of 珠算_操作完了検知/dataset, 2026-11-18):
  - the colour only, Lab a (red-green) and b (yellow-blue), not the brightness L: a gap is dark in the
    shadow under the frame and white in front of the background, while a bead is always brown.  With
    L in, 5 of 441 boards were misread; with the colour only, none (and none of 900 when the お手本
    came from another session).
  - two strips beside the rod, 0.10 to 0.40 of the column width left and right of it, the middle
    60 % of the slot's height: the rod itself is brown like a bead, so it is left out.

  p_rod = (d_bead - d_gap) / (d_bead + d_gap) mapped to 0..1:  1 = exactly the gap's colour,
  0 = exactly the bead's.  conf = in each deck, the gap's p_rod minus the next slot's (the smaller of
  the two decks): the same meaning as the CNN's confidence, so the coach's thresholds (0.5) stay.

[c] also fits the layout (where the slots are) to the markers as stuck now, without the CNN: the
deck rows are moved a little until the bead slots and the gap slots of the 0 board are the most
different in colour (separation(): the distance between the two mean colours over the spread inside
each group, as in Fisher's discriminant); the columns are put where the beads are symmetric left and
right (rod_centres(); the colour search alone left them up to 14 px off sideways on the real board).

Nothing here is trained; the only stored data are the colours of the 0 board.  When the light or the
abacus changes, [c] again (board at 0, hands away) learns the new colours.
"""
import json
import os

import cv2
import numpy as np

from .slot_reader import per_digit_path, scaled_layout, slot_rows

INNER = 0.60           # the middle 60 % of a slot's height is measured (away from the next bead's edge) ...
STRIP = (0.10, 0.40)   # ... in two strips left and right of the rod, 0.10 - 0.40 pitch from it
MIN_SEPARATION = 2.0   # [c]: below this the bead and rod colours are not told apart well enough
DISAGREE_CONF = 0.2    # as the CNN reader: conf capped when the rule-based reader reads otherwise
_cache = {}


# ---- the layout (where the slots are), without loading any network ------------------------------
def load_geometry(geom_path):
    """The fixed layout file (models/board_geometry.json), cached until it changes."""
    stamp = os.path.getmtime(geom_path)
    c = _cache.get('fixed')
    if not (c and c['path'] == geom_path and c['stamp'] == stamp):
        with open(geom_path, encoding='utf-8') as f:
            c = {'path': geom_path, 'stamp': stamp, 'geom': json.load(f)}
        _cache['fixed'] = c
    return c['geom']


def geometry_for(n, geom_path):
    """The layout for n columns: models/board_geometry_<n>.json (made by [c]) when it exists, else the
    fixed one when it is for n columns, else the fixed one carried over to n columns."""
    path = per_digit_path(geom_path, n)
    if os.path.exists(path):
        stamp = os.path.getmtime(path)
        c = _cache.get(('geom', n))
        if not (c and c['stamp'] == stamp and c['path'] == path):
            with open(path, encoding='utf-8') as f:
                c = {'stamp': stamp, 'path': path, 'geom': json.load(f)}
            _cache[('geom', n)] = c
        return c['geom']
    fixed = load_geometry(geom_path)
    return fixed if len(fixed['xs']) == n else scaled_layout(fixed, n)


# ---- the colour of every slot -----------------------------------------------------------------
def slot_colors(board, geom):
    """The mean colour (Lab a, b; not the brightness L) beside the rod in every slot -> (n, 7, 2) float."""
    lab = cv2.cvtColor(cv2.GaussianBlur(board, (5, 5), 0), cv2.COLOR_BGR2LAB)
    ab = lab[:, :, 1:].astype(np.float32) - 128.0
    pitch = float(geom['pitch'])
    near, far = STRIP
    out = []
    for x in geom['xs']:
        sides = [(int(round(x - far * pitch)), int(round(x - near * pitch))),
                 (int(round(x + near * pitch)), int(round(x + far * pitch)))]
        col = []
        for y0, y1 in slot_rows(geom['rows']):
            m = (y1 - y0) * (1.0 - INNER) / 2.0
            ya, yb = int(round(y0 + m)), int(round(y1 - m))
            px = np.concatenate([_pixels(ab, xa, xb, ya, yb) for xa, xb in sides])
            col.append(px.mean(axis=0) if len(px) else np.zeros(2, np.float32))
        out.append(col)
    return np.array(out, np.float32)


def _pixels(img, x0, x1, y0, y1):
    """The pixels of img[y0:y1, x0:x1] that are inside the picture, as rows of colours."""
    h, w = img.shape[:2]
    x0, x1, y0, y1 = max(0, x0), min(w, x1), max(0, y0), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, img.shape[2]), img.dtype)
    return img[y0:y1, x0:x1].reshape(-1, img.shape[2])


def rod_slots(digits):
    """True where the slot shows the rod (the gap) for these digits: (n, 7) bool."""
    t = np.zeros((len(digits), 7), bool)
    for c, d in enumerate(digits):
        t[c, 0 if d >= 5 else 1] = True          # heaven: gap at the top = the 5 bead is down
        t[c, 2 + d % 5] = True                   # earth: the gap after d % 5 beads pushed up
    return t


DECKS = (slice(0, 2), slice(2, 7))              # heaven slots 0-1, earth slots 2-6


def learn(colors, digits):
    """The お手本 from a board showing known digits (at [c]: all 0): for every column and deck, the
    colour of the gap slot and the mean colour of its bead slots.  -> {'rod': n x 2 x 2, 'bead': ...}."""
    rod = rod_slots(digits)
    out = {'rod': [], 'bead': []}
    for c in range(len(digits)):
        r, b = [], []
        for deck in DECKS:
            cc, rr = colors[c, deck], rod[c, deck]
            r.append(cc[rr].mean(axis=0).round(1).tolist())
            b.append(cc[~rr].mean(axis=0).round(1).tolist())
        out['rod'].append(r)
        out['bead'].append(b)
    return out


def separation(colors, digits):
    """How clearly the bead slots and the rod slots differ in colour (higher = clearer): the distance
    between the two groups' mean colours over the spread inside the groups."""
    rod = rod_slots(digits)
    a, b = colors[rod], colors[~rod]
    spread = np.sqrt(a.var(axis=0).sum() + b.var(axis=0).sum()) + 1.0
    return float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)) / spread)


def rod_likeness(colors, templates):
    """p_rod for every slot: 1 = the colour of the gap's お手本, 0 = the colour of the bead's."""
    rod = np.asarray(templates['rod'], np.float32)          # (n, 2 decks, 2 colours)
    bead = np.asarray(templates['bead'], np.float32)
    deck = np.array([0, 0, 1, 1, 1, 1, 1])
    d_rod = np.linalg.norm(colors - rod[:, deck], axis=2)    # (n, 7)
    d_bead = np.linalg.norm(colors - bead[:, deck], axis=2)
    return 0.5 + 0.5 * (d_bead - d_rod) / (d_bead + d_rod + 1e-6)


def digits_from(p):
    """The digit of every column from p_rod (one gap per deck) and its confidence."""
    digits, conf = [], []
    for c in range(p.shape[0]):
        hv, ea = p[c, :2], p[c, 2:]
        digits.append(5 * (1 if int(np.argmax(hv)) == 0 else 0) + int(np.argmax(ea)))
        hs, es = np.sort(hv)[::-1], np.sort(ea)[::-1]
        conf.append(round(float(min(hs[0] - hs[1], es[0] - es[1])), 2))
    return digits, conf


# ---- reading (detector.read_board) --------------------------------------------------------------
def read(board, n, rule, geom_path):
    """board: rectified BGR (120*n x 480); rule: bead_reader.read() of the same board.
    -> the keys the CNN reader gave (digits, value, conf, xs, pitch, rows, ...; reader 'color'), or None
    when there is no お手本 for n columns
    (not calibrated with this version: press [c])."""
    geom = geometry_for(n, geom_path)
    templates = geom.get('colors')
    if not templates or len(templates.get('rod', [])) != n:
        return None
    colors = slot_colors(board, geom)
    p = rod_likeness(colors, templates)
    digits, conf = digits_from(p)
    value = ''.join(str(d) for d in digits)
    rule_value = rule.get('value') if rule else None
    agree = rule_value == value
    conf_raw = list(conf)
    if not agree:
        conf = [min(c, DISAGREE_CONF) for c in conf]
    return {'digits': digits, 'value': value, 'conf': conf, 'xs': [float(v) for v in geom['xs']],
            'pitch': float(geom['pitch']), 'rows': tuple(float(v) for v in geom['rows']), 'reader': 'color',
            'rule_value': rule_value, 'agree': agree, 'columns_from': 'calibrated', 'p_rod': p,
            'conf_raw': conf_raw}


# ---- [c]: the layout and the お手本 from a board at 0 --------------------------------------------
def _rows_moved(rows, dy, s):
    top, bt, bb, bot = rows
    c = (bt + bb) / 2.0
    return [c + (v - c) * s + dy for v in (top, bt, bb, bot)]


def rod_centres(board, geom, digits, reach=0.25):
    """Where each rod is, from the beads (2026-12-05: the colour search left the columns up to 14 px off
    sideways - a bead is wide, so a few px hardly change the colour beside the rod).  A bead is
    symmetric about its rod: across the bead slots of the known digits, the colourfulness (Lab chroma)
    is taken along x, and the rod is where the left and right sides mirror each other best, within
    reach x pitch of the column now.  The rods are equally spaced, so a straight line through the
    centres gives xs and pitch.  -> (xs, pitch)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(board, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
    h, w = chroma.shape
    pitch = float(geom['pitch'])
    gap = rod_slots(digits)
    rows = slot_rows(geom['rows'])
    half = int(round(0.55 * pitch))                         # how far each side is compared
    found = []
    for c, x in enumerate(geom['xs']):
        ys = []
        for j, (y0, y1) in enumerate(rows):
            if not gap[c, j]:
                m = (y1 - y0) * (1.0 - INNER) / 2.0
                ys.extend(range(max(0, int(round(y0 + m))), min(h, int(round(y1 - m)))))
        if not ys:
            continue
        prof = chroma[ys].mean(axis=0)                      # colourfulness across the whole board width
        best = None
        for u in np.arange(x - reach * pitch, x + reach * pitch + 0.25, 0.5):
            k = np.arange(1, half + 1)
            left, right = u - k, u + k
            ok = (left >= 0) & (right <= w - 1)
            if ok.sum() < half // 2:
                continue
            a = np.interp(left[ok], np.arange(w), prof)
            b = np.interp(right[ok], np.arange(w), prof)
            sc = float(np.mean(np.abs(a - b)))
            if best is None or sc < best[0]:
                best = (sc, u)
        if best is not None:
            found.append((c, best[1]))
    if len(found) < 2:
        return [float(v) for v in geom['xs']], pitch
    cs, us = np.array(found).T
    slope, icpt = np.polyfit(cs, us, 1)
    return [float(icpt + slope * c) for c in range(len(geom['xs']))], float(slope)


def calibrate(board, start, digits):
    """Move the deck rows (a small grid search around `start`) to where the bead and gap slots of the
    known digits differ most in colour, put the columns on the rods (rod_centres: the beads' symmetry),
    then take the お手本 there.
    -> (geometry with 'colors', separation before, separation after)."""
    n = len(digits)
    g = {'xs': [float(v) for v in start['xs']], 'pitch': float(start['pitch']),
         'rows': [float(v) for v in start['rows']]}

    def score(geom):
        return separation(slot_colors(board, geom), digits)
    before = best = score(g)

    def search(dys, ss, make):
        nonlocal g, best
        for d in dys:
            for s in ss:
                cand = make(d, s)
                sc = score(cand)
                if sc > best + 1e-6:
                    best, g = sc, cand

    def try_rows(dys, ss):
        base = list(g['rows'])
        search(dys, ss, lambda d, s: dict(g, rows=_rows_moved(base, d, s)))

    def fit_cols():
        nonlocal g, best
        xs, p = rod_centres(board, g, digits)
        g = dict(g, xs=xs, pitch=p)
        best = score(g)

    try_rows(range(-24, 25, 4), (0.92, 0.96, 1.0, 1.04, 1.08))    # the rows: by the colours
    fit_cols()                                                   # the columns: by the beads' symmetry
    try_rows(range(-4, 5, 2), (0.98, 1.0, 1.02))
    fit_cols()
    colors = slot_colors(board, g)
    out = {'xs': [round(v, 1) for v in g['xs']], 'pitch': round(g['pitch'], 2),
           'rows': [round(v, 1) for v in g['rows']], 'calibrated': True, 'method': 'color',
           'digits_shown': ''.join(str(d) for d in digits), 'n': n,
           'separation_before': round(before, 2), 'separation_after': round(best, 2),
           'colors': learn(colors, digits)}
    return out, before, best
