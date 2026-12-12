"""The 1280 x 720 screen of the AR coach, laid out as in 珠算システムv3 (Over TOPs lay1 .. lay9):

  (20, 10)   the problem line (t_head), the digits being worked with in red (Red Digit)
  (20, 72)   the drawn abacus 640 x 470 (Script TOP 'schema' + the labels of 'schema_text')
  (680, 72)  the camera 580 x 316, cropped to the abacus, with the AR layer (Script TOP 'ar')
  (680, 392) the finger legend (Script TOP 'fingers'), the colour legend below it (t_moves); v10: after a
             親指・人差し指 judgement the line of the finger to use is framed (green: right, orange: wrong)
             and the words go in the note's line (20, 668) - or under the title when the note is in use
  (20, 554)  the step's title (t_title), under it one line (t_how) and a note (t_sub)
  (24, 552)  縦式 (2026-12-04): 入門's 1 桁 + 1 桁 written vertically; the title moves right of it
  (20, 72)   入門の拡大 (2026-12-05): only the right 4 columns of the drawn abacus, the 縦式 big left of them
             (inside the drawn abacus's panel), the title back at the left
  all over: the 正解 stamp (Script TOP 'stamp')

The drawing code is the Script TOPs' code (schema_callbacks, ar_callbacks, fingers_callbacks,
stamp_callbacks) with the operators replaced by the coach / detector objects.  Like TouchDesigner's
Over TOP, every layer is composited as premultiplied RGBA.

珠算システムv5 (2026-12-01): drawn as v4 python　四則演算 with its settings (no yellow box round the column,
numbers on the beads, finger marks with the nail / pad guide); new: 間違い - an orange frame round the
column of the 間違い (drawn abacus and camera), the numbers of the moves that put it right in orange, the
いま digit of that column in orange."""
import os
import time

import cv2
import numpy as np

from . import abacus_lib, finger_check, text
from . import fingers as fingers_mod
from . import path
from .coach import CAM_PANEL, INTRO_LEFT, STAMP_PATH, clear_phase, done_columns
from .coach_plan import bead_boxes, digits_of, move_slots

W, H = 1280, 720
BG = (0.055, 0.065, 0.085)
HEAD_RGB = (0.95, 0.96, 0.97)
RED_RGB = (1.0, 0.22, 0.22)
HEAD_PT = 30                     # the Text TOP t_head had the default Font Size
FORMULA_PT, FORMULA_Y = 42, 2    # 2026-12-06: the problem's formula on the top line, bigger (珠算数字)
COUNT_PT = 24                    # 問題 1 / 1 at the right of it
TITLE_RGB = (1.0, 0.86, 0.3)
SUB_RGB = (0.75, 0.78, 0.82)

# schema_callbacks
PANEL = (22, 26, 32, 255)
FRAME = (58, 44, 32, 255)
ROD = (196, 186, 166, 255)
BEAM = (226, 226, 220, 255)
BEAD = (150, 104, 62, 255)
BEAD_EDGE = (92, 62, 36, 255)
IN_COL = (61, 220, 132)
OUT_COL = (255, 79, 163)
GOAL_COL = (255, 214, 64)                                # the めざす digits not reached yet
START_COL = (96, 176, 255)                               # 四則演算: where to start (blue)
WRONG_COL = (255, 140, 40)                               # v5: ちがう珠の動き (orange)
KUKU_COL = (46, 196, 110)                                # かけ算 (2026-12-06): the green frame of the 九九's answer
NG_COL = (235, 40, 40)                                   # its ✕ (a one-digit answer one column too far left)
KUKU_PT = 22                                             # the 九九's answer above the frame (珠算数字)
KUKU_WORD_PT = 28                                        # the 九九 as it is said, on the top line
DARK = (12, 14, 18)
EDGE = (12, 14, 18)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---- compositing ----------------------------------------------------------------------------------
def over(dst, src, x, y):
    """Premultiplied src (float32 RGBA, 0..255) over dst (float32 RGB or RGBA, 0..255) at (x, y)."""
    h, w = dst.shape[:2]
    sh, sw = src.shape[:2]
    xa, ya, xb, yb = max(0, x), max(0, y), min(w, x + sw), min(h, y + sh)
    if xb <= xa or yb <= ya:
        return
    s = src[ya - y:yb - y, xa - x:xb - x]
    keep = 1.0 - s[:, :, 3:4] * (1.0 / 255.0)
    region = dst[ya:yb, xa:xb]
    k = 4 if dst.shape[2] == 4 else 3
    region[:, :, :k] *= keep                                  # in place: no full-size temporaries
    region[:, :, :k] += s[:, :, :k]


def put_text(dst, s, x, y, size, rgb, box=None, gap=0, face='text'):
    if s:
        over(dst, text.patch(s, size, [c * 255.0 for c in rgb], box, gap, face), int(x), int(y))


NUM_CHARS = set(' 0123456789+−×÷=?')   # what the 珠算数字 font draws ('/' would come out as ÷: not in it)


def head_runs(head, parts):
    """The problem line (2026-12-05, the user: 「上の式も珠算数字にそろえて」) in runs [(text, red?, face)]:
    the formula before the first '　　' in the 珠算数字 (face 'num'), when it is made of digits and signs
    only; the rest (問題 1 / 1, 「1 を置く」) in Meiryo."""
    k = head.find('　　')
    end = len(head) if k < 0 else k
    if not head[:end].strip() or any(ch not in NUM_CHARS for ch in head[:end]):
        end = 0
    runs, i = [], 0
    for seg, red in (parts or [(head, False)]):
        for ch in seg:
            face = 'num' if i < end else 'text'
            if runs and runs[-1][1] == red and runs[-1][2] == face:
                runs[-1] = (runs[-1][0] + ch, red, face)
            else:
                runs.append((ch, red, face))
            i += 1
    return runs


NUM_PT = 24                      # the いま / めざす digits under the drawn abacus (珠算数字, 2026-12-05)


def put_num(canvas, s, cx, y_base, size, col):
    """The 珠算数字 s (text face 'num') on the uint8 RGBA canvas of the drawn abacus, centred on cx, its
    foot on y_base (where cv2.putText put the digits before)."""
    f = text.font(size, 'num')
    x0, y0, x1, y1 = f.getbbox(s)
    pat = text.patch(s, size, col[:3], face='num')
    x, y = int(round(cx - (x0 + x1) / 2.0)), int(y_base - y1)
    h, w = canvas.shape[:2]
    xa, ya, xb, yb = max(0, x), max(0, y), min(w, x + pat.shape[1]), min(h, y + pat.shape[0])
    if xb <= xa or yb <= ya:
        return
    region = canvas[ya:yb, xa:xb, :3].astype(np.float32)
    over(region, pat, x - xa, y - ya)
    canvas[ya:yb, xa:xb, :3] = np.clip(region, 0, 255).astype(np.uint8)


def put_fit(dst, s, x, y, size, rgb, w, h, smallest=22):
    """put_text, made smaller (down to `smallest`) when the text is wider than w (縦式: less room)."""
    while s and size > smallest and text.width(s, size) > w - 4:
        size -= 1
    put_text(dst, s, x, y, size, rgb, (max(1, int(w)), h))


HOLD_PATH = path('assets', 'hold_soroban.png')
_hold = {}


def draw_hold(region):
    """The start screen (2026-12-04, the user: 「最初の算盤の持ち方…最初のホーム画面で表示」): the picture of the
    hands holding the abacus, as it is, in place of the empty drawn abacus."""
    h, w = region.shape[:2]
    img = _hold.get((w, h))
    if img is None:
        pic = cv2.imdecode(np.fromfile(HOLD_PATH, np.uint8), cv2.IMREAD_COLOR) if os.path.exists(HOLD_PATH) else None
        if pic is None:
            return
        k = min(w / pic.shape[1], h / pic.shape[0])
        img = cv2.resize(pic, (int(pic.shape[1] * k), int(pic.shape[0] * k)), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        _hold[(w, h)] = img
    y0, x0 = (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
    region[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img


TATE_PT = 34                     # 縦式: the digits (34 pt ~ 45 px)
TATE_X, TATE_Y = 24, 552         # the top-left of the vertical formula
TATE_ROW = 48                    # from one number to the next


TATE_BIG_PT = 64                 # 入門の拡大 (2026-12-05): the 縦式 left of the drawn columns
TATE_BIG_ROW = 88


def draw_tate(dst, t, x0=TATE_X, y0=TATE_Y, pt=TATE_PT, row_h=TATE_ROW, right=None):
    """縦式 (2026-12-04): the 足し算・引き算 as on paper, digits right-aligned in columns of one width, so
    the ones are under the ones; the sign left of the 2nd number, a line under it, the digit of the 2nd
    number this step works with in red.  right: where its right edge goes (入門の拡大: next to the drawn
    abacus; x0 is then where the sign goes at the most).  -> the x of its right edge."""
    cell = max(text.width(d, pt, 'num') for d in '0123456789') + 4      # 珠算数字 (2026-12-05)
    sign_w = max(text.width(c, pt, 'num') for c in '+−')
    cols = max(len(t['a']), len(t['b']), len(t.get('ans') or ''))
    gap = max(12, int(pt * 0.4))                         # the 珠算数字 lean: their feet reach left
    if not t['b']:                                       # 入門 #0「1 を置く」(2026-12-06): the number alone,
        if right is None:                                # where the 2 rows of a 足し算 are (no sign, no line)
            right = x0 + sign_w + gap + cols * cell
        while pt > 20 and cols * cell > right - x0:      # 4321: smaller, to fit left of the drawn abacus
            pt -= 2
            cell = max(text.width(d, pt, 'num') for d in '0123456789') + 4
        y = y0 + (row_h * 2 - pt) // 2 - pt // 4
        right = (x0 + right + cols * cell) / 2.0         # 2026-12-06「もう少し左に」: in the middle of the room
        for k, d in enumerate(t['a']):
            x = right - (len(t['a']) - k) * cell + (cell - text.width(d, pt, 'num')) / 2.0
            put_text(dst, d, x, y, pt, HEAD_RGB, face='num')
        return int(right) + 4
    if right is None:
        right = x0 + sign_w + gap + cols * cell
    else:
        x0 = max(x0, right - cols * cell - gap - sign_w)
    for row, num in ((0, t['a']), (1, t['b'])):
        y = y0 + row * row_h
        for k, d in enumerate(num):
            x = right - (len(num) - k) * cell + (cell - text.width(d, pt, 'num')) / 2.0
            rgb = RED_RGB if (row == 1 and k in (t.get('red') or ())) else HEAD_RGB   # 2026-12-12: a list (a row)
            put_text(dst, d, x, y, pt, rgb, face='num')
    put_text(dst, t['sign'], x0, y0 + row_h, pt, HEAD_RGB, face='num')
    y_line = int(y0 + 2 * row_h + pt * 0.3)
    cv2.line(dst, (int(x0) - 2, y_line), (int(right) + 4, y_line), [c * 255.0 for c in HEAD_RGB],
             max(3, pt // 12), cv2.LINE_AA)
    ans = t.get('ans') or ''                             # 正解 (2026-12-07): the answer under the line
    for k, d in enumerate(ans):
        x = right - (len(ans) - k) * cell + (cell - text.width(d, pt, 'num')) / 2.0
        put_text(dst, d, x, y_line + max(8, pt // 6), pt, HEAD_RGB, face='num')
    return int(right) + 4


# ---- the drawn abacus (schema_callbacks.onCook) ---------------------------------------------------
def _hex(xc, y0, y1, half_w):
    ym = (y0 + y1) / 2.0
    hh = (y1 - y0) / 2.0 * 0.92
    return np.array([[xc - half_w, ym], [xc - half_w * 0.35, ym - hh], [xc + half_w * 0.35, ym - hh],
                     [xc + half_w, ym], [xc + half_w * 0.35, ym + hh], [xc - half_w * 0.35, ym + hh]], np.int32)


def _bead(canvas, xc, y0, y1, half_w, fill, edge, thick=2):
    pts = _hex(xc, y0, y1, half_w)
    if fill is not None:
        cv2.fillPoly(canvas, [pts], fill, cv2.LINE_AA)
    cv2.polylines(canvas, [pts], True, edge, thick, cv2.LINE_AA)
    return pts


def _blend(canvas, pts, col, alpha):
    layer = canvas.copy()
    cv2.fillPoly(layer, [pts], (*col, 255), cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, canvas, 1 - alpha, 0, canvas)


def _band(canvas, x0, y0, x1, y1, col, alpha):
    layer = canvas.copy()
    cv2.rectangle(layer, (int(x0), int(y0)), (int(x1), int(y1)), (*col, 255), -1)
    cv2.addWeighted(layer, alpha, canvas, 1 - alpha, 0, canvas)


def _dashed(canvas, pts, col, thick=2, dash=7):
    for i in range(len(pts)):
        a, b = pts[i].astype(float), pts[(i + 1) % len(pts)].astype(float)
        seg = np.linalg.norm(b - a)
        k = max(1, int(seg // (2 * dash)))
        for j in range(k):
            p = a + (b - a) * (2 * j * dash / seg)
            q = a + (b - a) * min(1.0, (2 * j + 1) * dash / seg)
            cv2.line(canvas, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), col, thick, cv2.LINE_AA)


def _sbadge(canvas, x, y, txt, r, fill, ring, tcol):
    cv2.circle(canvas, (int(x), int(y)), r, fill, -1, cv2.LINE_AA)
    cv2.circle(canvas, (int(x), int(y)), r, ring, 2, cv2.LINE_AA)
    scale = 0.42 + 0.018 * r
    (tw, th), _ = cv2.getTextSize(txt, FONT, scale, 2)
    cv2.putText(canvas, txt, (int(x - tw / 2), int(y + th / 2)), FONT, scale, tcol, 2, cv2.LINE_AA)


def _check(canvas, x, y, size, col, thick):
    pts = np.array([[x - size, y], [x - size * 0.3, y + size * 0.7], [x + size, y - size * 0.8]], np.int32)
    cv2.polylines(canvas, [pts], False, (*DARK, 255), thick + 4, cv2.LINE_AA)
    cv2.polylines(canvas, [pts], False, (*col, 255), thick, cv2.LINE_AA)


def _arrow(canvas, xs, slots, half_w, c, now, to, col, thick):
    yc_now = (slots[now[0]][0] + slots[now[-1]][1]) / 2
    yc_to = (slots[to[0]][0] + slots[to[-1]][1]) / 2
    sgn = 1 if yc_to > yc_now else -1
    span = max(abs(yc_to - yc_now), 30)
    ax = int(xs[c] + half_w + 4 + thick)
    a, b = (ax, int(yc_now - 0.4 * sgn * span)), (ax, int(yc_now + 0.9 * sgn * span))
    cv2.arrowedLine(canvas, a, b, (*DARK, 255), thick + 4, cv2.LINE_AA, tipLength=0.4)
    cv2.arrowedLine(canvas, a, b, (*col, 255), thick, cv2.LINE_AA, tipLength=0.4)
    return a


FAINT = 0.3                      # 入門 (2026-12-03): the moves after the one to do now are drawn this strong


def _focus(co):
    """入門 (2026-12-03, 北川・鈴木 2022 図7: the part of the steps being done now stands out): the number of the
    move to do now while later ones are on the screen too (Coach.move_focus), else None.  The later ones are
    drawn faint, not taken away: while the hand is over the column the reading cannot tell yet that the
    move is done, and the learner may already be at the next one."""
    f = co.move_focus()
    if f and f['now'] is not None and len(f['nums'] - f['done']) > 1:
        return f['now']
    return None


def draw_schema(co, F):
    canvas = _schema(co, F)
    k = _focus(co)
    if k is None:
        return canvas
    return cv2.addWeighted(canvas, FAINT, _schema(co, F, only=k), 1.0 - FAINT, 0)


def _schema(co, F, only=None):
    """The drawn abacus; only: draw the moves of that number only (the rest as if there were none)."""
    n = co._n()
    g = co.schema_geom()
    cols = range(g['first'], n)                          # 入門の拡大: the columns drawn (all of them otherwise)
    w, h = g['w'], g['h']
    canvas = np.zeros((h, w, 4), np.uint8)
    canvas[:] = PANEL
    S = co.S
    st = co.step()
    xs, pitch = g['xs'], g['pitch']
    top, b0, b1, bot = g['rows']
    hv = np.linspace(top, b0, 3)
    ea = np.linspace(b1, bot, 6)
    slots = [(hv[0], hv[1]), (hv[1], hv[2])] + [(ea[j], ea[j + 1]) for j in range(5)]
    half_w = min(pitch * 0.40, 46)
    fsize = int(max(18, min(28, pitch * 0.40)))
    marks = []

    live = bool(S['running'] and st and S['cur'] is not None and not S['done_at'])
    gd = co.guide()
    grp = [g for g in gd['groups'] if only is None or g[0] == only] if live else []
    wrong_cols = gd['wrong_cols']                        # v5: the 間違い the learner was told about, in orange
    for c in wrong_cols:
        _band(canvas, xs[c] - pitch / 2 + 3, g['lane_y'] - 20, xs[c] + pitch / 2 - 3, bot + 8, WRONG_COL, 0.16)

    sc = co.view.get('start_col') if (S['running'] and st and not S['done_at']) else None
    kv = co.view.get('kuku') if (S['running'] and st and not S['done_at']) else None
    if kv is not None and kv['col'] + 1 < n:            # かけ算 (2026-12-06): the green frame at the very back
        _kuku(canvas, kv, xs, pitch, g, top, bot, sc is not None, front=False)
    cv2.rectangle(canvas, (g['left'] - 14, top - 14), (g['right'] + 14, bot + 14), FRAME, 10)
    if sc is not None:                                   # 四則演算: where to start - a blue dashed box + its label
        x0, x1 = xs[sc] - pitch / 2 + 3, xs[sc] + pitch / 2 - 3
        y0, y1 = g['lane_y'] - 20, bot + 8
        if kv is None:                                   # かけ算: the green frame shows the place (below)
            _dashed(canvas, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), (*START_COL, 255), 3, 9)
        cv2.rectangle(canvas, (int(xs[sc] - pitch / 2 + 5), int(g['label_y'] - 30)),
                      (int(xs[sc] + pitch / 2 - 5), int(g['label_y'] + 6)), (*START_COL, 255), -1, cv2.LINE_AA)
    for c in cols:
        cv2.line(canvas, (xs[c], top), (xs[c], bot), ROD, 3, cv2.LINE_AA)
    cv2.rectangle(canvas, (g['left'] - 10, b0), (g['right'] + 10, b1), BEAM, -1)
    for c in cols:
        if (n - 1 - c) % 3 == 0:
            cv2.circle(canvas, (xs[c], (b0 + b1) // 2), 3, (40, 40, 40, 255), -1, cv2.LINE_AA)

    value = S['cur'] if (S['running'] and S['cur'] is not None) else 0
    cur_d = digits_of(value, n)
    moving = {}
    for num, ms in grp:
        for (c, part, d, cnt) in ms:
            now, to = move_slots(cur_d[c], part, d, cnt)
            for s in now:
                moving[(c, s)] = (num, d)
    for c in cols:
        hslot, eslots = bead_boxes(cur_d[c], None)
        for s in [hslot] + eslots:
            y0, y1 = slots[s]
            if (c, s) in moving:
                col = IN_COL if moving[(c, s)][1] == 'in' else OUT_COL
                _bead(canvas, xs[c], y0, y1, half_w, (*col, 255), (255, 255, 255, 255), 2)
            else:
                _bead(canvas, xs[c], y0, y1, half_w, BEAD, BEAD_EDGE, 2)

    for num, ms in grp:
        for (c, part, d, cnt) in ms:
            col = IN_COL if d == 'in' else OUT_COL
            now, to = move_slots(cur_d[c], part, d, cnt)
            for s in to:
                if (c, s) in moving:
                    continue
                pts = _hex(xs[c], slots[s][0], slots[s][1], half_w)
                _blend(canvas, pts, col, 0.30)
                _dashed(canvas, pts, (*col, 255), 2)
            marks.append((part, d, _arrow(canvas, xs, slots, half_w, c, now, to, col, 4)))
    if F is not None:
        for part, d, (mx, my) in marks:
            F.mark(canvas, part, d, mx, my, fsize, False)

    if live and st['kind'] == 'clear':                   # ご破算: two whole-board actions
        phase = clear_phase(S['cur'], n)
        ax = int(g['left'] - 44)
        if phase == 'tilt':
            for c in cols:
                k = cur_d[c] % 5
                for s in range(2, 2 + k):
                    y0, y1 = slots[s]
                    _bead(canvas, xs[c], y0, y1, half_w, (*OUT_COL, 255), (255, 255, 255, 255), 2)
            cv2.arrowedLine(canvas, (ax, int(top)), (ax, int(bot)), (*DARK, 255), 13, cv2.LINE_AA, tipLength=0.12)
            cv2.arrowedLine(canvas, (ax, int(top)), (ax, int(bot)), (*OUT_COL, 255), 8, cv2.LINE_AA, tipLength=0.12)
            _sbadge(canvas, ax, g['lane_y'], '1', 17, (*OUT_COL, 255), (255, 255, 255, 255), (*DARK, 255))
        elif phase == 'slide':
            ym = int((slots[1][0] + slots[1][1]) / 2)
            for c in cols:
                if cur_d[c] >= 5:
                    y0, y1 = slots[1]
                    _bead(canvas, xs[c], y0, y1, half_w, (*OUT_COL, 255), (255, 255, 255, 255), 2)
            x0, x1 = int(g['left'] - 6), int(g['right'] + 6)
            cv2.arrowedLine(canvas, (x0, ym), (x1, ym), (*DARK, 255), 11, cv2.LINE_AA, tipLength=0.04)
            cv2.arrowedLine(canvas, (x0, ym), (x1, ym), (*OUT_COL, 255), 6, cv2.LINE_AA, tipLength=0.04)
            _sbadge(canvas, ax, ym, '2', 17, (*OUT_COL, 255), (255, 255, 255, 255), (*DARK, 255))
            if F is not None:
                F.paste(canvas, 'index_down', x0, ym, fsize)
            _check(canvas, ax, g['lane_y'] - 2, 9, IN_COL, 4)

    told = gd['told']                                    # v5: during a 間違い the numbers of the moves in orange
    dx, dy = (15, 7) if F is not None else (-2, 2)
    for num, ms in grp:
        for (c, part, d, cnt) in ms:
            now, to = move_slots(cur_d[c], part, d, cnt)
            bx, by = xs[c] - half_w + dx, slots[now[0]][0] + dy
            if told:
                _sbadge(canvas, bx, by, str(num), 13, (*WRONG_COL, 255), (255, 255, 255, 255), (*DARK, 255))
            else:
                _sbadge(canvas, bx, by, str(num), 13, (*DARK, 255), (255, 255, 255, 255), (255, 255, 255, 255))
    if live and not gd['fix']:
        lane = {ms[0][0] for _, ms in grp}
        for c in done_columns(S, st, n):
            if c not in lane:
                _check(canvas, xs[c], g['lane_y'] - 2, 9, IN_COL, 4)

    if S['running'] and st:                              # the board now and the goal under each column
        goal_d = digits_of(st['target'], n)
        for c in cols:
            ok = S['cur'] is not None and cur_d[c] == goal_d[c]
            now_col = (*WRONG_COL, 255) if c in wrong_cols else (*IN_COL, 255) if ok else (235, 235, 235, 255)
            rows = ((cur_d[c] if S['cur'] is not None else None, now_col, g['now_y']),
                    (goal_d[c], (*IN_COL, 255) if ok else (*GOAL_COL, 255), g['goal_y']))
            for dval, colr, y in rows:
                if dval is None:
                    continue
                put_num(canvas, str(dval), xs[c], y, NUM_PT, colr)              # 珠算数字 (2026-12-05)
    if kv is not None and kv['col'] + 1 < n:            # かけ算: only the ✕ in front of everything
        _kuku(canvas, kv, xs, pitch, g, top, bot, sc is not None, front=True)
    for c in wrong_cols:                                 # v5: the orange frame, on top of the abacus frame
        cv2.rectangle(canvas, (int(xs[c] - pitch / 2 + 3), int(g['lane_y'] - 20)),
                      (int(xs[c] + pitch / 2 - 3), int(bot + 8)), (*WRONG_COL, 255), 4, cv2.LINE_AA)
    if S['done_at']:
        cx, cy = (g['left'] + g['right']) // 2, (top + bot) // 2
        cv2.circle(canvas, (cx, cy), 70, (*DARK, 200), -1, cv2.LINE_AA)
        cv2.polylines(canvas, [np.array([[cx - 36, cy + 2], [cx - 8, cy + 30], [cx + 40, cy - 28]], np.int32)],
                      False, (*IN_COL, 255), 12, cv2.LINE_AA)
    return canvas


def _kuku(canvas, kv, xs, pitch, g, top, bot, start, front):
    """かけ算 as in the user's pictures (2026-12-06): a green frame round the two columns where this 九九's
    answer goes (its tens, the '0' of '08' included, and its ones), the answer above them in 珠算数字 (the
    0 of a one-digit answer in red: the が of 「にしがはち」); on the first 九九 「スタート ▶」 in blue left of
    it; a red ✕ on the tens column when a one-digit answer was put there.
    front False: the frame, the answer and スタート, drawn first, behind everything (the user, 2026-12-06:
    「緑の枠は一番後ろに」); front True: the ✕, drawn last."""
    c = kv['col']
    if front:
        if kv.get('wrong'):
            h = pitch * 0.42
            cx, cy = xs[c], (top + bot) / 2.0
            for (ax, ay), (bx, by) in (((cx - h, cy - h), (cx + h, cy + h)), ((cx - h, cy + h), (cx + h, cy - h))):
                cv2.line(canvas, (int(ax), int(ay)), (int(bx), int(by)), (*DARK, 255), 16, cv2.LINE_AA)
                cv2.line(canvas, (int(ax), int(ay)), (int(bx), int(by)), (*NG_COL, 255), 10, cv2.LINE_AA)
        return
    x0, x1 = int(xs[c] - pitch / 2 + 2), int(xs[c + 1] + pitch / 2 - 2)
    y0, y1 = 2, int(bot + 5)         # above the place names (千 百 were cut, 2026-12-06)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (*KUKU_COL, 255), 5, cv2.LINE_AA)
    for k, ch in enumerate(kv['digits']):
        red = k == 0 and ch == '0'
        put_num(canvas, ch, xs[c + k], 42, KUKU_PT, (*(NG_COL if red else KUKU_COL), 255))
    if start:
        s = 'スタート ▶'
        p = text.patch(s, 15, START_COL)
        x = x0 - 6 - p.shape[1]
        if x >= 0:
            region = canvas[8:8 + p.shape[0], x:x + p.shape[1], :3].astype(np.float32)
            over(region, p[:region.shape[0], :region.shape[1]], 0, 0)
            canvas[8:8 + p.shape[0], x:x + p.shape[1], :3] = np.clip(region, 0, 255).astype(np.uint8)


# ---- the AR layer on the camera picture (ar_callbacks.onCook) -------------------------------------
def _geom(det, rd, n):
    """(xs, pitch, slots, (top, bottom)) in board pixels - the same layout the finger check uses (v10)."""
    return finger_check.layout(det, rd, n)


def _to_img(Hm, pts, n, w, h):
    b = np.asarray(pts, dtype=np.float64) / np.array([120.0 * n, 480.0])
    p = abacus_lib.transform(Hm, b) * np.array([w, h])
    return np.round(p).astype(np.int32)


def draw_ar(co, F, w, h):
    canvas = _ar(co, F, w, h)
    k = _focus(co)
    if k is None:
        return canvas
    return cv2.addWeighted(canvas, FAINT, _ar(co, F, w, h, only=k), 1.0 - FAINT, 0)    # premultiplied: fades


def _ar(co, F, w, h, only=None):
    """The AR layer; only: as _schema."""
    canvas = np.zeros((h, w, 4), np.uint8)
    S = co.S
    st = co.step()
    det = co.det
    pose = det.pose
    Hm = pose.get('H_b2i')
    if not (S['running'] and st and Hm is not None and S['cur'] is not None and pose.get('quad') is not None):
        return canvas
    n = co._n()
    rd = pose.get('reading') or {}
    xs, pitch, slots, (top, bot) = _geom(det, rd, n)
    flip = bool(co.c['Learnerview'])
    cur_d = digits_of(S['cur'], n)
    gd = co.guide()
    grp = [g for g in gd['groups'] if only is None or g[0] == only] if not S['done_at'] else []
    crop = co.crop or (0.0, 1.0, 0.0, 1.0)
    shown = max(0.05, crop[1] - crop[0]) * w
    scale = CAM_PANEL[0] / shown
    thick = max(2, int(round(4.0 / scale)))
    fsize = max(12, int(round(24.0 / scale)))
    marks = []
    sc = co.view.get('start_col')
    kv = co.view.get('kuku')
    if kv is not None and not S['done_at'] and kv['col'] + 1 < n:   # かけ算: the green frame on the real abacus
        c, o = kv['col'], 0.04 * pitch
        box = [[xs[c] - 0.5 * pitch + o, top - o], [xs[c + 1] + 0.5 * pitch - o, top - o],
               [xs[c + 1] + 0.5 * pitch - o, bot + o], [xs[c] - 0.5 * pitch + o, bot + o]]
        cv2.polylines(canvas, [_to_img(Hm, box, n, w, h)], True, (*KUKU_COL, 255), thick + 1, cv2.LINE_AA)
        if kv.get('wrong'):
            q = 0.4 * pitch
            cy = (top + bot) / 2.0
            for seg in (((xs[c] - q, cy - q), (xs[c] + q, cy + q)), ((xs[c] - q, cy + q), (xs[c] + q, cy - q))):
                a_, b_ = _to_img(Hm, list(seg), n, w, h)
                cv2.line(canvas, tuple(int(v) for v in a_), tuple(int(v) for v in b_), (*NG_COL, 255), thick + 3,
                         cv2.LINE_AA)
        sc = None                                        # the frame shows the place: no blue dashed box
    if sc is not None and not S['done_at']:              # 四則演算: where to start, on the real abacus too
        box = [[xs[sc] - 0.5 * pitch, top], [xs[sc] + 0.5 * pitch, top], [xs[sc] + 0.5 * pitch, bot],
               [xs[sc] - 0.5 * pitch, bot]]
        _dashed(canvas, _to_img(Hm, box, n, w, h), (*START_COL, 255), max(2, thick), max(6, int(round(9.0 / scale))))
    for c in gd['wrong_cols']:                           # v5: the column of the 間違い, on the real abacus too
        o = 0.06 * pitch
        box = _to_img(Hm, [[xs[c] - 0.5 * pitch + o, top - o], [xs[c] + 0.5 * pitch - o, top - o],
                           [xs[c] + 0.5 * pitch - o, bot + o], [xs[c] - 0.5 * pitch + o, bot + o]], n, w, h)
        cv2.fillPoly(canvas, [box], (*[int(v * 0.25) for v in WRONG_COL], 64), cv2.LINE_AA)
        cv2.polylines(canvas, [box], True, (*WRONG_COL, 255), thick + 1, cv2.LINE_AA)
    if st['kind'] == 'clear' and not S['done_at']:
        phase = clear_phase(S['cur'], n)
        left, right = xs[0] - 0.5 * pitch, xs[-1] + 0.5 * pitch
        if phase == 'tilt':
            for c in range(n):
                for s in range(2, 2 + cur_d[c] % 5):
                    y0, y1 = slots[s]
                    poly = _to_img(Hm, [[xs[c] - 0.43 * pitch, y0], [xs[c] + 0.43 * pitch, y0],
                                        [xs[c] + 0.43 * pitch, y1], [xs[c] - 0.43 * pitch, y1]], n, w, h)
                    cv2.fillPoly(canvas, [poly], (*OUT_COL, 120), cv2.LINE_AA)
                    cv2.polylines(canvas, [poly], True, (*OUT_COL, 255), thick, cv2.LINE_AA)
            p, q = _to_img(Hm, [[left - 0.45 * pitch, top], [left - 0.45 * pitch, bot]], n, w, h)
            cv2.arrowedLine(canvas, tuple(p), tuple(q), (*EDGE, 230), thick + 5, cv2.LINE_AA, tipLength=0.15)
            cv2.arrowedLine(canvas, tuple(p), tuple(q), (*OUT_COL, 255), thick + 2, cv2.LINE_AA, tipLength=0.15)
        elif phase == 'slide':
            ym = (slots[1][0] + slots[1][1]) / 2
            for c in range(n):
                if cur_d[c] >= 5:
                    y0, y1 = slots[1]
                    poly = _to_img(Hm, [[xs[c] - 0.43 * pitch, y0], [xs[c] + 0.43 * pitch, y0],
                                        [xs[c] + 0.43 * pitch, y1], [xs[c] - 0.43 * pitch, y1]], n, w, h)
                    cv2.fillPoly(canvas, [poly], (*OUT_COL, 120), cv2.LINE_AA)
                    cv2.polylines(canvas, [poly], True, (*OUT_COL, 255), thick, cv2.LINE_AA)
            p, q = _to_img(Hm, [[left, ym], [right, ym]], n, w, h)
            cv2.arrowedLine(canvas, tuple(p), tuple(q), (*EDGE, 230), thick + 5, cv2.LINE_AA, tipLength=0.06)
            cv2.arrowedLine(canvas, tuple(p), tuple(q), (*OUT_COL, 255), thick + 2, cv2.LINE_AA, tipLength=0.06)
            if F is not None:
                F.paste(canvas, 'index_down', p[0], p[1], fsize, flip)
        grp = []
    for num, ms in grp:
        for (c, part, d, cnt) in ms:
            col = IN_COL if d == 'in' else OUT_COL
            now, to = move_slots(cur_d[c], part, d, cnt)
            x0, x1 = xs[c] - 0.43 * pitch, xs[c] + 0.43 * pitch
            for s in now:
                y0, y1 = slots[s]
                pad = 0.06 * (y1 - y0)
                poly = _to_img(Hm, [[x0, y0 + pad], [x1, y0 + pad], [x1, y1 - pad], [x0, y1 - pad]], n, w, h)
                cv2.fillPoly(canvas, [poly], (*col, 120), cv2.LINE_AA)
                cv2.polylines(canvas, [poly], True, (*col, 255), thick, cv2.LINE_AA)
            yc_now = (slots[now[0]][0] + slots[now[-1]][1]) / 2
            yc_to = (slots[to[0]][0] + slots[to[-1]][1]) / 2
            span = max(abs(yc_to - yc_now), 0.9 * (slots[now[0]][1] - slots[now[0]][0]))
            sgn = 1 if yc_to > yc_now else -1
            p, q = _to_img(Hm, [[xs[c], yc_now - 0.35 * sgn * span], [xs[c], yc_now + 0.85 * sgn * span]], n, w, h)
            cv2.arrowedLine(canvas, tuple(p), tuple(q), (*EDGE, 230), thick + 4, cv2.LINE_AA, tipLength=0.35)
            cv2.arrowedLine(canvas, tuple(p), tuple(q), (*col, 255), thick + 1, cv2.LINE_AA, tipLength=0.35)
            marks.append((part, d, p))
    if F is not None:
        for part, d, p in marks:
            F.mark(canvas, part, d, p[0], p[1], fsize, flip)
    if S['done_at']:
        quad = np.round(np.asarray(pose['quad']) * np.array([w, h])).astype(np.int32)
        cv2.polylines(canvas, [quad], True, (*IN_COL, 255), max(4, thick * 2), cv2.LINE_AA)
    return canvas


# ---- the camera panel (cam -> cam_ar -> cam_crop -> cam_flip -> cam_fit) ---------------------------
def camera_panel(frame, ar, co):
    """frame BGR uint8, ar RGBA uint8 (premultiplied as TouchDesigner treated it) -> float RGBA 580 x 316.
    TouchDesigner put the AR layer over the whole picture, then cropped and fitted; here the crop and the
    resize come first and the layers are put together at the panel's size (the same picture, ~10x faster)."""
    return _panel(frame, ar, co.crop, bool(co.c['Learnerview']))


def _panel(frame, ar, crop, learner):
    """camera_panel with the crop and the learner's view given (compose_live uses it without the coach)."""
    h, w = frame.shape[:2]
    x0, x1, y0, y1 = crop or (0.0, 1.0, 0.0, 1.0)
    xa, xb = int(round(x0 * w)), max(int(round(x0 * w)) + 2, int(round(x1 * w)))
    ya, yb = int(round(y0 * h)), max(int(round(y0 * h)) + 2, int(round(y1 * h)))
    fr, arc = frame[ya:yb, xa:xb], ar[ya:yb, xa:xb]
    if learner:
        fr, arc = fr[::-1, ::-1], arc[::-1, ::-1]
    pw, ph = CAM_PANEL
    s = min(pw / fr.shape[1], ph / fr.shape[0])                    # Fit TOP: best fit, centred
    nw, nh = max(1, int(round(fr.shape[1] * s))), max(1, int(round(fr.shape[0] * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    fr = cv2.resize(np.ascontiguousarray(fr), (nw, nh), interpolation=interp)
    arc = cv2.resize(np.ascontiguousarray(arc), (nw, nh), interpolation=interp).astype(np.float32)
    img = fr[:, :, ::-1].astype(np.float32)
    img *= 1.0 - arc[:, :, 3:4] * (1.0 / 255.0)
    img += arc[:, :, :3]
    return img, (pw - nw) // 2, (ph - nh) // 2                    # opaque RGB, and where it sits in the panel


# ---- the stamp (stamp_callbacks) ------------------------------------------------------------------
_stamp = {}


def _stamp_picture():
    if 'img' not in _stamp:
        img = None
        try:
            img = cv2.imdecode(np.fromfile(STAMP_PATH, np.uint8), cv2.IMREAD_UNCHANGED)
        except Exception:
            img = None
        if img is not None:
            if img.ndim == 2 or img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA if img.ndim == 2 else cv2.COLOR_BGR2BGRA)
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA).astype(np.float32)
            img[:, :, :3] *= img[:, :, 3:4] / 255.0
        _stamp['img'] = img
    return _stamp['img']


def stamp_scale_at(t):
    if t < 0.14:
        u = t / 0.14
        return 2.0 - 1.08 * u * u
    if t < 0.30:
        u = (t - 0.14) / 0.16
        return 0.92 + 0.08 * np.sin(u * np.pi / 2)
    return 1.0


def draw_stamp(dst, co, size=420, center=(640, 345), dim=0.35):
    t0 = co.S.get('stamp_at') or 0.0
    img = _stamp_picture() if t0 else None
    if not (t0 and img is not None):
        return
    t = time.time() - t0
    fade = min(1.0, t / 0.12)
    dst *= 1.0 - dim * fade                                   # the screen behind it, darkened
    sz = max(8, int(size * stamp_scale_at(t)))
    pic = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA)
    M = cv2.getRotationMatrix2D((sz / 2.0, sz / 2.0), float(co.S.get('stamp_rot', -8.0)), 1.0)
    pic = cv2.warpAffine(pic, M, (sz, sz), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0)) * fade
    over(dst, pic, center[0] - sz // 2, center[1] - sz // 2)


# ---- the whole screen ------------------------------------------------------------------------------
def scene(frame, co, F, cam_error=''):
    """Everything the screen needs from the coach and the detector, made at once (v7, 2026-12-03: the
    processing runs on its own thread, main.py shows the newest camera picture in between with
    compose_live): the whole screen, the AR layer and where the camera panel is cut from."""
    ar = draw_ar(co, F, frame.shape[1], frame.shape[0]) if frame is not None else None
    return {'img': render(frame, co, F, cam_error, ar=ar), 'ar': ar, 'crop': co.crop,
            'learner': bool(co.c['Learnerview']), 'label': getattr(co, 'camera_label', ''),
            'running': bool(co.S['running']), 'stamp': bool(co.S.get('stamp_at'))}


def compose_live(sc, frame):
    """The screen of sc with its camera panel made again from frame (the newest camera picture) and the
    AR layer of sc.  Only the panel is drawn (a few ms), so the camera moves at the camera's rate while the
    hands and the board are processed at their own.  While the 正解 stamp shows (it lies over the camera)
    the screen stays as it is.  -> BGR uint8 1280 x 720."""
    if sc is None:
        return None
    if frame is None or sc['ar'] is None or sc['stamp'] or sc['ar'].shape[:2] != frame.shape[:2]:
        return sc['img']
    panel, ox, oy = _panel(frame, sc['ar'], sc['crop'], sc['learner'])
    label = sc['label'] if not sc['running'] else ''
    if label:
        strip = panel[panel.shape[0] - 30:]
        strip *= 0.35
        put_text(panel, label, 10, panel.shape[0] - 26, 14, SUB_RGB, (panel.shape[1] - 20, 26))
    img = sc['img'].copy()
    y, x = 72 + oy, 680 + ox
    img[y:y + panel.shape[0], x:x + panel.shape[1]] = cv2.convertScaleAbs(panel)[:, :, ::-1]
    return img


def render(frame, co, F, cam_error='', ar=None):
    """-> BGR uint8 1280 x 720.  ar: the AR layer when it is made already (scene)."""
    S, v = co.S, co.view
    out = np.empty((H, W, 3), np.float32)
    out[:] = [c * 255.0 for c in BG]
    # lay1: the drawn abacus + its labels (opaque: copied, not blended)
    schema = draw_schema(co, F)
    sh, sw = schema.shape[:2]
    region = out[72:72 + sh, 20:20 + sw]
    region[:] = schema[:, :, :3]
    if not S['running'] and not S['results']:          # the start screen: how to hold the abacus (2026-12-04)
        draw_hold(region)
    else:
        for x, y, s in co._labels():                       # made now: 入門の拡大 follows the board
            p = text.patch(s, 22, (255.0, 255.0, 255.0))
            over(region, p, int(x), int(y) - p.shape[0])
    # lay2: the camera with the AR layer
    if frame is not None:
        if ar is None:
            ar = draw_ar(co, F, frame.shape[1], frame.shape[0])
        img, ox, oy = camera_panel(frame, ar, co)
        out[72 + oy:72 + oy + img.shape[0], 680 + ox:680 + ox + img.shape[1]] = img
        label = getattr(co, 'camera_label', '')            # the start screen: which camera, [v] to change it
        if label and not S['running']:
            y0, x0 = 72 + oy + img.shape[0] - 30, 680 + ox
            out[y0:y0 + 30, x0:x0 + img.shape[1]] *= 0.35  # a dark strip, so the text reads on any picture
            put_text(out, label, x0 + 10, y0 + 4, 14, SUB_RGB, (img.shape[1] - 20, 26))
    else:
        put_text(out, cam_error or 'カメラを待っています…', 690, 200, 20, SUB_RGB, (560, 120))
    # lay3: the colour legend; lay4 + lay_h: the problem line with the red digits
    put_text(out, v.get('moves', ''), 680, v.get('moves_y', 398), 19, HEAD_RGB, (580, 186), 2)
    head = v.get('head', '')
    runs = head_runs(head, v.get('head_parts'))
    if runs and runs[0][2] == 'num':
        # 2026-12-06 (the user: 「掛け算のときの上の数字をもう少し大きく…レイアウトも見やすいように」): the formula
        # big at the left, its spaces narrow; 問題 1 / 1 smaller and grey at the right, on the same baseline
        base = FORMULA_Y + text.font(FORMULA_PT, 'num').getmetrics()[0]
        x1 = 20
        for s, is_red, face in runs:
            if face != 'num':
                break
            if not s.strip():
                x1 += len(s) * FORMULA_PT * text.PT * 0.28
                continue
            put_text(out, s, x1, FORMULA_Y, FORMULA_PT, RED_RGB if is_red else HEAD_RGB, (1240, 70), face='num')
            x1 += text.width(s, FORMULA_PT, 'num')
        kv = v.get('kuku')
        if kv and kv.get('words') and S['running'] and not S['done_at']:
            # かけ算 (2026-12-06): the 九九 as it is said, after the formula; the が (the answer's 0) in red
            x1 += 36
            for k, (s, rgb) in enumerate(zip(kv['words'], ([c / 255.0 for c in KUKU_COL], RED_RGB,
                                                            [c / 255.0 for c in KUKU_COL]))):
                if k == 2 and not kv['words'][1]:
                    x1 += 14                             # 「ろくは しじゅうはち」: a gap where no が is
                if s:
                    put_text(out, s, x1, base - text.font(KUKU_WORD_PT).getmetrics()[0], KUKU_WORD_PT, rgb,
                             (1240, 56))
                    x1 += text.width(s, KUKU_WORD_PT)
        rest = ''.join(s for s, _, face in runs if face != 'num').strip('　 ')
        if rest:
            w = text.width(rest, COUNT_PT)
            put_text(out, rest, max(x1 + 30, 1260 - w), base - text.font(COUNT_PT).getmetrics()[0], COUNT_PT,
                     SUB_RGB, (1240, 56))
    else:
        x1 = 20
        for s, is_red, face in runs:
            put_text(out, s, x1, 10, HEAD_PT, RED_RGB if is_red else HEAD_RGB, (max(1, 1260 - int(x1)), 56),
                     face=face)
            x1 += text.width(s, HEAD_PT, face)
    # lay_t: 入門モードの手順パネル（作るのは先：題の幅を決めるため）
    pst = None
    if S['running'] and co.tejun_mode() != 'off':
        from . import procedure_panel
        pst = procedure_panel.build_state(co)
    # 縦式: the 足し算・引き算 written vertically at the bottom left; the title moves right of it
    x0, right = 20, 1260
    tate = v.get('tate')
    if tate and S['running'] and co.schema_geom()['left'] == INTRO_LEFT:
        # 入門の拡大: the formula big, left of the drawn columns, in the middle of the beads' height
        big = max(len(tate['a']), len(tate['b'])) < 2    # 2 桁 (2026-12-05): a little smaller, to fit
        pt_, row_ = (TATE_BIG_PT, TATE_BIG_ROW) if big else (TATE_BIG_PT - 10, TATE_BIG_ROW - 12)
        draw_tate(out, tate, 20 + 16, 72 + 92 + (TATE_BIG_ROW - row_), pt_, row_,
                  right=20 + INTRO_LEFT - 70)
    elif tate:
        x0 = draw_tate(out, tate) + 28
    moves_end = v.get('moves_y', 398) + 30 * (v.get('moves', '').count('\n') + 1) if v.get('moves') else 0
    if pst is not None or moves_end > 554:
        # the 手順 panel, or (2026-12-06) the colour lines pushed down by the finger legend, at x 680:
        # the title stays left of them (smaller when it would not fit)
        right = 668
    # lay5 - lay7: title, the line under it (blue: where to start; orange: 間違い), a note
    put_fit(out, v.get('title', ''), x0, 554, 38, TITLE_RGB, right - x0, 58)
    put_fit(out, v.get('how', ''), x0, 614, 25, v.get('how_rgb', HEAD_RGB), right - x0, 48, 15)       # 2026-12-06: may get small, not cut
    put_fit(out, v.get('sub', ''), x0, 668, 21, SUB_RGB, right - x0, 40, 14)
    # v10: 親指・人差し指の判定 - in the note's line, or the line under the title when the note is in use
    fn = co.finger_note() if hasattr(co, 'finger_note') else None
    if fn and not v.get('sub'):
        put_fit(out, fn['text'], x0, 668, 21, fn['rgb'], right - x0, 40, 14)
    elif fn and not v.get('how'):
        put_fit(out, fn['text'], x0, 614, 25, fn['rgb'], right - x0, 48, 15)
    # lay_f: the finger legend under the camera
    if S['running'] and F is not None:
        img = F.picture('legend')
        if img is not None:
            over(out, img[:, :580], 680, 392)                # one finger a line (2026-12-06)
        if fn:                                           # v10: the line of the finger to use, framed
            y = 392 + fn['row'] * fingers_mod.LEGEND_ROW
            col = tuple(float(c) * 255.0 for c in fn['rgb'])
            cv2.rectangle(out, (676, y + 1), (1258, y + fingers_mod.LEGEND_ROW - 2), col, 3, cv2.LINE_AA)
    # lay_t: 入門モードの手順パネル（案A: visual / 案B: simple。既存のそろばん絵・ARは不変）
    if pst is not None:
        from . import procedure_panel
        over(out, procedure_panel.draw_procedure_panel(pst, co.tejun_mode()),
             procedure_panel.PANEL_X, procedure_panel.PANEL_Y)
    # lay9: the 正解 stamp
    draw_stamp(out, co)
    return cv2.cvtColor(cv2.convertScaleAbs(out), cv2.COLOR_RGB2BGR)     # saturate to 0..255, RGB -> BGR