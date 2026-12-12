"""
The coaching plan - the pure functions of the AR coach (珠算システムv3, /project1/abacus_coach DAT 'logic',
the part above "TouchDesigner side", with the 四則演算 of v3/v4 python).  How a problem is split into steps,
which beads move, in which order, with which finger, and the guard against false readings.  The parts
that used TouchDesigner are in coach.py.

珠算システムv5 (2026-12-01): かけ算 only by 両落とし (v4 kept the 片落とし behind config Mulmethod, which was
off), and new at the end of this file: the check of a board that went the wrong way (check_board,
wrong_text, fix_groups, order_slip) - the coach uses it to show which beads moved wrong and how to put
them back.
"""
import os
import csv
import json
import time
import random
import numpy as np

PLACES = ['一の位', '十の位', '百の位', '千の位', '万の位', '十万の位', '百万の位', '千万の位', '億の位', '十億の位']
PLACE1 = ['一', '十', '百', '千', '万', '十万', '百万', '千万', '億', '十億']
MARGIN_COLUMNS = 1.28           # ones-side ROI margin in columns: 0.32 for 4 digits (as set by hand), 0.18 for 7 (the paper)
FINGER = {('earth', 'in'): '親指', ('earth', 'out'): '人差し指', ('heaven', 'in'): '人差し指', ('heaven', 'out'): '人差し指'}
# which part of the finger and which way (soroban-no1.com 玉のおき方動かし方; higashitani88online.com 基礎計算:
# 一珠を足すときだけ親指, ほかは人差し指)
FINGER_HOW = {('earth', 'in'): '親指の腹で上げる', ('earth', 'out'): '人差し指の腹で下げる',
              ('heaven', 'in'): '人差し指の腹で下げる', ('heaven', 'out'): '人差し指の爪の方で上げる'}
CLEAR_HOW = '左手でそろばんを手前に傾けて珠を全部下ろし，平らに戻してから，人差し指を梁にそって左から右へすべらせて五珠を上げる'
DONE_S = 0.9                    # the ✓ stays this long before the next step
STEADY_CONF = 0.5               # readings at least this confident are used at once; others must repeat
STAMP_S = 2.2                   # the 正解 stamp stays this long before the next problem (2026-11-11)
# the guard against false detections (2026-11-17, par Guard)
GUARD_SETTLE = 0.25             # s without a hand / a hidden marker before a reading is a clean look
GUARD_CONF = 0.5                # under guard a coached column follows only readings at least this sure ...
GUARD_REPEAT = 2                # ... that say the same this many times in a row
GUARD_REPEAT_OTHER = 6          # clean look, unsure change in a column nobody works on: must stay this long (~1 s)
HAND_PAD = 0.35                 # a column is covered when the hand comes this near (in column widths)
HEADER = ['time', 'event', 'q', 'problem', 'step', 'kind', 'target', 'read', 'conf', 'step_s', 'note']


# ---- the plan: pure functions (tested outside TouchDesigner) -----------------------------------
def digits_of(value, n):
    return [int(c) for c in str(int(value)).zfill(n)[-n:]]


def beads(d):
    """(heaven bead down at the beam?, earth beads up at the beam)"""
    return d >= 5, d % 5


# ---- the guard against false detections: pure functions (tested outside TouchDesigner) ---------
def guard_risk(nmarkers, inside, aruco=True):
    """The question of the flowchart: is one AR marker hidden, or a hand inside the marker area?
    -> '' (no), 'hand' or 'marker'.  nmarkers: how many of the four markers are seen (None = unknown);
    inside: hand landmarks inside the detector's ROI."""
    if int(inside or 0) > 0:
        return 'hand'
    if aruco and nmarkers is not None and int(nmarkers) < 4:
        return 'marker'
    return ''


def coached_columns(S, st, n):
    """The columns this step works on (0 = leftmost): where the board at the start of the step, or the
    board as it is believed now, differs from the step's target - the columns that carry arrows.
    ご破算 works on all of them."""
    if st is None or st.get('kind') == 'clear':
        return set(range(n))
    t = digits_of(st['target'], n)
    start = S.get('from')
    if start is None and S.get('si', 0) > 0:
        start = S['steps'][S['si'] - 1]['target']
    cols = set()
    for v in (start, S.get('cur')):
        if v is not None:
            d = digits_of(v, n)
            cols |= {c for c in range(n) if d[c] != t[c]}
    return cols


def covered_columns(hands_px, xs, pitch, n, pad=HAND_PAD):
    """The columns a hand is over.  hands_px: per hand its landmarks in board pixels (120 px per column
    x 480, as the reader sees the board); xs, pitch: the column centres and their distance.
    The hand is the hull of its landmarks plus the forearm behind the wrist, which has no landmarks
    (MediaPipe: 0 = wrist, 5 / 9 / 17 = knuckles).  A column counts when that shape comes within pad
    column widths of it."""
    import cv2
    s = 0.25                                             # a quarter-size mask is plenty
    w, h = int(round(120 * n * s)), int(round(480 * s))
    mask = np.zeros((h, w), np.uint8)
    for pts in hands_px:
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if len(p) < 3:
            continue
        shapes = [p]
        if len(p) >= 18:
            back = p[0] - p[9]                           # from the middle knuckle to the wrist: where the arm goes
            length = float(np.hypot(back[0], back[1]))
            if length > 1e-6:
                u = back / length
                side = np.array([-u[1], u[0]]) * 0.6 * float(np.hypot(*(p[5] - p[17])))
                far = p[0] + u * 3.0 * length
                shapes.append(np.array([p[0] - side, p[0] + side, far + side, far - side]))
        for q in shapes:
            q = np.clip(q * s, -8.0 * w, 8.0 * w)
            cv2.fillConvexPoly(mask, cv2.convexHull(np.round(q).astype(np.int32)), 255)
    cols = set()
    for c in range(n):
        x0 = max(0, int(np.floor((xs[c] - (0.5 + pad) * pitch) * s)))
        x1 = min(w, int(np.ceil((xs[c] + (0.5 + pad) * pitch) * s)))
        if x1 > x0 and mask[:, x0:x1].any():
            cols.add(c)
    return cols


def column_release(coached, last_cov, t, hold_s, digs, confs, target_d, conf_min=None):
    """珠算システムv6 (2026-12-02): 列ごとの離脱 - the step is done although a hand is still on the board.
    True when every column the step works on (coached) has been free of hands (covered_columns) for hold_s
    up to time t, and the reading at t shows its goal digit surely there.  last_cov[c]: when a hand last
    covered column c (0 = never); digs / confs: the reading's digits and their confidences."""
    conf_min = GUARD_CONF if conf_min is None else conf_min
    if not coached:
        return False
    for c in coached:
        if t - last_cov[c] < hold_s:
            return False
        if digs[c] != target_d[c] or confs[c] < conf_min:
            return False
    return True


def guard_update(S, rd, st, n, risky, covered=()):
    """Take one reading under the guard.  S: the coach state (cur, cand, cand_n, pend, calm_since, from
    are read and written); rd: the reading (value, conf / conf_raw per column, time); st: the step;
    risky: the flowchart's question said yes for this reading; covered: columns under a hand.
    -> (whole, changed, held)
       whole   the reading was a clean look and is believed as a whole: judge it (flowchart: no)
       changed S['cur'] changed
       held    columns nobody works on that read differently and were kept as they were (flowchart: yes)"""
    value = str(rd['value'])
    if not value.isdigit():
        return False, False, []
    v = int(value)
    digs = digits_of(v, n)
    confs = [float(x) for x in (rd.get('conf_raw') or rd.get('conf') or [])]
    if len(confs) != n:
        confs = [min(confs) if confs else 0.0] * n
    S['cand_n'] = S.get('cand_n', 0) + 1 if S.get('cand') == v else 1
    S['cand'] = v
    cur_d = digits_of(S['cur'], n) if S.get('cur') is not None else None
    coached = coached_columns(S, st, n)
    calm = S.get('calm_since')
    clean = (not risky) and calm is not None and rd.get('time', 0.0) - calm >= GUARD_SETTLE
    if clean:
        sure = min(confs) >= STEADY_CONF
        need = 1 if sure else GUARD_REPEAT
        if (not sure and cur_d is not None
                and any(digs[c] != cur_d[c] and c not in coached and confs[c] < GUARD_CONF for c in range(n))):
            need = GUARD_REPEAT_OTHER                    # nobody works there and the reader is unsure: let it stay first
        if S['cand_n'] >= need:
            changed = S.get('cur') != v
            S['cur'], S['conf'] = v, float(min(confs))
            S['pend'] = {}
            if S.get('from') is None:
                S['from'] = v
            return True, changed, []
    if cur_d is None:
        return False, False, []                          # nothing to hold on to yet: wait for a clean look
    pend = S.setdefault('pend', {})
    new = list(cur_d)
    for c in range(n):
        if digs[c] == cur_d[c] or c not in coached or c in covered or confs[c] < GUARD_CONF:
            pend.pop(c, None)
            continue
        k = pend[c][1] + 1 if (c in pend and pend[c][0] == digs[c]) else 1
        pend[c] = (digs[c], k)
        if k >= GUARD_REPEAT:
            new[c] = digs[c]
            pend.pop(c)
    held = [c for c in range(n) if digs[c] != cur_d[c] and c not in coached]
    if new != cur_d:
        S['cur'] = int(''.join(str(d) for d in new))
        S['conf'] = float(min(confs[c] for c in coached)) if coached else float(min(confs))
        return False, True, held
    return False, False, held


def moves(cur, tgt, n):
    """Bead moves from board value cur to tgt: [(col, part, 'in'|'out', count)], col 0 = leftmost.
    'in' = toward the beam (入れる), 'out' = away from the beam (払う)."""
    out = []
    for c, (a, b) in enumerate(zip(digits_of(cur, n), digits_of(tgt, n))):
        (h0, k0), (h1, k1) = beads(a), beads(b)
        if h0 != h1:
            out.append((c, 'heaven', 'in' if h1 else 'out', 1))
        if k1 != k0:
            out.append((c, 'earth', 'in' if k1 > k0 else 'out', abs(k1 - k0)))
    return out


def order_moves(mv, step):
    """Number the moves the way they are taught: in a column 'in' before 'out' (五珠を入れて一珠を払う);
    adding: this column, then the carry to the left; subtracting: the borrow on the left first."""
    n_col = step.get('col')
    kind = step['kind']

    def key(m):
        c, part, d, _ = m
        # in a column: 'in' before 'out' (5を足して友達を引く / 友達を足して5を引く); when both go out
        # (6-9 を払う) the earth beads first, then the heaven bead (soroban-no1.com, higashitani88online.com)
        inner = (d != 'in', (part != 'heaven') if d == 'in' else (part == 'heaven'))
        if kind == 'add' and n_col is not None:
            return (0 if c == n_col else 1 + (n_col - c),) + inner
        if kind == 'sub' and n_col is not None:
            return (0 if c != n_col else 1, c) + inner
        return (c,) + inner
    return sorted(mv, key=key)


def pinched(a, b):
    """Two moves done at once: only 6-9 を置く, the heaven bead in with the index finger and the earth
    beads in with the thumb at the same time (soroban-no1.com: 人差し指で五珠を、親指の腹で一珠を、同時に).
    Everything else is taught one move after the other (2026-11-15; before, 一珠を入れて五珠を払う was
    also a pinch, which beginners could not do): 6-9 を払う = 一珠, then 五珠; 5の補数の引き算 =
    友達を足して, then 5を引く."""
    return a[0] == b[0] and a[1] != b[1] and a[2] == 'in' and b[2] == 'in'


def numbered(mv):
    """[(number, move)] for ordered moves; a pinched pair shares one number."""
    out, num, prev = [], 0, None
    for m in mv:
        if not (prev is not None and pinched(prev, m) and out[-1][0] == num and
                sum(1 for k, _ in out if k == num) == 1):
            num += 1
        out.append((num, m))
        prev = m
    return out


def groups(cur, tgt_step, n):
    """[(number, [moves])] from board value cur to the step's target, in the taught order;
    a pinched pair is one group."""
    out = []
    for num, m in numbered(order_moves(moves(cur, tgt_step['target'], n), tgt_step)):
        if out and out[-1][0] == num:
            out[-1][1].append(m)
        else:
            out.append((num, [m]))
    return out


def renumber(rem, ref):
    """Give the groups still to do (rem) the numbers they had at the start of the step (ref), so the
    numbers do not shift as moves are done.  A move that was not in the plan (a correction) gets
    a number after the last one."""
    keys = {}
    for num, ms in ref:
        for m in ms:
            keys[(m[0], m[1], m[2])] = num
    last = max(keys.values()) if keys else 0
    out = []
    for _, ms in rem:
        nums = [keys[(m[0], m[1], m[2])] for m in ms if (m[0], m[1], m[2]) in keys]
        if nums:
            num = min(nums)
        else:
            last += 1
            num = last
        out.append((num, ms))
    return out


def group_text(ms, n):
    """(place, what to do, finger) for one group of moves."""
    c = ms[0][0]
    if len(ms) == 2:                                   # the pinch: 6-9 を置く
        e = next(m for m in ms if m[1] == 'earth')
        return PLACES[n - 1 - c], '五珠と一珠%dつを入れる' % e[3], '人差し指と親指で同時につまむ'
    c, part, d, cnt = ms[0]
    if part == 'heaven':
        what = '五珠を入れる' if d == 'in' else '五珠を払う'
    else:
        what = '一珠を%dつ%s' % (cnt, '入れる' if d == 'in' else '払う')
    return PLACES[n - 1 - c], what, FINGER_HOW[(part, d)]


CIRCLED = '①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳'


def circled(k):
    return CIRCLED[k - 1] if 1 <= k <= len(CIRCLED) else '(%d)' % k


def _sub_small(x, z):
    """How to take z (1..9) off a column that shows x (x >= z)."""
    if z < 5:
        return '一珠を%dつ払う' % z if x % 5 >= z else '一珠を%dつ入れてから，五珠を払う（5の補数）' % (5 - z)
    return '五珠を払う' if z == 5 else '一珠を%dつ払ってから，五珠を払う' % (z - 5)


def _add_small(x, z):
    """How to put z (1..9) on a column that shows x (x + z <= 9)."""
    if z < 5:
        return '一珠を%dつ入れる' % z if x % 5 + z <= 4 else '五珠を入れて，一珠を%dつ払う（5の補数）' % (5 - z)
    return '五珠を入れる' if z == 5 else '五珠と一珠%dつを入れる' % (z - 5)


def technique(cur, y, place, op_, n):
    """(name, how) for adding / subtracting y at a place of the board value cur."""
    ds = digits_of(cur, n)
    col = n - 1 - place
    x = ds[col]
    left = ds[col - 1] if col > 0 else None
    if op_ == 'add':
        if x + y <= 9:
            if y < 5 and x % 5 + y > 4:
                return '5の補数（%dの補数は%d）' % (y, 5 - y), '五珠を入れて，一珠を%dつ払う' % (5 - y)
            return '直接', _add_small(x, y)
        z = 10 - y
        how = '%s（%dを払う）→ 左の位に1を入れる' % (_sub_small(x, z), z)
        if left == 9:
            how += '（左の位も9なので，さらに左へ繰り上がる）'
        elif left == 4:
            how += '（左の位は五珠を入れて一珠を4つ払う）'
        return '10の補数（%dの補数は%d）' % (y, z), how
    if x >= y:
        if y < 5 and x % 5 < y:
            return '5の補数（%dの補数は%d）' % (y, 5 - y), '一珠を%dつ入れてから，五珠を払う' % (5 - y)
        return '直接', _sub_small(x, y)
    z = 10 - y
    pre = '左の位から1を払う'
    if left == 0:
        pre += '（左の位も0なので，さらに左から借りる）'
    elif left == 5:
        pre += '（左の位は一珠を4つ入れて五珠を払う）'
    return '10の補数（%dの補数は%d）' % (y, z), '%s → この位に%dを入れる：%s' % (pre, z, _add_small(x, z))


def plan(p, n):
    """The steps of one problem p = {'a', 'b', 'op', 'ans'}."""
    if p['op'] == 'mul':
        return plan_mul(p, n)
    if p['op'] == 'div':
        return plan_div(p, n)
    if p['op'] == 'put':                                # 入門 #0 (v7): ご破算, then put the number
        return [{'kind': 'clear', 'target': 0, 'title': 'そろばんを払う（ご破算）', 'tech': '', 'how': CLEAR_HOW},
                {'kind': 'set', 'target': p['a'], 'title': '%d を置く' % p['a'], 'tech': '',
                 'how': '上の位から順に置く'}]
    steps = [{'kind': 'clear', 'target': 0, 'title': 'そろばんを払う（ご破算）', 'tech': '', 'how': CLEAR_HOW},
             {'kind': 'set', 'target': p['a'], 'title': '%d を置く' % p['a'], 'tech': '',
              'how': '上の位から順に置く'}]
    cur = p['a']
    bd = digits_of(p['b'], n)
    for col, y in enumerate(bd):
        if y == 0:
            continue
        place = n - 1 - col
        tgt = cur + y * 10 ** place if p['op'] == 'add' else cur - y * 10 ** place
        name, how = technique(cur, y, place, p['op'], n)
        steps.append({'kind': p['op'], 'col': col, 'place': place, 'digit': y, 'target': tgt,
                      'title': ('%sに %d を足す' if p['op'] == 'add' else '%sから %d を引く') % (PLACES[place], y),
                      'tech': name, 'how': how})
        cur = tgt
    return steps


def problems(count, seed, mode, digits=3, mul=(2, 1), div=(2, 1), remainder=False, mulorder=None):
    """count problems with operands of `digits` digits (3 = the 4-column version).
    mode add / sub / mix as before (the same problems for the same seed); mul, div and all (the four
    operations mixed) are the 四則演算 extension: mul = (かけられる数, かける数) digits, div = (わられる数,
    わる数) digits, remainder = わり算 may leave a remainder, mulorder = the order of the 九九."""
    if mode in ('mul', 'div', 'all'):
        return _problems4(count, seed, mode, digits, mul, div, remainder, mulorder or MUL_ORDER)
    rng = random.Random(seed)
    lo, hi = 10 ** (digits - 1), 10 ** digits - 1
    out = []
    for _ in range(count):
        kind = mode if mode in ('add', 'sub') else rng.choice(['add', 'sub'])
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        if kind == 'sub' and a < b:
            a, b = b, a
        out.append({'a': a, 'b': b, 'op': kind, 'ans': a + b if kind == 'add' else a - b})
    return out


# ---- 四則演算 (2026-11-24): かけ算とわり算 --------------------------------------------------------------
# かけ算 = 両落とし (the user, 2026-11-24: 「いったん現代のもので両落としのみの指導を」): nothing is put on
#   the board but the 九九 answers; every 九九 answer is 2 digits ('04' for 4), its ones digit in the
#   column of the place value of the two digits (20 x 80 -> 16 in the 千 and 百 columns).  The answer ends
#   in the last column.  Two orders are taught (both from the head digits):
#   B 'kakeru' (used, the user's choice 2026-11-24 「Bに変えてください」): for each digit of the かける数, the
#     かけられる数's digits one after the other - 27 x 82: 2x8, 7x8, 2x2, 7x2; each next 九九 one column
#     right, the next かける数 digit starts one column right of where the one before started.  As coeteco.jp
#     (36 x 24: 3x2, 6x2, 3x4, 6x4).
#   A 'kakerareru' (config Mulorder): for each digit of the かけられる数, the かける数's digits - 27 x 82: 2x8,
#     2x2, 7x8, 7x2.  As よみかきそろばんくらぶ (12 x 34: 1x3, 1x4, 2x3, 2x4), まなぶてらす (782 x 58: 7x5, 7x8,
#     8x5 ...; the first answer from the 5th column = 3 + 2 digits) and たかなし珠算教室 (245 x 789: 2x7,
#     2x8, 2x9, 4x7 ...).
# (v4 also had the 片落とし of 文部科学省「参考資料２ 珠算編」, behind the config switch Mulmethod, which was
# off; 珠算システムv5 leaves it out.)
# わり算: the order and the places are those of 文部科学省「参考資料２ 珠算編」(2024; わり算 pp. 53-65):
#   わり算  put the わられる数 on the board; from the left: たてる (put) a digit of the answer, then take
#           たてた数 x わる数 (九九) away.  The digit goes 2 columns left of the head of what is left when it
#           can be divided (割れる: the head is at least the わる数's head) and just left of it otherwise.
#           The tens of the 九九 answer comes off the column just right of the digit put; with a 2-digit
#           わる数 the 2nd 九九 one column further right.  The answer's ones = the わられる数's ones -
#           (digits of the わる数 + 1) columns.
# Here a かけ算's answer ends in the last (rightmost) column and the わられる数 is put at the right end, so
# the board reads the answer (かけ算) or the quotient x 10^(digits of the わる数 + 1) + the remainder (わり算).
# Every step changes one column (and its carries), so the add / subtract machinery above (technique,
# moves, order_moves, the guard) works for them unchanged.
OP_SIGN = {'add': '+', 'sub': '−', 'mul': '×', 'div': '÷'}
OP_NAME = {'add': '足し算', 'sub': '引き算', 'mix': '足し算・引き算', 'mul': 'かけ算', 'div': 'わり算',
           'all': '四則まぜる', 'intro': '入門'}
# 'intro' (v7, 2026-12-03): the beginner lessons #0-#5 of soroban/lessons.py (config Lesson, keys 0-5)
OPERATIONS = ['intro', 'add', 'sub', 'mix', 'mul', 'div', 'all']  # the order of the key [o]
MUL_ORDER = 'kakeru'                                               # 両落とし: B (see above); 'kakerareru' = A
MUL_ORDER_NAME = {'kakeru': 'かける数の数字ごと', 'kakerareru': 'かけられる数の数字ごと'}


def _rel(k, side):
    """'すぐ右', '2つ右', 'すぐ左', ..."""
    return ('すぐ' if k == 1 else '%dつ' % k) + side


def answer_ones(p, n):
    """The column of the answer's ones digit (0 = leftmost)."""
    if p['op'] == 'div':
        return n - 2 - len(str(p['b']))
    return n - 1


def answer_board(p, n):
    """What the board shows when the problem is done."""
    if p['op'] == 'div':
        q, r = divmod(int(p['a']), int(p['b']))
        return q * 10 ** (len(str(p['b'])) + 1) + r
    return int(p['ans'])


def answer_text(p):
    if p['op'] == 'div' and p.get('rem'):
        return '%d あまり %d' % (p['ans'], p['rem'])
    return '%d' % p['ans']


# 九九 as children say it (2026-12-06, かけ算 shown as in the user's pictures: 「にしがはち」 - the が of a one-digit
# answer is its 0 on the abacus).  (head, answer); an answer below 10 is said with が before it.
_KUKU_NUM = {1: 'いん', 2: 'に', 3: 'さん', 4: 'し', 5: 'ご', 6: 'ろく', 7: 'しち', 8: 'はち', 9: 'く'}
_KUKU_HEAD = {(2, 2): 'ににん', (3, 3): 'さざん', (3, 6): 'さぶろく', (3, 8): 'さんぱ', (5, 9): 'ごっく', (6, 9): 'ろっく',
              (8, 8): 'はっぱ', (8, 9): 'はっく', (4, 8): 'しは', (5, 8): 'ごは', (6, 8): 'ろくは', (7, 8): 'しちは',
              (9, 8): 'くは'}
_KUKU_SECOND = {1: 'いち', 2: 'に', 3: 'さん', 4: 'し', 5: 'ご', 6: 'ろく', 7: 'しち', 8: 'はち', 9: 'く'}
_KUKU_ANS = {10: 'じゅう', 12: 'じゅうに', 14: 'じゅうし', 15: 'じゅうご', 16: 'じゅうろく', 18: 'じゅうはち', 20: 'にじゅう',
             21: 'にじゅういち', 24: 'にじゅうし', 25: 'にじゅうご', 27: 'にじゅうしち', 28: 'にじゅうはち', 30: 'さんじゅう',
             32: 'さんじゅうに', 35: 'さんじゅうご', 36: 'さんじゅうろく', 40: 'しじゅう', 42: 'しじゅうに', 45: 'しじゅうご',
             48: 'しじゅうはち', 49: 'しじゅうく', 54: 'ごじゅうし', 56: 'ごじゅうろく', 63: 'ろくじゅうさん', 64: 'ろくじゅうし',
             72: 'しちじゅうに', 81: 'はちじゅういち'}
_KUKU_ONE = {1: 'いち', 2: 'に', 3: 'さん', 4: 'し', 5: 'ご', 6: 'ろく', 7: 'しち', 8: 'はち', 9: 'く'}


def kuku_words(d, m):
    """How d × m is said in 九九: (head, 'が' or '', answer), e.g. (2, 4) -> ('にし', 'が', 'はち'),
    (6, 8) -> ('ろくは', '', 'しじゅうはち'); None for a 0."""
    if not (1 <= d <= 9 and 1 <= m <= 9):
        return None
    head = _KUKU_HEAD.get((d, m)) or (_KUKU_NUM[d] + _KUKU_SECOND[m])
    prod = d * m
    if prod < 10:
        return head, 'が', _KUKU_ONE[prod]
    return head, '', _KUKU_ANS[prod]


def plan_mul(p, n):
    """The steps of a かけ算 by 両落とし: only the 九九 answers go on the board (see the comment above)."""
    a, b = int(p['a']), int(p['b'])
    sa, sb = str(a), str(b)
    if len(sa) + len(sb) > n:
        raise ValueError('%d × %d does not fit on %d columns' % (a, b, n))
    cur = 0
    steps = [{'kind': 'clear', 'target': 0, 'title': 'そろばんを払う（ご破算）', 'tech': '', 'how': CLEAR_HOW}]
    by_kakeru = p.get('order', MUL_ORDER) != 'kakerareru'
    if by_kakeru:                                        # B: each かける数 digit times the かけられる数's digits
        pairs = [(i, j) for j in range(len(sb)) for i in range(len(sa))]
    else:                                                # A: each かけられる数 digit times the かける数's digits
        pairs = [(i, j) for i in range(len(sa)) for j in range(len(sb))]
    last, row_first = None, {}                           # the 九九 shown last, the first one of each row
    for i, j in pairs:
        d, m = int(sa[i]), int(sb[j])
        pa, pb = len(sa) - 1 - i, len(sb) - 1 - j       # their place values (0 = ones)
        # where this row's first 九九 starts (the left index finger): its tens column
        row, row_col = (j, n - 2 - (len(sa) - 1 + pb)) if by_kakeru else (i, n - 2 - (pa + len(sb) - 1))
        prod = d * m
        pw = pa + pb                                     # the place of the 九九 answer's ones digit
        if prod == 0:
            continue                                     # 0 x 8 = 00: nothing to put
        # where this 九九's answer starts (its tens, '0' included as in '04'), told from the 九九 before it:
        # the one before in the row, or for a row's first 九九 the first one of the row before - each is
        # one column further right when no 九九 was left out for a 0
        kuku_col = n - 2 - pw
        before = [r for r in row_first if r < row]      # rows of 0s (x 80: the x 0 row) are left out
        ref = (row_first[max(before)] if before else None) if row not in row_first else last
        kuku_ref = '%s の %d けた右' % (ref[0], kuku_col - ref[1]) if ref and kuku_col > ref[1] else None
        last = ('%d×%d' % (d, m), kuku_col)
        row_first.setdefault(row, last)
        for k, y in ((n - 2 - pw, prod // 10), (n - 1 - pw, prod % 10)):
            if y == 0:
                continue
            place = n - 1 - k
            tgt = cur + y * 10 ** place
            name, how = technique(cur, y, place, 'add', n)
            steps.append({'kind': 'add', 'op': 'mul', 'role': 'product', 'col': k, 'place': place, 'digit': y,
                          'target': tgt, 'ai': i, 'bi': j, 'row': row, 'row_col': row_col,
                          'kuku_col': kuku_col, 'kuku_ref': kuku_ref,
                          'title': '%d×%d＝%02d：%sに %d を足す' % (d, m, prod, PLACES[place], y),
                          'tech': name,
                          'how': '%d×%d＝%02d の%s %d を%sに足す：%s' % (
                              d, m, prod, '十の位の数' if place == pw + 1 else '一の位の数', y,
                              PLACES[place], how)})
            cur = tgt
    return steps


def _estimate(w, b):
    """The digit of the answer as it is found: w (what is left, from its head) divided by b; with a
    2-digit b only the heads are compared (w's head, or its first 2 digits when the head is smaller than
    b's head, divided by b's head).  -> (what is divided, e.g. '7÷2', the digit it gives)"""
    sw, sb = str(w), str(b)
    if len(sb) == 1:
        return '%d÷%d' % (w, b), min(9, w // b)
    if len(sw) < len(sb):
        return '', 0
    look = int(sw[0]) if len(sw) == len(sb) else int(sw[:2])
    return '%d÷%d' % (look, int(sb[0])), min(9, look // int(sb[0]))


def quotient_digits(p):
    """The long division as taught, left to right: [(power, digit, w, look, estimate)]; w = what is left
    of the わられる数 above that power (the digit is w // b)."""
    a, b = int(p['a']), int(p['b'])
    qa = a // b
    out, rem = [], a
    for pw in range(len(str(qa)) - 1, -1, -1):
        q = (qa // 10 ** pw) % 10
        w = rem // 10 ** pw
        look, est = _estimate(w, b)
        out.append((pw, q, w, look, est))
        rem -= q * b * 10 ** pw
    return out


def needs_correction(p):
    """True when a digit found from the heads is too big (商の修正, わり算(2) of the textbook): this
    version does not coach that, so the problems avoid it."""
    return p['op'] == 'div' and any(est != q for _, q, _, _, est in quotient_digits(p))


def plan_div(p, n):
    """The steps of a わり算 (the わられる数 is on the board, the わる数 only on the screen)."""
    a, b = int(p['a']), int(p['b'])
    sb = str(b)
    qo = answer_ones(p, n)                               # the answer's ones digit
    qa = a // b
    if qo - (len(str(qa)) - 1) < 0 or len(str(a)) > n or a < b:
        raise ValueError('%d ÷ %d does not fit on %d columns' % (a, b, n))
    cur = a
    steps = [{'kind': 'clear', 'target': 0, 'title': 'そろばんを払う（ご破算）', 'tech': '', 'how': CLEAR_HOW},
             {'kind': 'set', 'target': cur, 'title': 'わられる数 %d を置く（一の位は右はし）' % a, 'tech': '',
              'how': '上の位から順に置く。一の位は右はし（答えの一の位は，そこから %d けた左）' % (len(sb) + 1)}]
    for pw, q, w, look, est in quotient_digits(p):
        if q == 0:
            continue
        cq = qo - pw                                     # where the digit goes
        head = n - 1 - pw - (len(str(w)) - 1)            # the head of what is left
        ref = str(w)[:1] if head - cq == 2 else str(w)[:2]
        where = '%s の%s' % (ref, _rel(head - cq, '左'))
        place = n - 1 - cq
        tgt = cur + q * 10 ** place
        name, how = technique(cur, q, place, 'add', n)
        if est == q:
            title = '%s %s %d をたてる（%s）' % (look, 'で' if len(sb) == 1 else 'とみて', q, where)
            why = '%s で %d。%sに %d をたてる' % (look, q, where, q)
        else:                                            # not in the problems made here (needs_correction)
            title = '%d をたてる（%s）' % (q, where)
            why = '%s とみると %d だが，ひけないので %d をたてる。%sに置く' % (look, est, q, where)
        steps.append({'kind': 'add', 'op': 'div', 'role': 'quotient', 'col': cq, 'place': place, 'digit': q,
                      'target': tgt, 'bi': 0, 'ones_col': qo, 'title': title, 'tech': name,
                      'how': '%s：%s' % (why, how)})
        cur = tgt
        for j, bc in enumerate(sb):                      # たてた数 x the わる数, from its highest digit
            m = int(bc)
            prod = q * m
            for k, y in ((cq + 1 + j, prod // 10), (cq + 2 + j, prod % 10)):
                if y == 0:
                    continue
                place = n - 1 - k
                tgt = cur - y * 10 ** place
                name, how = technique(cur, y, place, 'sub', n)
                steps.append({'kind': 'sub', 'op': 'div', 'role': 'subtract', 'col': k, 'place': place, 'digit': y,
                              'target': tgt, 'bi': j, 'ones_col': qo,
                              'title': '%d×%d＝%d：%d の%sから %d を引く' % (q, m, prod, q, _rel(k - cq, '右'), y),
                              'tech': name, 'how': '%d×%d＝%d の %d を引く：%s' % (q, m, prod, y, how)})
                cur = tgt
    return steps


def check_plan(p, n=None):
    """'' when the plan of p is sound - every step changes the board, the boards fit on the abacus, the
    last one is the answer - else what is wrong.  A board may come again later (2 x 3: taking the 2 away
    leaves 0, as after the ご破算; 102 ÷ 2: 1 is taken from a column and then put back there as the
    answer's digit); the coach does not count a step as done while the board is as the step began."""
    n = n or len(str(p['a'])) + len(str(p['b'])) + 3
    try:
        steps = plan(p, n)
    except ValueError as e:
        return str(e)
    ts = [s['target'] for s in steps]
    if any(t < 0 or t >= 10 ** n for t in ts):
        return 'a board off the abacus'
    if any(x == y for x, y in zip(ts, ts[1:])):
        return 'a step that changes nothing'
    if ts[-1] != answer_board(p, n):
        return 'ends at %d, not %d' % (ts[-1], answer_board(p, n))
    return ''


def _number(rng, d):
    """A random d-digit number; one digit = 2..9 (x 1 and ÷ 1 teach nothing)."""
    return rng.randint(2, 9) if d == 1 else rng.randint(10 ** (d - 1), 10 ** d - 1)


def _mul_problem(rng, da, db, order=None):
    p = None
    for _ in range(200):
        a, b = _number(rng, da), _number(rng, db)
        p = {'a': a, 'b': b, 'op': 'mul', 'ans': a * b, 'order': order or MUL_ORDER}
        if not check_plan(p):
            break
    return p


def _div_problem(rng, da, db, remainder):
    """da-digit ÷ db-digit; without remainder unless asked; never one that needs 商の修正."""
    first = None
    for _ in range(400):
        b = _number(rng, db)
        if remainder:
            lo = max(10 ** (da - 1), b)
            if lo > 10 ** da - 1:
                continue
            a = rng.randint(lo, 10 ** da - 1)
        else:
            qlo, qhi = max(1, -(-10 ** (da - 1) // b)), (10 ** da - 1) // b
            if qlo > qhi:
                continue
            a = b * rng.randint(qlo, qhi)
        q, r = divmod(a, b)
        p = {'a': a, 'b': b, 'op': 'div', 'ans': q, 'rem': r}
        first = first or p
        if not needs_correction(p) and not check_plan(p):
            return p
    return first


def _problems4(count, seed, mode, digits, mul, div, remainder, mulorder=None):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        kind = mode if mode in ('mul', 'div') else rng.choice(['add', 'sub', 'mul', 'div'])
        if kind in ('add', 'sub'):
            lo, hi = 10 ** (digits - 1), 10 ** digits - 1
            a, b = rng.randint(lo, hi), rng.randint(lo, hi)
            if kind == 'sub' and a < b:
                a, b = b, a
            out.append({'a': a, 'b': b, 'op': kind, 'ans': a + b if kind == 'add' else a - b})
        elif kind == 'mul':
            out.append(_mul_problem(rng, int(mul[0]), int(mul[1]), mulorder))
        else:
            out.append(_div_problem(rng, int(div[0]), int(div[1]), bool(remainder)))
    return out


# ---- 毎回ちがう問題 (2026-11-25) ------------------------------------------------------------------------
# The user: 「システムの問題をランダムにできないでしょうか？ … 一応整合性のある問題を作成はしてほしい」.
# config Randomproblems = true: each start draws a new seed (new_seed, from the OS's random source) and
# random_problems makes the set from it - a new set each time, which the seed in session.json makes again.
# Every problem of the set
#   - fits on the abacus and plays through to its answer (check_plan on the real number of columns);
#   - is not in the set twice (unless the sizes have too few problems, e.g. 1 桁 + 1 桁 99 times);
#   - 引き算: the answer is not 0; わり算: never one that needs 商の修正 (as before).
# The set as a whole: mix / all take the operations in turns (in a shuffled order), and of a few drawn
# problems the one whose techniques (直接 / 5の補数 / 10の補数) were seen least so far is taken, so a
# set is not all 直接.  The fixed sets (Randomproblems = false: problems() with the Seed) are unchanged.
TECH_KINDS = ('d', '5', '10')                    # 直接, 5の補数, 10の補数


def new_seed():
    """A new seed for random_problems: 1 .. 999999 (short enough to read off session.json)."""
    return random.SystemRandom().randrange(1, 1000000)


def tech_kinds(p, n):
    """The techniques of p's steps on n columns: 'd' 直接, '5' 5の補数, '10' 10の補数."""
    out = []
    for s in plan(p, n):
        t = s.get('tech') or ''
        if t:
            out.append('10' if t.startswith('10の補数') else '5' if t.startswith('5の補数') else 'd')
    return out


def _draw(rng, kind, digits, mul, div, remainder, mulorder):
    """One problem of kind, of the sizes asked."""
    if kind in ('add', 'sub'):
        lo, hi = 10 ** (digits - 1), 10 ** digits - 1
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        if kind == 'sub' and a < b:
            a, b = b, a
        return {'a': a, 'b': b, 'op': kind, 'ans': a + b if kind == 'add' else a - b}
    if kind == 'mul':
        a, b = _number(rng, int(mul[0])), _number(rng, int(mul[1]))
        return {'a': a, 'b': b, 'op': 'mul', 'ans': a * b, 'order': mulorder or MUL_ORDER}
    return _div_problem(rng, int(div[0]), int(div[1]), bool(remainder))


def sound_problem(p, n):
    """True when p can be coached on n columns: it fits and plays through to its answer, a 引き算 does
    not end at 0, a わり算 needs no 商の修正."""
    if not p or check_plan(p, n):
        return False
    if p['op'] == 'sub' and p['a'] == p['b']:
        return False
    return not needs_correction(p)


def random_problems(count, seed, mode, n, digits=3, mul=(2, 1), div=(2, 1), remainder=False, mulorder=None,
                    pick=6):
    """count problems for n columns from seed (the same seed gives the same set); see above."""
    rng = random.Random(seed)
    kinds = {'mix': ['add', 'sub'], 'all': ['add', 'sub', 'mul', 'div']}.get(mode, [mode])
    order = []
    while len(order) < count:
        block = list(kinds)
        rng.shuffle(block)
        order += block
    out, seen, used = [], set(), dict.fromkeys(TECH_KINDS, 0)
    for kind in order[:count]:
        cands, spare = [], None
        for _ in range(60 * pick):
            p = _draw(rng, kind, digits, mul, div, remainder, mulorder)
            if not sound_problem(p, n):
                continue
            spare = spare or p
            key = (p['op'], p['a'], p['b'])
            if key in seen or any(key == (c['op'], c['a'], c['b']) for c in cands):
                continue
            cands.append(p)
            if len(cands) >= pick:
                break
        if not cands:                            # every problem of these sizes is in the set already
            if spare is None:
                raise ValueError('no %s problem of these sizes can be coached on %d columns' % (kind, n))
            cands = [spare]
        kinds_of = [tech_kinds(c, n) for c in cands]
        best = max(range(len(cands)), key=lambda i: (sum(1.0 / (1 + used[k]) for k in set(kinds_of[i])),
                                                     rng.random()))
        p = cands[best]
        for k in kinds_of[best]:
            used[k] += 1
        seen.add((p['op'], p['a'], p['b']))
        out.append(p)
    return out


def bead_boxes(d, n_col_rows):
    """Slot index ranges of the beads in a column showing d: heaven slot, earth slots (s2..s6)."""
    h, k = beads(d)
    heaven = 1 if h else 0
    earth = list(range(2, 2 + k)) + list(range(3 + k, 7))
    return heaven, earth


def move_slots(d0, part, direction, count):
    """(slots the moving beads are in now, slots they go to) for one move in a column showing d0."""
    h, k = beads(d0)
    if part == 'heaven':
        return ([1], [0]) if h else ([0], [1])
    if direction == 'in':                       # the beads just below the gap go up by one slot
        now = list(range(3 + k, 3 + k + count))
        return now, [s - 1 for s in now]
    now = list(range(2 + k - count, 2 + k))     # the beads just above the gap go down by one slot
    return now, [s + 1 for s in now]



# ---- 珠算システムv5 (2026-12-01): 間違いの判定 -----------------------------------------------------------------
# The user: 「違う珠の動きをしたときに指導してくれるように」, then 「違ったときに間違いと指導できるように」 with the
# rule 「区切り以外は間違い」.  A board read with the hands away (an operation completed) is judged in the step
# (judge_board):
#   done    the step's target
#   start   as the step began - nothing moved yet
#   pause   a 区切り: the first groups of the step's moves (in the taught order) complete, the others not begun
#           - work in progress, no mistake (「途中：次は ②…」)
#   range   beads outside what the step can move (check_board, below): put them back first
#   order   the beads are right, but a later move was begun before an earlier one was finished
#           (3 + 2: the 一珠 払った before the 五珠 was 入れた)
#   short   the move being made was stopped part way (3 + 2: 2 of the 3 一珠 払った; 6-9 を置く: the 五珠
#           without the 一珠 it is pinched with)
# range, order and short are 間違い.
# check_board: the step's moves take each part of each column (the 五珠, the 一珠) one way only (moves() is
# the net change of each part).  So each part may be anywhere between how it was at the start of the step
# and how it must be at its end; a part outside that range was moved the wrong way:
#   'col'   a column the step does not touch at all            「十の位は動かしません」, or when it is next to
#           a column of the step that was not touched yet       「十の位ではなく，一の位です」(位取りのまちがい)
#   'part'  the part that must stay while the other one moves  「一の位の五珠は動かしません」
#   'back'  moved the other way                                「一の位の一珠は払います」
#   'over'  went past its goal (only 一珠 can)                 「一の位の一珠を1つ入れすぎました」
# The fix puts each such part back to the nearest end of its range (where it started, or its goal); from
# that board the step goes on as planned.
PART_NAME = {'heaven': '五珠', 'earth': '一珠'}
WAY_DO = {'in': '入れます', 'out': '払います'}
WAY_OVER = {'in': '入れすぎました', 'out': '払いすぎました'}


def part_values(d):
    """{'heaven': 1 when the 五珠 is down at the beam, 'earth': the 一珠 up at the beam} of a column showing d."""
    return {'heaven': 1 if d >= 5 else 0, 'earth': d % 5}


def check_board(start, target, cur, n):
    """The parts of the board cur that a step from start to target cannot have moved that way.
    -> (wrong, fix)
       wrong  [{'col', 'part', 'kind', 'way', 'extra', 'near'}]: kind 'col' / 'part' / 'back' / 'over' (see
              above), way the way the part goes in this step ('in' / 'out', None when it stays), extra how
              many beads too far, near (kind 'col') the one column of the step next to it that is still as
              it was at the start, else None
       fix    the board with those parts put back (= cur when nothing is wrong)"""
    ds, dt, dc = digits_of(start, n), digits_of(target, n), digits_of(cur, n)
    untouched = [k for k in range(n) if ds[k] != dt[k] and dc[k] == ds[k]]
    wrong, fix = [], []
    for c in range(n):
        s, t, x = part_values(ds[c]), part_values(dt[c]), part_values(dc[c])
        y = dict(x)
        for part in ('heaven', 'earth'):
            lo, hi = min(s[part], t[part]), max(s[part], t[part])
            if lo <= x[part] <= hi:
                continue
            y[part] = min(max(x[part], lo), hi)
            way = None if s[part] == t[part] else ('in' if t[part] > s[part] else 'out')
            if ds[c] == dt[c]:
                kind = 'col'
            elif way is None:
                kind = 'part'
            elif (x[part] - s[part]) * (t[part] - s[part]) < 0:
                kind = 'back'
            else:
                kind = 'over'
            near = [k for k in untouched if abs(k - c) == 1] if kind == 'col' else []
            wrong.append({'col': c, 'part': part, 'kind': kind, 'way': way, 'extra': abs(x[part] - y[part]),
                          'near': near[0] if len(near) == 1 else None})
        fix.append(5 * y['heaven'] + y['earth'])
    return wrong, int(''.join(str(d) for d in fix))


def wrong_text(wrong, name, most=2):
    """The wrong parts in words (name(col) -> '十の位'), one phrase each, a column with nothing to do in the
    step only once: '十の位は動かしません' ('十の位ではなく，一の位です' next to the column that was meant),
    '一の位の一珠は払います', ...  At most `most`, then 'ほか N か所'."""
    out, seen = [], set()
    for w in sorted(wrong, key=lambda w: (w['col'], w['part'] != 'heaven')):
        c = w['col']
        if w['kind'] == 'col':
            if c not in seen:
                seen.add(c)
                if w.get('near') is not None:
                    out.append('%sではなく，%sです' % (name(c), name(w['near'])))
                else:
                    out.append('%sは動かしません' % name(c))
            continue
        pn = PART_NAME[w['part']]
        if w['kind'] == 'part':
            out.append('%sの%sは動かしません' % (name(c), pn))
        elif w['kind'] == 'back':
            out.append('%sの%sは%s' % (name(c), pn, WAY_DO[w['way']]))
        else:
            out.append('%sの%sを%dつ%s' % (name(c), pn, w['extra'], WAY_OVER[w['way']]))
    if len(out) > most:
        return '、'.join(out[:most]) + '　ほか %d か所' % (len(out) - most)
    return '、'.join(out)


def fix_groups(cur, fix, n):
    """[(number, [moves])] that put the board back from cur to fix: column by column from the left, in a
    column 入れる before 払う; a 五珠 and 一珠 going in together share a number (つまむ), as in a step."""
    out = []
    for num, m in numbered(order_moves(moves(cur, fix, n), {'kind': 'set'})):
        if out and out[-1][0] == num:
            out[-1][1].append(m)
        else:
            out.append((num, [m]))
    return out


def step_progress(start, cur, st, n):
    """[(number, moves, done, total)] for the step's groups of moves in the taught order: how many beads of each
    group the board cur has moved since start (done), of how many (total).  For a board without wrong parts."""
    ds, dc = digits_of(start, n), digits_of(cur, n)
    out = []
    for num, ms in groups(start, st, n):
        k = sum(min(abs(part_values(dc[c])[part] - part_values(ds[c])[part]), cnt) for c, part, _, cnt in ms)
        out.append((num, ms, k, sum(m[3] for m in ms)))
    return out


def judge_board(start, target, cur, st, n):
    """How a board read with the hands away stands in the step from start to target (see above).
    -> {'kind': done / start / pause / range / order / short,
        'wrong', 'fix'   (range) the wrong parts and the board with them put back (check_board),
        'group'          (pause, order, short) (number, moves) of the first group not finished - the one to do
                         next, the one that should have come first, the one stopped part way,
        'left'           (short) [moves] still to do of that group}"""
    out = {'kind': 'done', 'wrong': [], 'fix': cur, 'group': None, 'left': []}
    if cur == target:
        return out
    wrong, fix = check_board(start, target, cur, n)
    if wrong:
        out.update(kind='range', wrong=wrong, fix=fix)
        return out
    ds, dc = digits_of(start, n), digits_of(cur, n)
    prog = step_progress(start, cur, st, n)
    for i, (num, ms, k, total) in enumerate(prog):
        if k >= total:
            continue
        out['group'] = (num, ms)
        if any(k2 > 0 for _, _, k2, _ in prog[i + 1:]):
            out['kind'] = 'order'
        elif k > 0:
            out['kind'] = 'short'
            for c, part, way, cnt in ms:
                rest = cnt - min(abs(part_values(dc[c])[part] - part_values(ds[c])[part]), cnt)
                if rest:
                    out['left'].append((c, part, way, rest))
        else:
            out['kind'] = 'pause' if i > 0 else 'start'
        return out
    return out


def left_text(left, name):
    """The moves still to do of a group stopped part way: '一の位の一珠をあと1つ払います', '一の位の五珠も入れます',
    '一の位の五珠と，あと一珠2つを入れます' (both parts of one column in one phrase)."""
    out, cols = [], []
    for c, part, way, cnt in left:
        if c not in cols:
            cols.append(c)
    for c in cols:
        ms = {m[1]: m for m in left if m[0] == c}
        h, e = ms.get('heaven'), ms.get('earth')
        if h and e:
            out.append('%sの五珠と，あと一珠%dつを%s' % (name(c), e[3], WAY_DO[e[2]]))
        elif e:
            out.append('%sの一珠をあと%dつ%s' % (name(c), e[3], WAY_DO[e[2]]))
        else:
            out.append('%sの五珠も%s' % (name(c), WAY_DO[h[2]]))
    return '、'.join(out)


def group_words(ms, name, n):
    """'一の位の五珠を入れる' for a group of moves (name(col) -> '一の位')."""
    return '%sの%s' % (name(ms[0][0]), group_text(ms, n)[1])
