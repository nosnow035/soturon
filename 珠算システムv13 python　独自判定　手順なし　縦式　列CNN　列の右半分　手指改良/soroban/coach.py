"""The AR coaching session (珠算システムv3: /project1/abacus_coach, DAT 'logic', the part below
"TouchDesigner side", as in 珠算システムv4 python　四則演算).  The texts of the screen go into self.view
(render.py draws them), the camera crop into self.crop, the state into self.S.

A problem is split into the steps a soroban teacher would use:
  払う (ご破算) -> a を置く -> b を上の位から1桁ずつ足す / 引く   (かけ算: 両落とし, わり算: see coach_plan)
A step is done when a reading with the hands away equals its target; then the next one starts.
珠算システムv8 独自判定 (2026-12-03): only the user's own judgement - the guard (the flowchart: no hand in
the ROI and no hidden marker for GUARD_SETTLE, then the whole board is believed) and 列ごとの離脱 (v6).
The prior study's operation-completion detection (hand gone from the ROI for Completems) is not in v8.
The last step done = the board shows the answer = the 正解 stamp, then the next problem.
Guard (the user's flowchart): while one AR marker is hidden or a hand is over the board, only the
columns being coached are read, the others keep their value, and nothing is judged.

珠算システムv5 (2026-12-01): 間違いの指導 (「違う珠の動きをしたときに指導」, 「区切り以外は間違い」).  A reading with
the hands away (an operation completed) that is not the step's goal is judged (coach_plan.judge_board):
  途中   at a 区切り - the first moves of the step done, the others not begun: a note says what is next
  間違い beads outside what the step can move (a column it does not touch, a part that must stay, the
         other way, too many: the arrows put them back), a move stopped part way (あと N つ), or moves in
         another order than taught (順番) - said in orange under the title, with an orange frame round
         the column on the drawn abacus and on the camera; the arrows show how to put it right.
間違い is said only after the same board was read twice in a row (WRONG_REPEAT), never while a hand is
over the board; put right, the orange goes at once (also with the hand still there).
Log: coach/<timestamp>/log.csv (new rows: wrong with range / short / order, fixed), session.json,
events.csv (every row of the detector's event log during the session).

v10 手指改良 (2026-12-10): 親指・人差し指の判定 in 2D (soroban/finger_check.py, config Fingercheck): every
move of a step gets the finger that pushed its beads (the thumb tip or the index tip nearer the push path,
frame by frame) once the board shows it done.  Shown under the title with a frame round the finger
legend's line (show), and written to log.csv (rows 'finger') and fingers.csv.  It never stops a step.
"""
import csv
import json
import os
import random
import time

import numpy as np

from . import abacus_lib, finger_check, lessons, path, slot_reader
from . import fingers as fingers_mod
from .coach_plan import kuku_words
from .coach_plan import (DONE_S, GUARD_SETTLE, HEADER, MARGIN_COLUMNS, MUL_ORDER, MUL_ORDER_NAME, OP_NAME, OP_SIGN,
                         OPERATIONS, PLACE1, STAMP_S, STEADY_CONF, answer_ones, answer_text, circled,
                         coached_columns, column_release, covered_columns, digits_of, fix_groups,
                         groups,
                         guard_risk, GUARD_CONF, GUARD_REPEAT, HAND_PAD,
                         guard_update, group_words, judge_board, left_text, new_seed, plan, problems,
                         random_problems, renumber, wrong_text, PART_NAME)

STAMP_PATH = path('assets', 'stamp_seikai.png')
VERSION_TEXT = 'AR 指導モード（珠算システム v11 Python版・独自判定・手順なし・列CNN・手指改良・列の右半分）'          # 「手順なし」 folder
VERSION_TEXT_SILENT = 'AR 指導モード（珠算システム v11 Python版・独自判定・間違い指摘なし・手順なし・列CNN・手指改良・列の右半分）'

WHITE_RGB = (0.95, 0.96, 0.97)
START_RGB = (0.45, 0.74, 1.0)                    # 四則演算: where to start (blue)
WRONG_RGB = (1.0, 0.55, 0.16)                    # v5: 間違い (orange)
FINGER_OK_RGB = (0.24, 0.86, 0.52)               # v10: 親指・人差し指の判定 - the right finger (green)
SHORT_LEGEND = '緑：入れる　桃：払う　同じ番号：同時につまむ'
WRONG_LEGEND = 'オレンジの枠：間違えたところ　矢印で直す'
WRONG_HOW = {'range': 'オレンジの枠の中を，矢印のとおりにもどしましょう',
             'short': 'オレンジの枠の中を，矢印のとおりに動かしましょう',
             'order': 'このまま矢印のとおりに続けましょう（次からは番号の順に）'}
WRONG_REPEAT = 2                                 # the same board this many readings in a row before 間違い
CAM_PANEL = (580, 316)                           # the camera panel on the screen (Fit TOP cam_fit)


# ---- pure functions that were in the TouchDesigner part of logic -----------------------------------
def clear_phase(cur, n):
    """ご破算 (soroban-no1.com 計算の準備): 'tilt' while an earth bead is up (tilt the abacus so every bead
    falls down), then 'slide' while a heaven bead is down at the beam (the index finger slides along the
    beam from left to right and lifts them), None when the board shows 0."""
    if cur is None:
        return 'tilt'
    ds = digits_of(cur, n)
    if any(d % 5 for d in ds):
        return 'tilt'
    if any(d >= 5 for d in ds):
        return 'slide'
    return None


def step_start(S):
    """The board as the step began (S['from']), else where it should have begun."""
    if S.get('from') is not None:
        return S['from']
    if S['si'] > 0:
        return S['steps'][S['si'] - 1]['target']
    return None


def step_groups(S, st, n):
    """The moves still to do in this step, numbered as at its start.  The ご破算 step has none: it is
    shown as two whole-board actions (clear_phase), not bead by bead."""
    if S['cur'] is None or st is None or st['kind'] == 'clear':
        return []
    rem = groups(S['cur'], st, n)
    start = step_start(S)
    if start is None:
        return rem
    ref = groups(start, st, n)
    planned = {(m[0], m[1], m[2]) for _, ms in ref for m in ms}
    kept = renumber(rem, ref)
    nums = [k for k, _ in kept]
    if any((m[0], m[1], m[2]) not in planned for _, ms in rem for m in ms) or \
            any(b <= a for a, b in zip(nums, nums[1:])):
        # off the plan: number afresh from the highest place, as when setting a number (2026-11-11).
        # v5: a board off the plan gets the moves that put it back instead (Coach.guide), so this is a spare.
        return groups(S['cur'], {'kind': 'set', 'target': st['target']}, n)
    return kept


def done_columns(S, st, n):
    """Columns that had to change in this step and now show their goal digit."""
    if S['cur'] is None or S.get('from') is None or st is None or st['kind'] == 'clear':
        return []
    f, c, t = digits_of(S['from'], n), digits_of(S['cur'], n), digits_of(st['target'], n)
    return [i for i in range(n) if f[i] != t[i] and c[i] == t[i]]


def ptext(p):
    if p['op'] == 'put':                                 # 入門 #0
        return '%d を置く' % p['a']
    return '%d %s %d' % (p['a'], OP_SIGN.get(p['op'], '+'), p['b'])


def schema_geometry(n, w=640, h=470, show=None, left=84):
    """Where the drawn abacus is in the schema canvas (pixels, y down): a row for the order numbers
    above it, the place names, and the rows いま / めざす below it.
    show (入門の拡大, 2026-12-05): only the right `show` columns are drawn, from x `left` (the room left of
    them is for the 縦式); 'first' is the first column drawn, 'row_x' where いま / めざす are written."""
    right = w - 40
    k = n if not show else max(1, min(int(show), n))
    pitch = (right - left) / k
    first = n - k
    xs = [left + pitch * (c - first + 0.5) for c in range(n)]
    return {'w': w, 'h': h, 'left': left, 'right': right, 'xs': [int(x) for x in xs], 'pitch': pitch,
            'first': first, 'row_x': left - 78,
            'rows': (64, 140, 156, 330), 'lane_y': 30, 'label_y': 372, 'now_y': 410, 'goal_y': 448}


INTRO_LEFT = 300                 # 入門の拡大: where the drawn columns start when the 縦式 is left of them


def blank_state():
    return {'running': False, 'phase': 'idle', 'problems': [], 'q': 0, 'steps': [], 'si': 0, 't_step': 0.0,
            'cur': None, 'conf': None, 'rd_time': 0.0, 'done_at': 0.0, 'dir': '', 'results': [],
            'wrong': False, 'told': set(), 'wrong_n': 0, 'pause': False}


class Coach:
    def __init__(self, cfg, det):
        self.cfg = cfg
        self.c = cfg['coach']
        self.det = det
        self.S = blank_state()
        self.view = {}
        self.crop = None                 # (x0, x1, y0, y1) of the camera picture shown, normalised
        self.own_read = 0.0
        self.col_cov = []                # v6: when a hand last covered each column (time.time(); 0 = never)
        self.col_now = set()             # v6: the columns a hand covers now
        self.half_since = []             # 列の右半分: since when each column's 'passed' has held (0 = not now)
        self.half_how = []               # 列の右半分: right / left / away, per column
        self.half_need = []              # 列の右半分: how long it must hold (s), per column
        self.fk = finger_check.FingerCheck()     # v10: 親指・人差し指の判定 (made again at each start)
        self.finger_msg = None           # v10: the last finger result for the screen {'text', 'rgb', 'row', 'ok', 't'}
        self._fbuf = []                  # v10: fingers.csv rows not written yet
        self.set_columns(quiet=True)
        self._show()

    # ---- switches (the pars of abacus_coach) -----------------------------------------------------
    def _guard(self):
        return bool(self.c['Guard'])

    def _guardlive(self):
        return bool(self.c['Guardlive'])

    def _column_mode(self):
        """config Completemode (v6, 2026-12-02): 'column' = a step is also done when the hand has left the
        columns it works on (列ごとの離脱), while it is still elsewhere on the board; 'board' = only when the
        hand has left the whole board (the paper's method, v5); 'columnonly' (2026-12-06, the user: 「盤面の大枠の
        検出の判定はなし…列のみの検出のバージョン」) = only 列ごとの離脱, also with no hand on the board and for the
        ご破算 (all columns).  Needs Guard (the readings under a hand)."""
        return str(self.c.get('Completemode', 'board')).lower() in ('column', 'columnonly', 'halfright') \
            and self._guard()

    def _colonly(self):
        """Completemode 'columnonly': a step is done only when its columns are free of hands (列ごとの離脱);
        whether a hand is anywhere on the board (the whole marker area) is not asked."""
        return str(self.c.get('Completemode', 'board')).lower() in ('columnonly', 'halfright') and self._guard()

    def _halfright(self):
        """Completemode 'halfright' (列の右半分, 2026-12-10, 使う人「列を半分に割って、その列の半分より右に
        ハンドトラックが0.5秒あれば処理をする」): 列のみ, but while a hand is on the board a column counts as
        finished when the operating fingertips (Halftips: thumb 4, index 8) have stayed right of the column's
        middle (Halfline) for Halfholdms - the palm may still be over the column.  Halfleft: also when they
        have moved onto a column to the left (繰り上がり: the next move is on the left).  With no hand on the
        board: free for Columnreleasems, as 列のみ."""
        return str(self.c.get('Completemode', 'board')).lower() == 'halfright' and self._guard()

    def _mode_name(self):
        if self._halfright():
            return 'halfright'
        return 'columnonly' if self._colonly() else 'column' if self._column_mode() else 'board'

    def _half_hold_s(self):
        return float(self.c.get('Halfholdms', 500.0)) / 1000.0

    def _half_line(self):
        """Where in the column the line is (0 = its left edge, 0.5 = the middle, the rod; 1 = its right edge)."""
        return float(self.c.get('Halfline', 0.5))

    def _col_hold_s(self):
        """How long a column must be free of hands (Columnreleasems; v8: 300 ms when not set - there is no
        detect.Completems any more)."""
        ms = self.c.get('Columnreleasems')
        return float(300.0 if ms in (None, '') else ms) / 1000.0

    def _col_pad(self):
        """How near (in column widths) a hand may come to a column that counts as left (Columnpad)."""
        return float(self.c.get('Columnpad', HAND_PAD))

    def _wrongcoach(self):
        """config Wrongcoach (2026-12-02): true = 間違いを指摘する (v5); false = 指摘しない - nothing about a
        間違い or a 区切り is shown, the arrows always lead from the board as it is to the step's goal (as v4),
        but the judgement is still made and logged (wrong / fixed rows), for comparing the two."""
        return bool(self.c.get('Wrongcoach', True))

    def _fingercheck(self):
        """config Fingercheck (v10, 2026-12-10): 'show' = 親指・人差し指を判定して画面に出す (and log it), 'log' =
        judge and log only, 'off' = not at all."""
        m = str(self.c.get('Fingercheck', 'show')).lower()
        return m if m in finger_check.MODES else 'show'

    def _n(self):
        return self.det.digits

    def _operand_digits(self, n):
        d = int(self.c.get('Operanddigits', 0))
        return max(1, min(d if d > 0 else n - 1, n - 1)) if n > 1 else 1

    def _op(self):
        op = str(self.c.get('Operation', 'add'))
        return op if op in OPERATIONS else 'mix'

    def _intro(self):
        """入門モード (v7): the beginner lessons of soroban/lessons.py."""
        return self._op() == 'intro'

    def tejun_mode(self):
        """入門モード右下の手順表示: 'off' | 'visual'（案A） | 'simple'（案B）。"""
        from .procedure_panel import TEJUN_MODES
        m = str(self.c.get('Tejunmode', 'visual')).lower()
        return m if m in TEJUN_MODES else 'visual'

    def cycle_tejun(self):
        """Key t: 手順表示を off -> visual（案A） -> simple（案B） -> off で切り替える。"""
        from .procedure_panel import TEJUN_LABELS, TEJUN_MODES
        nxt = TEJUN_MODES[(TEJUN_MODES.index(self.tejun_mode()) + 1) % len(TEJUN_MODES)]
        self.c['Tejunmode'] = nxt
        saved = self._save_setting('Tejunmode', nxt)
        if not self.S['running']:
            self._show(flash='手順表示を「%s」にしました%s' % (
                TEJUN_LABELS[nxt], '' if saved else '（保存できませんでした）'))
                        
    def _lesson(self):
        try:
            return max(0, min(int(self.c.get('Lesson', 0)), lessons.MAX_LESSON))
        except (TypeError, ValueError):
            return 0

    def _plan(self, p):
        """plan(p), with the beginner's words on every step in 入門モード."""
        steps = plan(p, self._n())
        return lessons.annotate(steps, self._n()) if self._intro() else steps

    def _mulorder(self):
        """The order of the 九九 in a 両落とし: kakeru (B, used: 27 x 82 = 2x8, 7x8, 2x2, 7x2) or kakerareru
        (A: 2x8, 2x2, 7x8, 7x2), config Mulorder."""
        m = str(self.c.get('Mulorder', MUL_ORDER))
        return m if m in MUL_ORDER_NAME else MUL_ORDER

    def _mul_digits(self, n):
        """(かけられる数, かける数) digits that fit on the board: 両落とし puts only the answer (at most as many
        digits as both numbers) on the board, so both together at most Columns."""
        db = max(1, min(int(self.c.get('Muldigits_b', 1)), max(1, n - 1)))
        da = max(1, min(int(self.c.get('Muldigits_a', 2)), max(1, n - db)))
        return da, db

    def _div_digits(self, n):
        """(わられる数, わる数) digits that fit: the わられる数 ends in the last column and the answer's head
        can be 2 columns left of its head, so the わられる数 has at most Columns - 2 digits."""
        da = max(1, min(int(self.c.get('Divdigits_a', 2)), max(1, n - 2)))
        db = max(1, min(int(self.c.get('Divdigits_b', 1)), da))
        return da, db

    def _remainder(self):
        return bool(self.c.get('Remainder', False))

    def _random(self):
        """True: a new set of problems at each start (config Randomproblems, key s); False: the set of the
        Seed, the same every time."""
        return bool(self.c.get('Randomproblems', False))

    def problem_kind_text(self):
        """The label in front of the problems on the start screen."""
        return '毎回ちがう' if self._random() else '毎回同じ'

    def problem_text(self, n=None):
        """What the problems will be, e.g. 'かけ算 2 桁 × 1 桁（両落とし）'."""
        n = n or self._n()
        op = self._op()
        if op == 'intro':
            return lessons.lesson_text(self._lesson())
        od = self._operand_digits(n)
        if op in ('add', 'sub', 'mix'):
            return '%s %d 桁 %s %d 桁' % (OP_NAME[op], od, {'add': '+', 'sub': '−'}.get(op, '±'), od)
        (ma, mb), (da, db) = self._mul_digits(n), self._div_digits(n)
        rem = '（あまりあり）' if self._remainder() else ''
        if op == 'mul':
            return 'かけ算 %d 桁 × %d 桁（両落とし）' % (ma, mb)
        if op == 'div':
            return 'わり算 %d 桁 ÷ %d 桁%s' % (da, db, rem)
        return '四則まぜる（±%d 桁　×%d・%d 桁　÷%d・%d 桁%s）' % (od, ma, mb, da, db,
                                                            '・あまりあり' if self._remainder() else '')

    # ---- the board layout ---------------------------------------------------------------------------
    def calibration_info(self, n):
        """Text for the panel: whether the layout for n columns was calibrated ([c], CNN fit), and when."""
        p = slot_reader.per_digit_path(self.det.geometry_path(), n)
        if not os.path.exists(p):
            return '未較正（%d 桁の標準の位置）' % n
        try:
            with open(p, encoding='utf-8') as f:
                g = json.load(f)
            return '較正済み %s' % g.get('made', time.strftime('%m/%d %H:%M', time.localtime(os.path.getmtime(p))))
        except Exception:
            return '較正済み'

    def set_columns(self, quiet=False):
        """The detector's digits = Columns; the ones-side ROI margin = 1.28 columns (v4: Auto Margin on)."""
        if self.S['running']:
            self._show(flash='指導の途中です。終わってから桁数を変えてください')
            return
        n = max(1, int(self.c['Columns']))
        self.det.digits = n
        self.det.d['Marginright'] = round(MARGIN_COLUMNS / n, 3)
        if not quiet:
            self._show(flash='%d 桁にしました。盤面を 0 にして [c] を押してください' % n)

    def calibrate(self):
        """[c], with 0 in every column and the hands away: fit the deck rows and columns to the markers as
        stuck now, so the slot CNN is most sure of the 0 board (CNNあり版, 2026-12-06: slot_reader).  列CNN
        (2026-12-10): the board is read by the column CNN, but the fit is still made with the slot CNN
        (detect.Calibmodel): the column CNN sees the whole column, so it cannot place the deck rows."""
        if self.S['running']:
            self._show(flash='指導の途中です。終わってから較正してください')
            return
        D = self.det
        n = self._n()
        pattern = [0] * n
        res = D.read_board()
        if not res or res.get('board') is None or res.get('xs') is None:
            self._show(flash='盤面が見つかりません。マーカー4枚が写っているか確かめてください')
            return
        model_path, geom_path = self.det.model_paths()
        cal = self.det.calib_model_path()               # 列CNN: the slot CNN fits the rows and the columns
        net, fixed = slot_reader.load(cal if os.path.exists(cal) else model_path, geom_path)
        layout = slot_reader.geometry_for(n, fixed, geom_path)
        start = {'xs': list(res['xs']) if len(res['xs']) == n else list(layout['xs']),
                 'pitch': float(res['pitch']) if len(res['xs']) == n else float(layout['pitch']),
                 'rows': list(res['rows']) if res.get('rows') else list(layout['rows'])}
        g, before, after = slot_reader.calibrate(net, res['board'], start, pattern)
        shown = ''.join(str(d) for d in pattern)
        if after < -0.05:
            self._show(flash='較正できませんでした（盤面を %s にしましたか？ マーカーの位置は？）' % shown)
            return
        g['made'] = time.strftime('%Y-%m-%d %H:%M')
        p = slot_reader.per_digit_path(geom_path, n)
        if os.path.exists(p):
            os.replace(p, p[:-5] + '.prev.json')            # keep the previous fit
        slot_reader.save_geometry(geom_path, g)
        check = D.read_board() or {}
        conf = min(check.get('conf_raw') or check.get('conf') or [0.0])
        self._show(flash='較正しました：読み取り %s（確信度 %.2f）' % (check.get('value') or '-', conf))

    # ---- the problems: keys 1-9, [ ], + / -, o, s before the start ------------------------------------
    MAX_PROBLEMS = 99

    def set_operand_digits(self, d):
        """Keys 1..9 before the start: the first number of the problems gets d digits (足し算・引き算 and
        四則まぜる: both numbers, at most Columns - 1; かけ算: the かけられる数; わり算: the わられる数 - as
        many as fit, see _mul_digits / _div_digits).  Ignored during a session."""
        if self.S['running']:
            return
        n = self._n()
        op = self._op()
        if op == 'intro':                                 # 入門: keys 0-5 choose the lesson
            if not 0 <= int(d) <= lessons.MAX_LESSON:
                self._show(flash='入門のレッスンは [0]〜[%d] で選びます' % lessons.MAX_LESSON)
                return
            self.c['Lesson'] = int(d)
            saved = self._save_setting('Lesson', int(d))
            self.S['phase'] = 'idle'
            self._show(flash='%s にしました%s' % (lessons.lesson_text(d), '' if saved else '（保存できませんでした）'))
            return
        if int(d) < 1:
            return
        if op == 'mul':
            key, top = 'Muldigits_a', max(1, n - self._mul_digits(n)[1])
        elif op == 'div':
            key, top = 'Divdigits_a', max(1, n - 2)
        else:
            key, top = 'Operanddigits', max(1, n - 1)
        k = max(1, min(int(d), top))
        self.c[key] = k
        saved = self._save_setting(key, k)
        if op == 'div' and int(self.c.get('Divdigits_b', 1)) > k:     # the わる数 is never longer
            self.c['Divdigits_b'] = k
            saved = self._save_setting('Divdigits_b', k) and saved
        self.S['phase'] = 'idle'
        note = '（最大 %d 桁）' % top if int(d) > top else ''
        self._show(flash='問題を %s にしました%s%s' % (self.problem_text(n), note, '' if saved else '（保存できませんでした）'))

    def change_second_digits(self, delta):
        """Keys [ / ] before the start: the かける数 (かけ算) or the わる数 (わり算) gets one digit fewer / more
        (1 .. 3, as far as it fits).  Ignored during a session and for 足し算・引き算."""
        if self.S['running']:
            return
        n = self._n()
        op = self._op()
        if op == 'mul':
            key, cur, top = 'Muldigits_b', self._mul_digits(n)[1], max(1, min(3, n - self._mul_digits(n)[0]))
        elif op == 'div':
            key, cur, top = 'Divdigits_b', self._div_digits(n)[1], max(1, min(3, self._div_digits(n)[0]))
        else:
            self._show(flash='かける数・わる数の桁数は，かけ算・わり算のときに [ ] で変えます（[o] で計算を変える）')
            return
        k = max(1, min(cur + int(delta), top))
        self.c[key] = k
        saved = self._save_setting(key, k)
        self.S['phase'] = 'idle'
        note = '（最大 %d 桁）' % top if cur + int(delta) > top else ''
        self._show(flash='問題を %s にしました%s%s' % (self.problem_text(n), note, '' if saved else '（保存できませんでした）'))

    def cycle_operation(self):
        """Key o before the start: 足し算 -> 引き算 -> 足し算・引き算 -> かけ算 -> わり算 -> 四則まぜる -> ..."""
        if self.S['running']:
            return
        op = OPERATIONS[(OPERATIONS.index(self._op()) + 1) % len(OPERATIONS)]
        self.c['Operation'] = op
        saved = self._save_setting('Operation', op)
        self.S['phase'] = 'idle'
        self._show(flash='問題を %s にしました%s' % (self.problem_text(), '' if saved else '（保存できませんでした）'))

    def change_problems(self, delta):
        """Keys + / - before the start: one problem more / fewer (1 .. MAX_PROBLEMS).  Ignored during a session."""
        if self.S['running']:
            return
        k = max(1, min(int(self.c['Problems']) + int(delta), self.MAX_PROBLEMS))
        self.c['Problems'] = k
        saved = self._save_setting('Problems', k)
        self.S['phase'] = 'idle'
        self._show(flash='問題数を %d 問にしました%s' % (k, '' if saved else '（保存できませんでした）'))

    def toggle_random(self):
        """Key s before the start: 毎回ちがう問題 <-> 毎回同じ問題 (the Seed's set).  Ignored during a session."""
        if self.S['running']:
            return
        on = not self._random()
        self.c['Randomproblems'] = on
        saved = self._save_setting('Randomproblems', on)
        self.S['phase'] = 'idle'
        what = '毎回ちがう問題' if on else '毎回同じ問題（Seed %d）' % int(self.c['Seed'])
        self._show(flash='%sにしました%s' % (what, '' if saved else '（保存できませんでした）'))

    def _save_setting(self, key, value):
        """Write one coach value into config.json, so that it is kept for the next start.  Only that value
        (a number, or a text such as "mul") is replaced; the rest of the file (comments, order) stays."""
        import re
        file = self.cfg.get('_file')
        if not file or not os.path.exists(file):
            return False
        try:
            with open(file, 'rb') as f:
                raw = f.read()
            bom = raw.startswith(b'\xef\xbb\xbf')
            text = raw.decode('utf-8-sig')
            if isinstance(value, bool):
                new, hits = re.subn(r'("%s"\s*:\s*)(true|false)' % key, lambda m: m.group(1) + json.dumps(value), text, count=1)
            elif isinstance(value, str):
                new, hits = re.subn(r'("%s"\s*:\s*)"[^"]*"' % key, lambda m: m.group(1) + json.dumps(value), text, count=1)
            else:
                new, hits = re.subn(r'("%s"\s*:\s*)-?\d+(\.\d+)?' % key, r'\g<1>%d' % value, text, count=1)
            if hits == 0:                               # an older config.json without the key: add it to "coach"
                data = json.loads(text)
                data.setdefault('coach', {})[key] = value
                new = json.dumps(data, ensure_ascii=False, indent=2) + '\n'
            with open(file, 'wb') as f:
                f.write((b'\xef\xbb\xbf' if bom else b'') + new.encode('utf-8'))
            return True
        except Exception as e:
            print('[soroban] could not save %s to %s: %s' % (key, file, e))
            return False

    # ---- state --------------------------------------------------------------------------------------
    def running(self):
        return bool(self.S['running'])

    def step(self):
        S = self.S
        if not S['running'] or S['si'] >= len(S['steps']):
            return None
        return S['steps'][S['si']]

    def _problem(self):
        S = self.S
        return S['problems'][S['q']] if S['problems'] and S['q'] < len(S['problems']) else None

    def col_name(self, c):
        """Column c as the drawn abacus labels it ('十の位'); '右から 2 けた目' for a column without a label
        (right of a わり算's answer)."""
        n = self._n()
        p = self._problem() if self.S['running'] else None
        k = (answer_ones(p, n) if p else n - 1) - c
        return PLACE1[k] + 'の位' if 0 <= k < len(PLACE1) else '右から %d けた目' % (n - c)

    # ---- v5: 間違いの判定 ------------------------------------------------------------------------------------
    def judgement(self):
        """How the board now stands in the step (coach_plan.judge_board), or None (no step / board, ご破算, ✓)."""
        S, st = self.S, self.step()
        if not (S['running'] and st and S['cur'] is not None and not S['done_at']) or st['kind'] == 'clear':
            return None
        start = step_start(S)
        if start is None:
            return None
        return judge_board(start, st['target'], S['cur'], st, self._n())

    @staticmethod
    def _signature(jb):
        """What a mistake is about: the wrong parts {(col, part)} (range), {(kind, group number)} (order, short)."""
        if jb['kind'] == 'range':
            return {(w['col'], w['part']) for w in jb['wrong']}
        if jb['kind'] in ('order', 'short'):
            return {(jb['kind'], jb['group'][0])}
        return set()

    def mistake_now(self):
        """The 間違い the learner has been told about, as it stands on the board now (a judge_board dict, the wrong
        parts only those told about), or None."""
        S = self.S
        if not S['wrong'] or not self._wrongcoach():
            return None
        jb = self.judgement()
        if not jb or not (self._signature(jb) & S['told']):
            return None
        if jb['kind'] == 'range':
            jb['wrong'] = [w for w in jb['wrong'] if (w['col'], w['part']) in S['told']]
        return jb

    def mistake_words(self, jb, most=1):
        """The 間違い in words: '一の位の一珠は払います', '一の位の一珠をあと1つ払います',
        '順番がちがいます（先に一の位の五珠を入れる）'."""
        if jb['kind'] == 'range':
            return wrong_text(jb['wrong'], self.col_name, most=most)
        if jb['kind'] == 'short':
            return left_text(jb['left'], self.col_name)
        return '順番がちがいます（先に%s）' % group_words(jb['group'][1], self.col_name, self._n())

    def guide(self):
        """What the drawn abacus and the camera show for the step now:
          groups      [(number, [moves])] - the step's moves still to do, or (fix True) the moves that put
                      beads outside the step's range back first
          wrong_cols  the columns of the 間違い the learner has been told about (orange frames)
          told        True while that 間違い is on the screen (the numbers of the moves in orange)"""
        S, st = self.S, self.step()
        jb = self.judgement()
        if jb is None:
            return {'groups': [], 'fix': False, 'wrong_cols': [], 'told': False}
        n = self._n()
        if jb['kind'] == 'range' and self._wrongcoach():
            groups_, fix = fix_groups(S['cur'], jb['fix'], n), True
        else:
            groups_, fix = step_groups(S, st, n), False
        mk = self.mistake_now()
        cols = []
        if mk and mk['kind'] == 'range':
            cols = sorted({w['col'] for w in mk['wrong']})
        elif mk:
            cols = sorted({m[0] for m in mk['group'][1]})
        return {'groups': groups_, 'fix': fix, 'wrong_cols': cols, 'told': bool(mk)}

    def move_focus(self):
        """入門 (2026-12-03): which of the step's numbered moves is to do now, for render._focus (the later moves'
        arrows drawn faint).  The 「手順なし」 folder has no 手順 panel; only this part of it is kept.
          nums  the numbers of the step's moves (the arrows' numbers)
          now   the number of the move to do now, None when it is not known (no reading yet, or the board is
                off the plan)
          done  the numbers done (all of them once the step is ✓)
        None outside 入門, on ご破算 / 置く, and while a 間違い is shown (its own arrows and words)."""
        S, st = self.S, self.step()
        if not (self._intro() and st and st['kind'] in ('add', 'sub')):
            return None
        start = step_start(S)
        if start is None:
            return None
        n = self._n()
        grps = groups(start, st, n)
        f = {'nums': {k for k, _ in grps}, 'now': None, 'done': set()}
        if S['done_at']:
            f['done'] = set(f['nums'])
            return f
        if S['cur'] is None:
            return f
        gd = self.guide()
        if gd['fix'] or gd['told']:
            return None
        planned = {(m[0], m[1], m[2]): k for k, ms in grps for m in ms}
        rem = gd['groups']
        if all(planned.get((m[0], m[1], m[2])) == k for k, ms in rem for m in ms):    # still on the plan
            left = {k for k, _ in rem}
            f['done'] = f['nums'] - left
            f['now'] = min(left) if left else None
        return f

    def _set_right(self, note=''):
        """The board is right (any more): the orange goes, 'fixed' in the log."""
        S = self.S
        if S['wrong']:
            self._log('fixed', note or 'board %s' % S['cur'])
        S['wrong'], S['told'] = False, set()

    def _judge(self, st, n):
        """A reading with the hands away (an operation completed) that is not the step's goal, nor a later
        one: 途中 at a 区切り, else 間違い (「区切り以外は間違い」, 2026-12-01).  間違い is said after the same board
        was read WRONG_REPEAT times in a row; one mistake is counted for every judgement that finds something
        wrong that was not wrong before."""
        S = self.S
        start = step_start(S)
        if start is None or S['cur'] is None:
            return
        jb = judge_board(start, st['target'], S['cur'], st, n)
        if jb['kind'] in ('done', 'start', 'pause'):
            self._set_right()
            S['pause'] = jb['kind'] == 'pause'
            return
        S['pause'] = False
        if S.get('cand_n', 0) < WRONG_REPEAT:
            return
        sig = self._signature(jb)
        if sig - S['told']:
            S['wrong_n'] += 1
            self._log('wrong', '%s: board %s (step %s -> %s): %s' % (
                jb['kind'], str(S['cur']).zfill(n), str(start).zfill(n), str(st['target']).zfill(n),
                self.mistake_words(jb, most=99)))
        S['wrong'], S['told'] = True, sig

    def _follow(self, n):
        """A coached column followed a reading while a hand is over the board: the learner goes on, so the
        途中 note goes, and a 間違い put right takes the orange away at once (a new 間違い is judged only with
        the hands away)."""
        S = self.S
        S['pause'] = False
        if not S['wrong']:
            return
        jb = self.judgement()
        keep = S['told'] & self._signature(jb) if jb else set()
        if keep:
            S['told'] = keep
        else:
            self._set_right('board %s (hand on the board)' % S['cur'])

    # ---- the guard ----------------------------------------------------------------------------------
    def _own_reading(self, pose):
        """The coach's own look at the board while a hand is over it (the detector reads only when no hand
        is there), as often as the detector would.  None between readings and when the board is not found."""
        if pose.get('H_b2i') is None or time.time() - self.own_read < float(self.det.d['Readevery_s']):
            return None
        self.own_read = time.time()
        try:
            rd = self.det.read_board()
        except Exception:
            return None
        if rd:
            rd.pop('board', None)
        return rd

    def _covered(self, pose, rd, n, pad=HAND_PAD):
        """The columns under a hand right now (see covered_columns)."""
        from . import abacus_lib
        H, hands = pose.get('H_i2b'), pose.get('hands') or []
        if H is None or not hands:
            return set()
        xs, pitch = rd.get('xs'), rd.get('pitch')
        if xs is None or pitch is None or len(xs) != n:
            xs, pitch = [60.0 + 120.0 * c for c in range(n)], 120.0
        px = [abacus_lib.transform(H, pts) * np.array([120.0 * n, 480.0]) for pts in hands]
        return covered_columns(px, [float(x) for x in xs], float(pitch), n, pad)

    def _tips_px(self, pose, n):
        """列の右半分: per hand on the board, its operating fingertips (Halftips) in board pixels (120 px per
        column, as _covered).  None when the board is not found."""
        from . import abacus_lib
        H, hands = pose.get('H_i2b'), pose.get('hands') or []
        if H is None:
            return None
        idx = [int(i) for i in (self.c.get('Halftips') or [4, 8])]
        out = []
        for pts in hands:
            p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
            if len(p) <= max(idx):
                continue
            out.append(abacus_lib.transform(H, p[idx]) * np.array([120.0 * n, 480.0]))
        return out

    def _track_half(self, pose, n, now):
        """列の右半分, every frame: for each column, is it passed now (the fingertips right of its middle, or
        on a column left of it, or no hand on the board), and since when without a break."""
        if len(self.half_since) != n:
            self.half_since, self.half_how, self.half_need = [0.0] * n, [''] * n, [0.0] * n
        rd = pose.get('reading') or {}
        xs, pitch = rd.get('xs'), rd.get('pitch')
        if xs is None or pitch is None or len(xs) != n:
            xs, pitch = [60.0 + 120.0 * c for c in range(n)], 120.0
        on = int(pose.get('inside', 0) or 0) > 0
        tips = self._tips_px(pose, n) if on else []
        left_ok = bool(self.c.get('Halfleft', True))
        for c in range(n):
            how = ''
            if tips is None:                             # board lost: nothing passes
                how = ''
            elif not tips:
                how = 'away'
            else:
                x0 = float(xs[c])
                hand = min(tips, key=lambda t: float(np.min(np.abs(t[:, 0] - x0))))   # the hand working nearest
                line = x0 + (self._half_line() - 0.5) * float(pitch)
                if float(hand[:, 0].min()) > line:
                    how = 'right'
                elif left_ok and float(hand[:, 0].max()) < x0 - 0.5 * float(pitch):
                    how = 'left'
            if how:
                if not self.half_since[c]:
                    self.half_since[c] = now
                self.half_how[c] = how
                self.half_need[c] = self._col_hold_s() if how == 'away' else self._half_hold_s()
            else:
                self.half_since[c], self.half_how[c] = 0.0, ''

    def _half_ok(self, c, t):
        s = self.half_since[c] if c < len(self.half_since) else 0.0
        return bool(s) and t - s >= self.half_need[c]

    # ---- v6: 列ごとの離脱 -------------------------------------------------------------------------------
    def _track_cover(self, pose, n):
        """Every frame: which columns a hand is over now (with the pad Columnpad), and since when each
        column has been free.  A hand outside the reading area covers nothing (as for the whole board)."""
        now = time.time()
        if len(self.col_cov) != n:
            self.col_cov = [0.0] * n
        cov = set()
        if int(pose.get('inside', 0) or 0) > 0:
            cov = self._covered(pose, pose.get('reading') or {}, n, self._col_pad())
        for c in cov:
            self.col_cov[c] = now
        self.col_now = cov
        st = self.step()
        coached = sorted(coached_columns(self.S, st, n)) if (st and self.S['running']) else []
        hold = self._col_hold_s()
        if self._halfright():
            self._track_half(pose, n, now)
            free = [c for c in coached if self._half_ok(c, now)]
        else:
            free = [c for c in coached if now - self.col_cov[c] >= hold]
        pose['col_view'] = {'n': n, 'covered': sorted(cov), 'coached': coached, 'free': free,
                            'mode': self._mode_name(), 'line': self._half_line()}

    def _column_check(self, rd, st, n):
        """A reading taken while a hand is on the board (the guard's look): is the step done by 列ごとの離脱?
        The columns it works on must have been free for Columnreleasems and read their goal digits surely
        GUARD_REPEAT times in a row.  -> the columns (done) or None."""
        S = self.S
        if not (self._column_mode() and st and (st['kind'] != 'clear' or self._colonly()) and not S['done_at']):
            S['col_ok'] = 0
            return None
        if self._colonly():
            # 列のみ (2026-12-06, 使う人)：盤面の読み取りは前のまま (S['cur'] はふつうの読み方で決まる)。
            # 見るのは、そのステップの列から手が Columnreleasems 離れていて、盤がめざす数かどうかだけ
            # (読みの自信 0.5 や 2 回続けては求めない)。
            # 2026-12-07 (「…縦式　CNNあり」の流れ、この版には 2026-12-12 に入れた): 盤がこのステップより先の
            # ステップの数でもよい (かけ算で 42 の 4 と 2 を続けて入れた、✓ のあいだに次の桁を入れた)。列は、
            # 前のステップの盤とその数とで違う列 (ステップが始まったときにもう入っていても、空にならない)。
            # 列の右半分 (halfright) も同じ列で見る: その列の指先が串より右 (左の位へ、手が盤にない) に続いたか
            if S['cur'] is None:
                return None
            now = float(rd.get('time', time.time()))
            cov = self.col_cov or [0.0] * n
            half = self._halfright()
            prev = S['steps'][S['si'] - 1]['target'] if S['si'] > 0 else None
            last = S['si'] + 1 if st['kind'] == 'clear' else len(S['steps'])
            for k in range(S['si'], last):
                tg = S['steps'][k]['target']
                if S['cur'] != tg:
                    continue
                if st['kind'] == 'clear':
                    cols = set(range(n))
                else:
                    t = digits_of(tg, n)
                    cols = {c for v in (prev, S.get('from')) if v is not None
                            for c, d in enumerate(digits_of(v, n)) if d != t[c]}
                if half:                               # 列の右半分: the fingertips passed each column's middle
                    free = all(self._half_ok(c, now) for c in cols)
                else:
                    free = all(now - cov[c] >= self._col_hold_s() for c in cols)
                if cols and free:
                    return sorted(cols)
                return None
            return None
        coached = coached_columns(S, st, n)
        value = str(rd.get('value') or '')
        if not coached or not value.isdigit():
            S['col_ok'] = 0
            return None
        confs = [float(x) for x in (rd.get('conf_raw') or rd.get('conf') or [])]
        if len(confs) != n:
            confs = [min(confs) if confs else 0.0] * n
        ok = column_release(coached, self.col_cov or [0.0] * n, float(rd.get('time', time.time())),
                            self._col_hold_s(), digits_of(int(value), n), confs, digits_of(st['target'], n))
        S['col_ok'] = S.get('col_ok', 0) + 1 if ok else 0
        if S['col_ok'] >= GUARD_REPEAT and S['cur'] == st['target']:
            S['col_ok'] = 0
            return sorted(coached)
        return None

    def _guard_spell(self, S, why):
        """Since when the board has been free of hands and hidden markers (S['calm_since']), and one 'guard'
        row in the log per guarded spell.  Short gaps do not end a spell."""
        now = time.time()
        if why:
            if not S.get('g_on'):
                S.update(g_on=now, g_why=why, g_held=0, g_example=None)
            elif why not in S.get('g_why', ''):
                S['g_why'] += '+' + why
            S['calm_since'] = None
            return
        if S.get('calm_since') is None:
            S['calm_since'] = now
        if S.get('g_on') and now - S['calm_since'] >= GUARD_SETTLE:
            note = '%s %.1f s' % (S.get('g_why'), S['calm_since'] - S['g_on'])
            if S.get('g_held'):
                note += ', %d reading(s) kept out of the other columns (e.g. %s)' % (S['g_held'], S.get('g_example'))
            S['g_on'] = 0.0
            self._log('guard', note)

    # ---- v10: 親指・人差し指の判定 (2D, soroban/finger_check.py) ------------------------------------------
    def _finger_track(self, pose, n):
        """Every tick: votes from the newest hand landmarks (once per camera frame) for the step's moves not
        done yet, then the judgement of the moves the board now shows done.  It never stops or finishes a
        step.  pose['finger_paths']: the push paths (board pixels) for the detector window."""
        S, st = self.S, self.step()
        fk = self.fk
        pose['finger_paths'] = None
        if self._fingercheck() == 'off' or st is None or st['kind'] == 'clear':
            return                                       # ご破算: the whole board at once, no finger to judge
        start = step_start(S)
        if start is None:
            return
        key = (S['q'], S['si'], start)
        if fk.key != key:
            fk.begin(key, [m for _, ms in groups(start, st, n) for m in ms], digits_of(start, n))
        if not fk.moves:
            return
        xs, pitch, slots, _ = finger_check.layout(self.det, pose.get('reading') or {}, n)
        pose['finger_paths'] = list(fk.paths(xs, slots).values())
        hands, H = pose.get('hands'), pose.get('H_i2b')
        if hands and H is not None and hands is not fk.seen and not S['done_at']:
            fk.seen = hands                              # det.process puts a new list there every camera frame
            size = np.array([120.0 * n, 480.0])
            tips = []
            for h in hands:
                h = np.asarray(h, dtype=np.float64)
                if len(h) > finger_check.INDEX_TIP:
                    b = abacus_lib.transform(H, h[[finger_check.THUMB_TIP, finger_check.INDEX_TIP]]) * size
                    tips.append((b[0], b[1]))
            self._finger_rows(fk.observe(tips, xs, pitch, slots), fk.reach * finger_check.LOG_NEAR)
        if S['cur'] is not None:
            res = fk.judge(digits_of(S['cur'], n))
            if res:
                self._finger_results(res)

    def _finger_rows(self, seen, near):
        """fingers.csv: what this frame showed for each move with a tip within `near` column widths."""
        S = self.S
        t = time.strftime('%H:%M:%S') + '.%03d' % int((time.time() % 1.0) * 1000)
        for o in seen:
            if min(o['d_thumb'], o['d_index']) > near:
                continue
            _, part, d, _ = o['move']
            self._fbuf.append([t, S['q'] + 1, S['si'] + 1, finger_check.move_label(o['move']),
                               finger_check.EXPECT[(part, d)], o['hand'],
                               '%.1f' % o['thumb'][0], '%.1f' % o['thumb'][1], '%.1f' % o['index'][0],
                               '%.1f' % o['index'][1], '%.3f' % o['d_thumb'], '%.3f' % o['d_index'], o['vote']])
        if len(self._fbuf) >= 60:
            self._finger_flush()

    def _finger_flush(self):
        """Write the fingers.csv rows kept so far into the session folder."""
        rows, self._fbuf = self._fbuf, []
        if not rows or not self.S.get('dir'):
            return
        p_ = os.path.join(self.S['dir'], 'fingers.csv')
        new = not os.path.exists(p_)
        try:
            with open(p_, 'a', encoding='utf-8-sig' if new else 'utf-8', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(finger_check.CSV_HEADER)
                w.writerows(rows)
        except OSError as e:
            print('[soroban] could not write fingers.csv: %s' % e)

    def _finger_results(self, res):
        """Moves just judged: a log.csv row each, the count, and (show) the words on the screen - a wrong
        finger before a right one."""
        S = self.S
        cnt = S.setdefault('fingers', {'ok': 0, 'ng': 0, 'unknown': 0})
        for r in res:
            c, part, d, k = r['move']
            cnt[r['verdict']] += 1
            v = r['votes']
            self._log('finger', '%s: %s %s %s%s - expected %s, used %s (votes thumb %d, index %d)' % (
                r['verdict'], self.col_name(c), PART_NAME[part], '入れる' if d == 'in' else '払う',
                ' %d' % k if part == 'earth' else '', finger_check.NAME[r['expected']],
                finger_check.NAME[r['used']] if r['used'] else '-', v['thumb'], v['index']))
        ng = [r for r in res if r['verdict'] == 'ng']
        ok = [r for r in res if r['verdict'] == 'ok']
        if (ng or ok) and self._fingercheck() == 'show':
            r = ng[0] if ng else ok[-1]
            self.finger_msg = {'text': finger_check.note_text(r), 'rgb': WRONG_RGB if ng else FINGER_OK_RGB,
                               'row': finger_check.legend_row(r['move'][1], r['move'][2]), 'ok': not ng,
                               't': time.time()}
        self._finger_flush()

    def finger_note(self):
        """The finger result for the screen while it is new (finger_check.SHOW_S), or None."""
        fm = self.finger_msg
        if not fm or not self.S['running'] or self._fingercheck() != 'show':
            return None
        return fm if time.time() - fm['t'] <= finger_check.SHOW_S else None

    # ---- the log ------------------------------------------------------------------------------------
    def _log(self, event, note=''):
        S = self.S
        p, st = self._problem(), self.step()
        row = [time.strftime('%H:%M:%S'), event, S['q'] + 1 if p else '', ptext(p) if p else '',
               S['si'] + 1 if st else '', st['kind'] if st else '', st['target'] if st else '',
               S['cur'] if S['cur'] is not None else '', '%.2f' % S['conf'] if S['conf'] is not None else '',
               '%.1f' % (time.time() - S['t_step']) if st else '', note]
        if S['dir']:
            p_ = os.path.join(S['dir'], 'log.csv')
            new = not os.path.exists(p_)
            with open(p_, 'a', encoding='utf-8-sig' if new else 'utf-8', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(HEADER)
                w.writerow(row)

    # ---- the session --------------------------------------------------------------------------------
    def start(self):
        S = self.S
        n = self._n()
        od = self._operand_digits(n)
        mul, div = self._mul_digits(n), self._div_digits(n)
        rnd = self._random()
        seed = new_seed() if rnd else int(self.c['Seed'])
        if self._intro():                            # 入門モード (v7): the problems of the lesson
            probs = lessons.lesson_problems(self._lesson(), int(self.c['Problems']), seed, n)
        elif rnd:                                    # 毎回ちがう問題 (2026-11-25): a new seed, checked problems
            probs = random_problems(int(self.c['Problems']), seed, self._op(), n, od, mul, div, self._remainder(),
                                    self._mulorder())
        else:
            probs = problems(int(self.c['Problems']), seed, self._op(), od, mul, div, self._remainder(),
                             self._mulorder())
        print('[soroban] problems: %s, seed %d: %s' % ('random' if rnd else 'fixed', seed,
                                                       ', '.join(ptext(p) for p in probs)))
        self._finger_flush()                         # what a session before kept (its folder is still in S)
        S.update(running=True, phase='step', q=0, si=0, t_step=time.time(), done_at=0.0, stamp_at=0.0, results=[],
                 seed=seed, random=rnd, problems=probs, wrong=False, told=set(), wrong_n=0, pause=False,
                 fingers={'ok': 0, 'ng': 0, 'unknown': 0})
        self.fk = finger_check.FingerCheck(self.c.get('Fingerreach', finger_check.REACH),
                                           self.c.get('Fingermargin', finger_check.MARGIN),
                                           self.c.get('Fingervotes', finger_check.MIN_VOTES))
        self.finger_msg = None
        S['from'] = S['cur']                         # the board at the start of the step (for the numbers and ✓)
        S.update(calm_since=None, g_on=0.0, g_held=0, pend={}, cand=None, cand_n=0)   # the guard starts afresh
        S['steps'] = self._plan(S['problems'][0])
        root = path(self.c['Outdir']) if self.c.get('Outdir') else path('coach')
        S['dir'] = os.path.join(root, time.strftime('%Y%m%d_%H%M%S'))
        os.makedirs(S['dir'], exist_ok=True)
        D = self.det
        D.event_file = os.path.join(S['dir'], 'events.csv')
        with open(os.path.join(S['dir'], 'session.json'), 'w', encoding='utf-8') as f:
            json.dump({'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'version': 'v11-python-own-colcnn-hands-halfright', 'hands_api': self.cfg['hands'].get('Api', 'tasks'), 'problems': S['problems'],
                       'seed': seed, 'random_problems': rnd, 'operation': self._op(), 'digits': n,
                       'lesson': self._lesson() if self._intro() else None,
                       'operand_digits': od, 'mul_digits': list(mul), 'mul_order': self._mulorder(),
                       'div_digits': list(div), 'remainder': self._remainder(),
                       'margin_right': float(D.d['Marginright']),
                       'judgement': 'own: guard%s (no operation-completion detection of the prior study)' % (
                           ' + fingertips right of the column middle (halfright)' if self._halfright() else
                           ' + column release only' if self._colonly() else
                           ' + column release' if self._column_mode() else ''),
                       'guard_settle_s': GUARD_SETTLE,
                       'guard': self._guard(), 'guard_live': self._guard() and self._guardlive(),
                       'wrong_repeat': WRONG_REPEAT, 'wrong_coach': self._wrongcoach(), 'tejun_panel': self.tejun_mode(),
                       'complete_mode': self._mode_name(),
                       'column_release_ms': self._col_hold_s() * 1000.0, 'column_pad': self._col_pad(),
                       'half_hold_ms': self._half_hold_s() * 1000.0, 'half_line': self._half_line(),
                       'half_left': bool(self.c.get('Halfleft', True)), 'half_tips': self.c.get('Halftips', [4, 8]),
                       'layout': self.calibration_info(n), 'settings': {'coach': self.c, 'detect': D.d},
                       'finger_check': {'mode': self._fingercheck(), 'reach': self.fk.reach, 'margin': self.fk.margin,
                                        'min_votes': self.fk.min_votes, 'approach_slots': finger_check.APPROACH,
                                        'method': '2D: thumb tip (4) / index tip (8) on the board, the one '
                                                  'nearer the push path of each move gets the frame\'s vote'},
                       'plans': [plan(p, n) for p in S['problems']]},
                      f, ensure_ascii=False, indent=1)
        D.log_event('coach', 'start ' + S['dir'])
        self._log('start', '%d problems' % len(S['problems']))
        self._log('step')
        self._show()

    def _next_step(self):
        S = self.S
        S['si'] += 1
        S.update(t_step=time.time(), done_at=0.0, stamp_at=0.0, wrong=False, told=set(), pause=False, col_ok=0)
        S['from'] = S['cur']
        if S['si'] >= len(S['steps']):
            p = self._problem()
            S['results'].append({'q': S['q'] + 1, 'problem': ptext(p), 'answer': p['ans'], 'answer_text': answer_text(p),
                                 'wrong': S['wrong_n']})
            S['q'] += 1
            S['wrong_n'] = 0
            if S['q'] >= len(S['problems']):
                S.update(running=False, phase='done', si=0, steps=[])
                fc = S.get('fingers') or {}
                self._log('done', 'wrong moves %d, fingers ok %d ng %d unknown %d' % (
                    sum(r['wrong'] for r in S['results']), fc.get('ok', 0), fc.get('ng', 0), fc.get('unknown', 0)))
                self._finger_flush()
                self.det.log_event('coach', 'done')
                self.det.event_file = None
                self._show()
                return
            S['steps'] = self._plan(self._problem())
            S['si'] = 0
        self._log('step')
        self._show()

    def skip(self):
        if self.S['running']:
            self._log('skip')
            self._next_step()

    def reset(self):
        """Stop the session.  On the end screen: back to the start screen (key r)."""
        if self.S['running']:
            self._log('stopped', 'reset by the user')
            self.det.log_event('coach', 'stopped')
        self._finger_flush()
        self.det.event_file = None
        self.S = blank_state()
        self.finger_msg = None
        self._show()

    def tick(self):
        """Every frame: follow the board, finish steps, keep the camera crop on the abacus."""
        S = self.S
        D = self.det
        pose = D.pose
        self._crop(pose)
        if not S['running']:
            return
        n = self._n()
        self._track_cover(pose, n)                       # v6: which columns the hand is over, frame by frame
        guard = self._guard()
        # the flowchart's question: is one AR marker hidden, or a hand inside the marker area?
        why = guard_risk(pose.get('nwanted', pose.get('nmarkers')), pose.get('inside', 0)) if guard else ''
        if guard:
            self._guard_spell(S, why)
        rd = pose.get('reading') or {}
        col_done = None
        fresh = rd.get('value') and rd.get('time', 0) > S['rd_time']
        if not fresh and why == 'hand' and self._guardlive():
            rd = self._own_reading(pose) or {}           # the detector does not read under a hand: look ourselves
            fresh = bool(rd.get('value'))
        if fresh and guard:
            S['rd_time'] = rd['time']
            covered = self._covered(pose, rd, n) if why == 'hand' else set()
            if self._halfright() and covered:            # 列の右半分: a column the fingertips have passed is read
                # although the palm is still over it - only when the tips have stayed right of its rod for
                # Halfholdms (2026-12-12, 使う人「手がおおわれているときはその下の桁の処理はしないシステムがなくなって
                # いない？普通に誤作動する」).  Before, 'left' (the tips on a column left of it) was read too, at once:
                # the columns right of the tips, under the palm and the little finger of a right hand, were read
                # (2026-12-12 17:40: the tips on 十万, the 千 and 一 columns read 6).  The column CNN is sure of
                # itself under a hand, so GUARD_CONF no longer keeps those readings out.
                now_ = float(rd.get('time', time.time()))
                covered = {c for c in covered
                           if not (c < len(self.half_how) and self.half_how[c] == 'right' and self._half_ok(c, now_))}
            fresh, changed, held = guard_update(S, rd, self.step(), n, bool(why), covered)
            if held and S.get('g_on'):                   # what the lock kept out, for the log
                S['g_held'] = S.get('g_held', 0) + 1
                S['g_example'] = rd['value']
            col_done = None
            if not fresh and why == 'hand':              # v6: 列ごとの離脱 - the step's columns were left
                col_done = self._column_check(rd, self.step(), n)
                fresh = bool(col_done)
            elif self._colonly():                        # 列のみ: every reading asks the columns (hand or not)
                col_done = self._column_check(rd, self.step(), n)
                fresh = fresh or bool(col_done)
            if changed and not fresh:                    # a coached column followed; nothing is judged
                self._follow(n)
                self._show()
        elif fresh:
            S['rd_time'] = rd['time']
            v = int(rd['value'])
            raw = rd.get('conf_raw') or rd.get('conf') or [0.0]
            conf = float(min(raw))
            S['cand_n'] = S.get('cand_n', 0) + 1 if S.get('cand') == v else 1
            fresh = conf >= STEADY_CONF or S.get('cand') == v
            S['cand'] = v
            if fresh:
                S['cur'], S['conf'] = v, conf
                if S.get('from') is None:
                    S['from'] = v
        if fresh:
            st = self.step()
            if st and S['done_at'] == 0.0 and rd['time'] >= S['t_step']:
                # 四則演算 (2026-11-24): in a かけ算 / わり算 a board can come again later (2 x 3: after the
                # 2 is taken away the board is 0, as after the ご破算; 102 ÷ 2: 1 is taken from a column
                # and put back there as the answer's digit).  So a board as the step began is never a
                # step done, and of several steps with this board the nearest one is taken.
                start_val = S['steps'][S['si'] - 1]['target'] if S['si'] > 0 else None
                if st['kind'] == 'clear':
                    # ご破算 first (v4, 2026-11-25): only a cleared board finishes the ご破算, and nothing is
                    # skipped past it (the board left from the problem before can equal a later step's board)
                    ahead = [S['si']] if S['cur'] == st['target'] else []
                else:
                    ahead = [] if S['cur'] == start_val else \
                        [k for k in range(S['si'], len(S['steps'])) if S['steps'][k]['target'] == S['cur']]
                if self._colonly():                        # 列のみ: the whole board is not asked
                    done_ok = bool(col_done)
                else:
                    done_ok = int(pose.get('inside', 0)) == 0 or bool(col_done)
                if ahead and done_ok:
                    self._set_right()
                    if ahead[0] > S['si']:                 # several steps done in one go
                        self._log('skip_ahead', 'to step %d' % (ahead[0] + 1))
                        S['si'] = ahead[0]
                    S['done_at'] = time.time()
                    if col_done and self._halfright():
                        self._log('done_step', 'half right: %s' % ','.join(
                            '%s %s' % (self.col_name(c), self.half_how[c] if c < len(self.half_how) else '')
                            for c in col_done))
                    elif col_done and self._colonly():
                        self._log('done_step', 'column only: free %s' % ','.join(self.col_name(c) for c in col_done))
                    elif col_done:                         # v6: which way the step was done, for comparing
                        self._log('done_step', 'column: hand still on the board, left %s' % ','.join(
                            self.col_name(c) for c in col_done))
                    else:
                        self._log('done_step', 'board: hands away')
                    if S['si'] == len(S['steps']) - 1:       # the board shows the answer: 正解
                        S['stamp_at'] = S['done_at']
                        S['stamp_rot'] = random.uniform(-12.0, 4.0)
                        self._log('correct', 'answer %s, wrong moves %d' % (answer_text(self._problem()), S['wrong_n']))
                elif ahead and self._colonly():
                    pass                                   # 列のみ: right board, its columns not free long enough yet
                elif st['kind'] != 'clear':
                    self._judge(st, n)                     # v5: 途中, or 間違い?
            self._show()
        self._finger_track(pose, n)                      # v10: 親指・人差し指 (never finishes a step)
        hold = STAMP_S if S.get('stamp_at') else DONE_S
        if S['done_at'] and time.time() - S['done_at'] >= hold:
            self._next_step()

    # ---- the camera crop (Crop TOP cam_crop) ----------------------------------------------------------
    def _crop(self, pose):
        """Keep the camera view cropped close round the abacus (the marked columns, 2026-11-11)."""
        quad = pose.get('quad')
        if quad is None:
            return
        q = np.asarray(quad, dtype=float)
        w = q[:, 0].max() - q[:, 0].min()
        hq = q[:, 1].max() - q[:, 1].min()
        x0, x1 = q[:, 0].min() - 0.10 * w, q[:, 0].max() + 0.10 * w
        y0, y1 = q[:, 1].min() - 0.15 * hq, q[:, 1].max() + 0.15 * hq
        aspect = CAM_PANEL[0] / CAM_PANEL[1]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half_w = max(x1 - x0, (y1 - y0) * aspect * 9 / 16) / 2        # (in 16:9 picture units)
        half_h = half_w * 16 / 9 / aspect
        x0, x1 = max(0.0, cx - half_w), min(1.0, cx + half_w)
        y0, y1 = max(0.0, cy - half_h), min(1.0, cy + half_h)
        target = (x0, 1.0 - x1, 1.0 - y1, y0)                         # left, right, bottom, top (as the Crop TOP)
        prev = getattr(self, '_crop_s', None)
        if prev is not None and all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in prev):
            target = tuple(0.85 * a + 0.15 * b for a, b in zip(prev, target))   # steady, not jittery
        target = tuple(min(0.98, max(0.0, round(float(v), 4))) for v in target)
        if target[0] + target[1] > 0.97 or target[2] + target[3] > 0.97:
            return
        self._crop_s = target
        self.crop = (target[0], 1.0 - target[1], target[3], 1.0 - target[2])   # x0, x1, y0, y1 (y down)

    # ---- the texts on the screen (the Text TOPs) -------------------------------------------------------
    def _show(self, flash=None):
        """Text panels: the problem line, the step's title, under it one line (where to start in blue, or
        v5's 間違い in orange) and a note (v5: 途中, or how to put the 間違い right)."""
        S = self.S
        n = self._n()
        p, st = self._problem(), self.step()
        how_rgb, sub = WHITE_RGB, ''
        lines = [SHORT_LEGEND]
        if S['phase'] == 'done':
            again = '（新しい問題）' if self._random() else ''
            wrong = sum(r.get('wrong', 0) for r in S['results'])
            fixed = '（間違いなし）' if not wrong else '（間違いを直した回数 %d）' % wrong
            if not self._wrongcoach():
                fixed = ''
            fc = S.get('fingers') or {}
            if self._fingercheck() == 'show' and fc.get('ok', 0) + fc.get('ng', 0):   # v10: 親指・人差し指
                fixed += '（指：正しい %d・ちがう %d）' % (fc.get('ok', 0), fc.get('ng', 0))
            head, title = 'おわり', 'おつかれさまでした'
            how = '%d 問できました%s。[g] でもう一度%s' % (len(S['results']), fixed, again)
            sub = '[r] で最初の画面へ'
            if self._intro():                             # 入門: what comes next
                sub = '%s　（[r] で最初の画面へ）' % lessons.next_lesson_text(self._lesson())
        elif not S['running']:
            op = self._op()
            head, title = (VERSION_TEXT if self._wrongcoach() else VERSION_TEXT_SILENT), '[g] で始めます'
            how = '%s：%s を %d 問' % (self.problem_kind_text(), self.problem_text(n), int(self.c['Problems']))
            if self._intro() and self._lesson() == 0:     # 入門 #0: 1 から 9 まで順番に
                how = '%s：1 から 9 まで順番に置く' % self.problem_text(n)
            cal = '較正済み' if self.calibration_info(n).startswith('較正済み') else '未較正'
            more = '　　（%d 桁の算盤・%s）' % (n, cal)
            from . import text as text_mod                  # v8: by the width on screen, not the number of letters
            if text_mod.width(how + more, 25) <= 1240:      # (入門 #1 and #3 went over the screen with len <= 28)
                how += more
            second = {'mul': '　かける数 [ ]', 'div': '　わる数 [ ]'}.get(op, '')
            sub = '変える：計算 [o]　桁数 [1]〜[9]%s　問題数 [+] [−]　ランダム [s]' % second
            if op == 'intro':
                from .procedure_panel import TEJUN_LABELS
                sub = '変える：計算 [o] レッスン [0]〜[%d] 問題数 [+] [−] 手順 [t]（%s）' % (
                    lessons.MAX_LESSON, TEJUN_LABELS[self.tejun_mode()])
        else:
            eq = '' if p['op'] == 'put' else ' ='
            head = '%s%s　　問題 %d / %d　　ステップ %d / %d' % (ptext(p), eq, S['q'] + 1, len(S['problems']),
                                                           S['si'] + 1, len(S['steps']))
            if self._intro() or p['op'] == 'mul':         # 入門 (2026-12-03), かけ算 (2026-12-06): no step count
                head = '%s%s　　問題 %d / %d' % (ptext(p), eq, S['q'] + 1, len(S['problems']))
            if self._tate_problem(p):                     # 縦式: the problem is written vertically (tate)
                head = head.replace(ptext(p) + eq + '　　', '', 1)
            title = st['title'] + ('　✓' if S['done_at'] else '')
            how = ''                                      # only the drawing tells what to do (2026-11-11)
            # 入門: the 計算表 line (st['hint'], 「7は 3をひいて 10をたす」) is not shown any more - the user,
            # 2026-12-03: 「この部分を消して」 (this 「手順なし」 folder has no 手順 panel either)
        if not S['running'] and self._intro():            # 入門: the lesson's points, as the video teaches them
            L = lessons.lesson(self._lesson())
            lines = ['入門 #%d のポイント' % L['no']] + ['・' + t for t in L['points']]
        elif not S['running']:
            lines = ['はじめに（桁数を変えたとき）',
                     '1　使う桁の両端の枠に，マーカーを4枚貼る',
                     '2　config.json の Columns を桁数にして再起動',
                     '3　盤面を %s にして，手を離して [c]' % ('0' * n),
                     '4　[g] で指導を始める']
        start_col, guide = self._start_guide(p, st)
        mk = self.mistake_now()
        if mk:                                            # v5: 間違い - what, in orange, and how to put it right
            how, how_rgb = '間違い：' + self.mistake_words(mk), WRONG_RGB
            sub, start_col = WRONG_HOW[mk['kind']], None
            lines = [SHORT_LEGEND, WRONG_LEGEND]
        else:
            if guide:                                     # 四則演算: where to start, in blue, under the title
                how, how_rgb = guide, START_RGB
            jb = self.judgement() if (S['pause'] and self._wrongcoach()) else None
            if jb and jb['kind'] == 'pause':              # v5: hands away at a 区切り: what comes next
                sub = '途中：次は %s %s' % (circled(jb['group'][0]), group_words(jb['group'][1], self.col_name, n))
        if flash and not S['running']:
            lines = lines[:4]
        drop = fingers_mod.LEGEND_SIZE[1] + 4 if S['running'] else 0   # room for the finger legend (one a line)
        self.view = {
            'head': head, 'head_parts': self._head_parts(p, st, head), 'tate': self._tate(p, st),
            'title': flash or title, 'how': how, 'how_rgb': how_rgb, 'sub': sub, 'start_col': start_col,
            'moves': '\n'.join(lines[:7]), 'moves_y': 398 + drop,
            'labels': self._labels(),
            'kuku': self.kuku_view(),
        }

    def kuku_view(self):
        """かけ算, as in the user's pictures (2026-12-06, 「言葉ではなく視覚的に」): the 九九 of the step now, for the
        green frame round the two columns of its answer and the answer above them.
          {'col': the frame's left column (the answer's tens, its '0' included), 'digits': '08',
           'words': ('にし', 'が', 'はち'), 'first': the problem's first 九九 (スタート),
           'wrong': a one-digit answer put one column left (in the tens): the ✕}
        None: no かけ算 九九 step now."""
        S, st, p = self.S, self.step(), self._problem()
        if not (S['running'] and p and st and st.get('role') == 'product' and S['phase'] != 'done'):
            return None
        sa, sb = str(p['a']), str(p['b'])
        d, m = int(sa[st['ai']]), int(sb[st['bi']])
        prod = d * m
        first = all(s.get('role') != 'product' or s.get('kuku_col') == st['kuku_col']
                    for s in S['steps'][:S['si']])
        wrong = False
        if prod < 10 and S['cur'] is not None and S['si'] > 0:
            n = self._n()
            before = S['steps'][S['si'] - 1]['target']
            off = before + st['digit'] * 10 ** (st['place'] + 1)
            wrong = S['cur'] == off and st['place'] + 1 < n
        return {'col': st['kuku_col'], 'digits': '%02d' % prod, 'words': kuku_words(d, m), 'first': first,
                'wrong': wrong}

    def _start_guide(self, p, st):
        """Where a かけ算 / わり算 starts (2026-11-24, 「始まる桁の場所を少しわかりやすく」): (column, text) for the
        blue dashed box on the drawn abacus and the camera, and the blue line under the title; (None, '')
        for 足し算・引き算 and the ご破算 / first number.
          かけ算 (両落とし)  the column where this 九九's answer starts (its tens, '0' of '04' included):
                            (かけられる数の桁数 + かける数の桁数) columns from the right for the first one;
                            each next one is told from the 九九 before it in the row (1 column right), a
                            row's first one from the first one of the row before (1 column right)
          わり算            the answer's ones (わる数の桁数 + 2 columns from the right), where the left
                            index finger stays"""
        S = self.S
        if not (S['running'] and p and st and S['phase'] != 'done'):
            return None, ''
        n = self._n()
        if st.get('kuku_col') is not None:               # 両落とし: where this 九九's answer starts
            # 2026-12-06: the green frame shows every 九九's place; the blue スタート only on the first one
            kv = self.kuku_view()
            if not (kv and kv['first']):
                return None, ''
            c = st['kuku_col']
            return c, 'スタート：右から %d けた目（%s）' % (n - c, PLACE1[n - 1 - c] + 'の位')
        if st.get('ones_col') is not None:
            c = st['ones_col']
            return c, '青い枠が答えの一の位：右から %d けた目＝わる数 %d 桁＋2' % (n - c, len(str(p['b'])))
        return None, ''

    def _tate(self, p, st):
        """縦式 (2026-12-04, the user: 「上の計算式…横だけど縦で表示」): 入門's 1 桁 + 1 桁 written as on paper,
        the 2nd number under the 1st, right-aligned, its sign on the left, a line under it.
          {'a': '41', 'b': '93', 'sign': '+', 'red': the indices in b drawn red - the digit this step adds /
           subtracts; the whole row when b has 2 digits or more (2026-12-12) - or None}
        None: no problem running, or not 入門's 1 桁 + 1 桁 (the others keep the line at the top)."""
        S = self.S
        if not (S['running'] and self._tate_problem(p)):
            return None
        if p['op'] == 'put':                             # 入門 #0 (2026-12-06, 「数字を置くときに縦で…足し算のように」)
            return {'a': str(p['a']), 'b': '', 'sign': '', 'red': None}
        sb = str(p['b'])
        red = None
        if S['phase'] != 'done' and st and st['kind'] in ('add', 'sub'):
            if len(sb) >= 2:
                # 2026-12-12 (使う人「二けたのときはもう、足す二けた分は赤で…一桁ずつではなく、行ごとで」):
                # the whole 2nd number red, in every step that adds / subtracts it
                red = list(range(len(sb)))
            else:
                i = len(sb) - 1 - st['place']
                red = [i] if 0 <= i < len(sb) else None
        # 正解 (2026-12-07, 使う人「正解の盤面でしたら正解の数字を線の下に」): the answer under the line
        ans = str(p['ans']) if S.get('stamp_at') else ''
        return {'a': str(p['a']), 'b': sb, 'sign': OP_SIGN[p['op']], 'red': red, 'ans': ans}

    def _tate_problem(self, p):
        """縦式 for 入門's 足し算・引き算: first 1 桁 + 1 桁 only (the user, 2026-12-04: 「入門での一桁の足し算のみ」),
        then 1 桁 − 1 桁 (「入門１の時引き算も同じく」, 2026-12-05 「入門の2の6-3や引き算も縦に」); since 2026-12-05 also
        the 2 桁 ones (13 − 6, #5's 41 + 93: 「入門の二桁もこんな感じの表示に」)."""
        return bool(p and self._intro() and p['op'] in ('add', 'sub', 'put'))   # put: 入門 #0 (2026-12-06)

    def _head_parts(self, p, st, head):
        """The problem line in pieces [(text, red?)] (Red Digit, 2026-11-23; 四則演算 2026-11-24).
          足し算・引き算  the digit of the 2nd number this step adds / subtracts
          かけ算          the digit of the かけられる数 and the digit of the かける数 of this 九九
          わり算          たてる: the head of the わる数 (what the answer's digit is found with);
                          引く: the digit of the わる数 that the たてた数 is multiplied by
        None: the line in one colour."""
        S = self.S
        if not (S['running'] and S['phase'] != 'done' and p and st and st['kind'] in ('add', 'sub')):
            return None
        if self._tate_problem(p):                            # 縦式: the red digit is in the vertical formula
            return None
        sa, sb = str(p['a']), str(p['b'])
        off_b = len(sa) + 3                                  # ptext: a, ' ', the sign, ' ', b
        red = set()
        role = st.get('role')
        if p['op'] in ('add', 'sub'):
            i = len(sb) - 1 - st['place']
            if not 0 <= i < len(sb):
                return None
            red.add(off_b + i)
        elif role == 'product':
            red |= {st['ai'], off_b + st['bi']}
        elif role in ('quotient', 'subtract'):
            red.add(off_b + st.get('bi', 0))
        else:
            return None
        parts = []
        for k, ch in enumerate(head):
            r = k in red
            if parts and parts[-1][1] == r:
                parts[-1] = (parts[-1][0] + ch, r)
            else:
                parts.append((ch, r))
        return parts

    def schema_geom(self):
        """The drawn abacus's geometry (schema_geometry).  入門 (2026-12-05, the user: 「ARマーカーの全部では
        なくて3～4桁までの絵を表示して その左に式を置く」): while a problem runs only the right Introcolumns
        columns (4; 0 = all) are drawn, more when the problem, the board or a 間違い needs them, and with
        the 縦式 they start at INTRO_LEFT, the formula left of them."""
        n = self._n()
        S = self.S
        k = int(self.c.get('Introcolumns', 4) or 0)
        p = self._problem() if S['running'] else None
        if not (p and self._intro() and k > 0):
            return schema_geometry(n)
        vals = [p.get('a', 0), p.get('b', 0), p.get('ans', 0), S['cur'] or 0]
        vals += [st.get('target', 0) or 0 for st in S['steps']]
        need = max(len(str(abs(int(x)))) for x in vals)
        wrong = self.guide()['wrong_cols']
        if wrong:
            need = max(need, n - min(wrong))
        k = max(k, need)
        if k >= n:
            return schema_geometry(n)
        return schema_geometry(n, show=k, left=INTRO_LEFT if self._tate_problem(p) else 84)

    def _labels(self):
        """Japanese labels on the drawn abacus (place names, row names): (x, y of the text's bottom, text).
        The place names count from the answer's ones digit: the last column, except in a わり算, where
        the answer's ones is (digits of the わる数 + 1) columns left of it and the columns right of it
        (what is left of the わられる数, the remainder) have no name."""
        n = self._n()
        g = self.schema_geom()
        p = self._problem() if self.S['running'] else None
        ones = answer_ones(p, n) if p else n - 1
        out = []
        for c in range(g['first'], n):
            k = ones - c
            label = PLACE1[k] if 0 <= k < len(PLACE1) else ''
            out.append((g['xs'][c] - 11 * len(label), g['label_y'], label))
        if self.S['running']:
            x = max(6, g['row_x'])
            out.append((x, g['now_y'], 'いま'))
            out.append((x, g['goal_y'], 'めざす'))
        return out
