# soroban/procedure_panel.py
"""入門モード右下の手順パネル（案A: visual / 案B: simple 両対応）。
既存の _schema / _ar には触れず、render.over() にそのまま渡せる
premultiplied float32 RGBA (height, width, 4) を返す。

単体プレビュー:
    python soroban/procedure_panel.py
    -> tools/test_out/panel_preview_*.png（案A・案Bの比較画像）
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 単体実行時の import 補助
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from soroban import path as repo_path
from soroban.coach_plan import FINGER_HOW, PLACES, beads, circled, digits_of, groups, technique
from soroban.fingers import FILES as FINGER_FILES
from soroban.fingers import KEY as FINGER_KEY

PANEL_X, PANEL_Y = 680, 476
PANEL_W, PANEL_H = 580, 232

TEJUN_MODES = ('off', 'visual', 'simple')
TEJUN_LABELS = {'off': 'なし', 'visual': 'A: 図解', 'simple': 'B: シンプル'}

# render.py と完全統一したダーク配色（RGB）
COL_BG = (22, 26, 32)
COL_CARD = (30, 35, 44)
COL_BORDER = (62, 70, 86)
COL_TEXT = (242, 245, 247)
COL_MUTED = (165, 174, 188)
COL_IN = (61, 220, 132)       # render.IN_COL（緑：入れる）
COL_OUT = (255, 79, 163)      # render.OUT_COL（桃：払う）
COL_GOAL = (255, 214, 64)     # render.GOAL_COL（黄：いまの強調枠）
COL_UNDER = (255, 118, 84)    # 分解対象の下線・分岐矢印
COL_DONE_BG = (38, 43, 52)
COL_DONE_FG = (118, 126, 140)
COL_TODO_FG = (130, 138, 152)
COL_FOCUS_BG = (54, 50, 32)
COL_MENTAL_BG = (26, 33, 46)
COL_BEAD = (150, 104, 62)
COL_BEAD_EDGE = (92, 62, 36)
COL_FRAME = (182, 172, 154)
COL_BEAM = (222, 222, 216)

_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_ICON_CACHE: dict[str, Image.Image | None] = {}


@dataclass
class FormulaTerm:
    step_no: int
    sign: Literal['+', '-']
    value: int
    state: Literal['done', 'current', 'todo'] = 'todo'


@dataclass
class MentalBox:
    equation: str              # 例: "7 = 5 + 2", "4 + 1 = 5", "5 + 5 = 10", "10 − 9 = 1"
    note: str                  # 短い補足（1行）
    heaven_total: int = 0      # 0 or 1
    earth_total: int = 0       # 0..4
    heaven_used: bool = False
    earth_used: int = 0


@dataclass
class CurrentMove:
    step_no: int
    label: str                 # 例: "2 を入れる", "5 を払う", "10 を入れる"（左の位：札と同じ数）
    place_name: str            # 例: "一の位", "十の位"
    how_short: str             # 例: "親指の腹で上げる"
    finger: str                # 'thumb' | 'index_down' | 'index_nail' | 'both'
    way: Literal['in', 'out']  # 緑 / 桃
    arrow_dir: Literal['up', 'down']
    target: Literal['heaven', 'earth', 'both']
    count: int = 1
    cur_heaven_down: bool = False
    cur_earth_up: int = 0


@dataclass
class ProcedureState:
    place_badge: str           # 2桁問題など十の位以上のとき "十の位"、一の位のみは ""
    expr_left: str             # 例: "6", "12"
    expr_op: str               # "+" or "−"
    expr_target: str           # 例: "7"
    terms: list[FormulaTerm] = field(default_factory=list)
    current: CurrentMove | None = None
    mental: MentalBox | None = None
    done_count: int = 0
    total_count: int = 0
    all_done: bool = False


def _font(px: int, bold: bool = False):
    key = (px, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    files = (
        [r'C:\Windows\Fonts\meiryob.ttc', r'C:\Windows\Fonts\YuGothB.ttc', r'C:\Windows\Fonts\meiryo.ttc']
        if bold else
        [r'C:\Windows\Fonts\meiryo.ttc', r'C:\Windows\Fonts\YuGothM.ttc', r'C:\Windows\Fonts\msgothic.ttc']
    )
    for fp in files:
        if os.path.exists(fp):
            try:
                f = ImageFont.truetype(fp, px)
                _FONT_CACHE[key] = f
                return f
            except OSError:
                pass
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def _icon(name: str) -> Image.Image | None:
    if name not in _ICON_CACHE:
        fname = FINGER_FILES.get(name)
        p = repo_path('assets', fname) if fname else ''
        if p and os.path.exists(p):
            try:
                _ICON_CACHE[name] = Image.open(p).convert('RGBA')
            except OSError:
                _ICON_CACHE[name] = None
        else:
            _ICON_CACHE[name] = None
    return _ICON_CACHE[name]


def _arrow_dir(part: str, way: str) -> Literal['up', 'down']:
    if part == 'earth':
        return 'up' if way == 'in' else 'down'
    return 'down' if way == 'in' else 'up'


def _build_mental(start: int, st: dict, n: int, now_num: int | None, done: set[int]) -> MentalBox | None:
    """5の補数 / 10の補数 / combo のときだけ『頭の中』情報を生成（北川・鈴木 2022 図7準拠）。
    式（2026-12-12、使う人「頭の中のイメージは5+5で繰り上がるイメージじゃないの？」、17−9 について「このときは
    10-9は1という感じじゃない頭の中」）：足すときは足す数とその相棒で「あわせて 10／5」（9+5 は 5 + 5 = 10、
    8+4 は 4 + 6 = 10、4+1 は 1 + 4 = 5）、引くときは「10／5 から引いた残り」（17−9 は 10 − 9 = 1、
    6−3 は 5 − 3 = 2）。前は足すときも 10 − 5 = 5 の形だった。"""
    op = st['kind']
    y, place = st['digit'], st['place']
    tname, thow = technique(start, y, place, op, n)

    if tname.startswith('直接'):
        return None

    # 5の補数
    if tname.startswith('5の補数'):
        c5 = 5 - y
        if op == 'add':
            return MentalBox(
                equation=f'{y} + {c5} = 5',
                note=f'5 を入れて {c5} を払う',
                heaven_total=1, earth_total=c5,
                heaven_used=(1 in done), earth_used=(c5 if 2 in done else 0),
            )
        return MentalBox(
            equation=f'5 − {y} = {c5}',
            note=f'{c5} を入れて 5 を払う',
            heaven_total=1, earth_total=c5,
            heaven_used=(2 in done), earth_used=(c5 if 1 in done else 0),
        )

    # 10の補数 + 5の補数（combo: 例 6+7, 13-6）
    if tname.startswith('10の補数') and '5の補数' in thow:
        if op == 'add':
            e = y - 5
            if now_num == 1:
                return MentalBox(
                    equation=f'{y} = 5 + {e}',
                    note=f'まず {e} を入れる（5 は頭の中）',
                    heaven_total=1, earth_total=e,
                    heaven_used=False, earth_used=0,
                )
            if now_num == 2:
                return MentalBox(
                    equation='5 + 5 = 10',
                    note='頭の中の 5 と合わせて 10 → 5 を払う',
                    heaven_total=1, earth_total=e,
                    heaven_used=False, earth_used=e,
                )
            return MentalBox(
                equation='5 + 5 = 10',
                note='左の位に 10 を入れる',
                heaven_total=1, earth_total=e,
                heaven_used=True, earth_used=e,
            )
        z = 10 - y
        c5 = 5 - z
        if now_num == 1:
            return MentalBox(
                equation=f'10 − {y} = {z}',
                note=f'10 を払って，あとで {z} を入れる',
                heaven_total=1, earth_total=c5,
                heaven_used=False, earth_used=0,
            )
        return MentalBox(
            equation=f'{z} + {c5} = 5',
            note=f'5 を入れて {c5} を払う',
            heaven_total=1, earth_total=c5,
            heaven_used=(2 in done), earth_used=(c5 if 3 in done else 0),
        )

    # 10の補数（combo 以外: 例 12-8, 8+4）
    if tname.startswith('10の補数'):
        z = 10 - y
        zh, ze = beads(z)
        ht = 1 if zh else 0
        if op == 'add':
            # z を払ってから左の位に 10 を入れる
            e_done = (1 in done) if ze > 0 else True
            h_done = ((2 in done) if ze > 0 else (1 in done)) if ht else False
            return MentalBox(
                equation=f'{y} + {z} = 10',
                note=f'{z} を払って 10 を入れる',
                heaven_total=ht, earth_total=ze,
                heaven_used=h_done, earth_used=(ze if e_done else 0),
            )
        # 10 を払ってから z を入れる
        z_done = (2 in done)
        return MentalBox(
            equation=f'10 − {y} = {z}',
            note=f'10 を払って {z} を入れる',
            heaven_total=ht, earth_total=ze,
            heaven_used=(ht > 0 and z_done), earth_used=(ze if z_done else 0),
        )
    return None


def build_state(co) -> ProcedureState | None:
    """Coach の現在状態から右下手順パネル用の ProcedureState を組み立てる。
    入門モードの足す・引く以外、または間違い指導中・未確定時は None を返す。"""
    mf = co.move_focus()
    if mf is None:
        return None
    S, st = co.S, co.step()
    if not (S['running'] and st and st['kind'] in ('add', 'sub')):
        return None

    from soroban.coach import step_start
    start = step_start(S)
    if start is None:
        return None

    n = co._n()
    ref = groups(start, st, n)
    if not ref:
        return None

    now_num = mf['now']
    done_set = mf['done']
    all_done = bool(S['done_at']) or (now_num is None and len(done_set) == len(ref))

    # 分解式の各項（Coach の矢印番号と完全一致）
    terms: list[FormulaTerm] = []
    for num, ms in ref:
        rel = st['col'] - ms[0][0]
        delta = sum((5 if part == 'heaven' else cnt) * (1 if d == 'in' else -1) for _, part, d, cnt in ms)
        val = abs(delta) * (10 ** max(0, rel))
        sign: Literal['+', '-'] = '+' if delta >= 0 else '-'
        if num in done_set:
            tstate: Literal['done', 'current', 'todo'] = 'done'
        elif num == now_num:
            tstate = 'current'
        else:
            tstate = 'todo'
        terms.append(FormulaTerm(step_no=num, sign=sign, value=val, state=tstate))

    # いま動かす1手
    cur_move: CurrentMove | None = None
    if now_num is not None and not all_done:
        match = next((ms for num, ms in ref if num == now_num), None)
        if match:
            c = match[0][0]
            # 2026-12-12 (使う人「札の+10と説明の1を入れるもそろえて」): the card says the same number as the
            # chip - a bead on the column left of the step's is 10 (the chip's +10), so 「10 を入れる」, not
            # 「1 を入れる」; two columns left, 100
            mult = 10 ** max(0, st['col'] - c)
            cur_val = S['cur'] if S['cur'] is not None else start
            ch, ce = beads(digits_of(cur_val, n)[c])
            place_name = co.col_name(c)
            if len(match) == 2:
                e_cnt = next(m[3] for m in match if m[1] == 'earth')
                cur_move = CurrentMove(
                    step_no=now_num,
                    label=f'{(5 + e_cnt) * mult} を入れる',
                    place_name=place_name,
                    how_short='人差し指と親指で同時につまむ',
                    finger='both',
                    way='in',
                    arrow_dir='up',
                    target='both',
                    count=e_cnt,
                    cur_heaven_down=ch,
                    cur_earth_up=ce,
                )
            else:
                _, part, d, cnt = match[0]
                val1 = 5 if part == 'heaven' else cnt
                cur_move = CurrentMove(
                    step_no=now_num,
                    label=f'{val1 * mult} を{"入れる" if d == "in" else "払う"}',
                    place_name=place_name,
                    how_short=FINGER_HOW[(part, d)],
                    finger=FINGER_KEY[(part, d)],
                    way=d,
                    arrow_dir=_arrow_dir(part, d),
                    target=part,
                    count=cnt,
                    cur_heaven_down=ch,
                    cur_earth_up=ce,
                )

    # 上段の元の式（1桁はそのまま、2桁以上の十の位などは位バッジ＋その桁の数字）
    place = st['place']
    col_digit = digits_of(start, n)[st['col']]
    if place == 0 and start < 20:
        expr_left = str(start)
        place_badge = ''
    else:
        expr_left = str(col_digit)
        place_badge = PLACES[place]

    mental = _build_mental(start, st, n, now_num, done_set)
    return ProcedureState(
        place_badge=place_badge,
        expr_left=expr_left,
        expr_op='+' if st['kind'] == 'add' else '−',
        expr_target=str(st['digit']),
        terms=terms,
        current=cur_move,
        mental=mental,
        done_count=len(done_set),
        total_count=len(ref),
        all_done=all_done,
    )


# ---- 描画ヘルパ -----------------------------------------------------------------------
def _draw_dashed_rect(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], color, dash=6, gap=4, width=2):
    x0, y0, x1, y1 = box
    for x in range(x0, x1, dash + gap):
        draw.line([(x, y0), (min(x + dash, x1), y0)], fill=color, width=width)
        draw.line([(x, y1), (min(x + dash, x1), y1)], fill=color, width=width)
    for y in range(y0, y1, dash + gap):
        draw.line([(x0, y), (x0, min(y + dash, y1))], fill=color, width=width)
        draw.line([(x1, y), (x1, min(y + dash, y1))], fill=color, width=width)


def _draw_bead(draw: ImageDraw.ImageDraw, cx: int, cy: int, rx: int, ry: int, fill, outline):
    pts = [
        (cx - rx, cy), (cx - rx // 2, cy - ry), (cx + rx // 2, cy - ry),
        (cx + rx, cy), (cx + rx // 2, cy + ry), (cx - rx // 2, cy + ry),
    ]
    draw.polygon(pts, fill=fill, outline=outline)


def _draw_arrow(draw: ImageDraw.ImageDraw, cx: int, y0: int, y1: int, direction: str, color, width=4):
    draw.line([(cx, y0), (cx, y1)], fill=color, width=width)
    hd = 6 + width // 2
    if direction == 'up':
        draw.polygon([(cx, y0 - 4), (cx - hd, y0 + hd), (cx + hd, y0 + hd)], fill=color)
    else:
        draw.polygon([(cx, y1 + 4), (cx - hd, y1 - hd), (cx + hd, y1 - hd)], fill=color)


def _paste_icon(canvas: Image.Image, name: str, cx: int, cy: int, size: int):
    ic = _icon(name)
    if ic is None:
        return
    sc = ic.resize((size, size), Image.Resampling.LANCZOS)
    canvas.alpha_composite(sc, (int(cx - size // 2), int(cy - size // 2)))


def _draw_formula_header(draw: ImageDraw.ImageDraw, st: ProcedureState, x: int, y: int, w: int, large: bool) -> int:
    """上段: 分岐つきの分解式（例: 6 + 7 -> └▶ ①+2 ②−5 ③+10）。使用した下端 y を返す。"""
    f_badge = _font(13, bold=True)
    f_expr = _font(23 if large else 20, bold=True)
    f_term = _font(20 if large else 18, bold=True)

    cx = x + 4
    if st.place_badge:
        bw = int(f_badge.getlength(st.place_badge)) + 14
        draw.rounded_rectangle([cx, y + 3, cx + bw, y + 25], radius=6, fill=(48, 62, 84), outline=(92, 118, 156))
        draw.text((cx + 7, y + 5), st.place_badge, font=f_badge, fill=COL_TEXT)
        cx += bw + 10

    s_left = st.expr_left + ' '
    s_op = st.expr_op + ' '
    s_tgt = st.expr_target
    draw.text((cx, y), s_left, font=f_expr, fill=COL_TEXT)
    cx += int(f_expr.getlength(s_left))
    op_x0 = cx
    draw.text((cx, y), s_op, font=f_expr, fill=COL_TEXT)
    cx += int(f_expr.getlength(s_op))
    draw.text((cx, y), s_tgt, font=f_expr, fill=COL_TEXT)
    tgt_x1 = cx + int(f_expr.getlength(s_tgt))

    # 分解対象（例: "+ 7"）の下線＋折れ線矢印 └▶
    line_y = y + (30 if large else 27)
    draw.line([(op_x0 - 2, line_y), (tgt_x1 + 2, line_y)], fill=COL_UNDER, width=3)

    bx = (op_x0 + tgt_x1) // 2
    chip_y = line_y + 8
    chip_h = 34 if large else 30
    mid_y = chip_y + chip_h // 2
    draw.line([(bx, line_y), (bx, mid_y), (bx + 18, mid_y)], fill=COL_UNDER, width=3)
    draw.polygon([(bx + 24, mid_y), (bx + 15, mid_y - 5), (bx + 15, mid_y + 5)], fill=COL_UNDER)

    tx = bx + 30
    for term in st.terms:
        prefix = '✓' if term.state == 'done' else circled(term.step_no)
        txt = f'{prefix}{term.sign}{term.value}'
        tw = int(f_term.getlength(txt)) + 16
        if tx + tw > x + w - 4:
            tx = x + 16
            chip_y += chip_h + 6

        if term.state == 'current':
            bg, bd, bw_ = COL_FOCUS_BG, COL_GOAL, 3
            fg = COL_IN if term.sign == '+' else COL_OUT
        elif term.state == 'done':
            bg, bd, bw_ = COL_DONE_BG, COL_BORDER, 1
            fg = COL_DONE_FG
        else:
            bg, bd, bw_ = COL_CARD, COL_BORDER, 1
            fg = COL_TODO_FG

        draw.rounded_rectangle([tx, chip_y, tx + tw, chip_y + chip_h], radius=8, fill=bg, outline=bd, width=bw_)
        draw.text((tx + 8, chip_y + (4 if large else 3)), txt, font=f_term, fill=fg)
        tx += tw + 8

    return chip_y + chip_h + 8


def _draw_mini_rod(canvas: Image.Image, draw: ImageDraw.ImageDraw, mv: CurrentMove, box: tuple[int, int, int, int]):
    """案A用: 1桁ミニ珠イラスト＋動かす珠の色塗り＋矢印＋既存指アイコン。"""
    x0, y0, x1, y1 = box
    cx = (x0 + x1) // 2 + 4
    h = y1 - y0
    rx = min(20, (x1 - x0) // 3)
    ry = max(5, h // 18)

    # 枠・串・梁
    draw.rectangle([x0 + 18, y0 + 2, x1 - 4, y0 + 6], fill=COL_FRAME)
    draw.rectangle([x0 + 18, y1 - 6, x1 - 4, y1 - 2], fill=COL_FRAME)
    draw.line([(cx, y0 + 6), (cx, y1 - 6)], fill=COL_FRAME, width=2)
    beam_y = y0 + int(h * 0.30)
    draw.rectangle([x0 + 16, beam_y - 3, x1 - 2, beam_y + 3], fill=COL_BEAM)

    hl = COL_IN if mv.way == 'in' else COL_OUT

    # 五珠
    hy = beam_y - ry - 5 if mv.cur_heaven_down else y0 + 6 + ry + 3
    h_act = mv.target in ('heaven', 'both')
    _draw_bead(draw, cx, hy, rx, ry, hl if h_act else COL_BEAD, COL_TEXT if h_act else COL_BEAD_EDGE)

    # 一珠 4つ
    etop, ebot = beam_y + 6, y1 - 8
    sh = (ebot - etop) / 5.0
    act_e: set[int] = set()
    if mv.target in ('earth', 'both'):
        if mv.way == 'in':
            act_e = set(range(mv.cur_earth_up, min(4, mv.cur_earth_up + mv.count)))
        else:
            act_e = set(range(max(0, mv.cur_earth_up - mv.count), mv.cur_earth_up))

    for i in range(4):
        slot = i if i < mv.cur_earth_up else i + 1
        cy = int(etop + (slot + 0.5) * sh)
        is_a = i in act_e
        _draw_bead(draw, cx, cy, rx, ry, hl if is_a else COL_BEAD, COL_TEXT if is_a else COL_BEAD_EDGE)

    # 動かす方向の矢印（左側）
    ax = x0 + 8
    if mv.target == 'both':
        _draw_arrow(draw, ax, y0 + 10, beam_y - 6, 'down', hl, width=3)
        _draw_arrow(draw, ax, beam_y + 12, y1 - 12, 'up', hl, width=3)
    elif mv.target == 'heaven':
        _draw_arrow(draw, ax, y0 + 10, beam_y - 6, mv.arrow_dir, hl, width=4)
    else:
        _draw_arrow(draw, ax, beam_y + 14, y1 - 12, mv.arrow_dir, hl, width=4)

    # 右下に既存の指アイコンを重ねる
    if mv.finger == 'both':
        _paste_icon(canvas, 'index_down', x1 - 12, beam_y - 12, 26)
        _paste_icon(canvas, 'thumb', x1 - 12, y1 - 18, 26)
    else:
        _paste_icon(canvas, mv.finger, x1 - 10, y1 - 18, 30)


def _draw_mental_box(draw: ImageDraw.ImageDraw, mb: MentalBox, box: tuple[int, int, int, int]):
    """案A用: 補数・combo時の『頭の中』点線枠（短い式＋珠アイコン）。"""
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=COL_MENTAL_BG)
    _draw_dashed_rect(draw, box, COL_MUTED, dash=5, gap=4, width=1)

    f_tag = _font(12, bold=True)
    f_eq = _font(15, bold=True)
    f_note = _font(12, bold=False)

    draw.text((x0 + 8, y0 + 4), '頭の中', font=f_tag, fill=COL_GOAL)
    draw.text((x0 + 56, y0 + 2), mb.equation, font=f_eq, fill=COL_TEXT)
    draw.text((x0 + 8, y0 + 25), mb.note, font=f_note, fill=COL_MUTED)

    # 右端に小さな珠アイコンで「残り」を表示
    ix = x1 - 18
    iy = (y0 + y1) // 2 + 2
    for i in range(mb.earth_total - 1, -1, -1):
        used = i < mb.earth_used
        _draw_bead(draw, ix, iy, 9, 5, COL_DONE_BG if used else COL_IN, COL_DONE_FG if used else COL_TEXT)
        if used:
            draw.text((ix - 4, iy - 8), '✓', font=f_tag, fill=COL_DONE_FG)
        ix -= 22
    if mb.heaven_total:
        _draw_bead(draw, ix - 4, iy, 11, 6, COL_DONE_BG if mb.heaven_used else COL_GOAL,
                   COL_DONE_FG if mb.heaven_used else COL_TEXT)
        draw.text((ix - 8, iy - 8), '✓' if mb.heaven_used else '5', font=f_tag,
                  fill=COL_DONE_FG if mb.heaven_used else (20, 20, 20))


def _draw_footer(draw: ImageDraw.ImageDraw, st: ProcedureState, x: int, y: int, w: int, mode: str):
    """下段: ステップ進捗ドット + [t] 切替表示。"""
    if st.total_count > 1:
        r, gap = 5, 24
        cy, cx = y + 9, x + 12
        for i in range(st.total_count):
            if i > 0:
                lcol = COL_IN if i <= st.done_count else COL_BORDER
                draw.line([(cx - gap + r, cy), (cx - r, cy)], fill=lcol, width=2)
            if i < st.done_count:
                fill = COL_IN
            elif i == st.done_count and not st.all_done:
                fill = COL_GOAL
            else:
                fill = COL_BORDER
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
            cx += gap
        prog = f'{min(st.done_count + (0 if st.all_done else 1), st.total_count)} / {st.total_count}'
        draw.text((cx + 2, y + 1), prog, font=_font(12, bold=True), fill=COL_MUTED)

    tag = f'[t] 手順表示：{TEJUN_LABELS.get(mode, mode)}'
    f_tag = _font(12, bold=False)
    tw = int(f_tag.getlength(tag))
    draw.text((x + w - tw - 4, y + 1), tag, font=f_tag, fill=COL_MUTED)


def draw_procedure_panel(
    st: ProcedureState,
    style: str = 'visual',
    width: int = PANEL_W,
    height: int = PANEL_H,
) -> np.ndarray:
    """premultiplied float32 RGBA (height, width, 4) を返す（render.over でそのまま合成可能）。"""
    img = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    if style == 'off':
        return np.zeros((height, width, 4), np.float32)

    draw = ImageDraw.Draw(img)
    pad = 10
    draw.rounded_rectangle([1, 1, width - 2, height - 2], radius=12, fill=COL_BG + (255,), outline=COL_BORDER, width=2)

    y_body = _draw_formula_header(draw, st, pad, 8, width - pad * 2, large=(style == 'simple'))
    footer_h = 22
    body_bot = height - footer_h - 6

    draw.rounded_rectangle([pad, y_body, width - pad, body_bot], radius=10, fill=COL_CARD + (255,), outline=COL_BORDER)

    if st.all_done or st.current is None:
        msg = '✓ このステップ できました' if st.all_done else '盤面を読み取っています…'
        f_ok = _font(22, bold=True)
        mw = int(f_ok.getlength(msg))
        draw.text(((width - mw) // 2, (y_body + body_bot) // 2 - 14), msg, font=f_ok,
                  fill=COL_IN if st.all_done else COL_MUTED)
    elif style == 'visual':
        # --- 案A: 論文忠実ビジュアル型（ミニ珠＋指アイコン＋頭の中） ---
        mv = st.current
        hl = COL_IN if mv.way == 'in' else COL_OUT
        rod_box = (pad + 8, y_body + 6, pad + 104, body_bot - 6)
        _draw_mini_rod(img, draw, mv, rod_box)

        rx = rod_box[2] + 14
        ry = y_body + 6
        draw.text((rx, ry), f'{circled(mv.step_no)} {mv.label}', font=_font(21, bold=True), fill=hl)
        draw.text((rx, ry + 28), f'{mv.place_name} ／ {mv.how_short}', font=_font(13), fill=COL_MUTED)

        if st.mental is not None and body_bot - (ry + 50) >= 44:
            _draw_mental_box(draw, st.mental, (rx, ry + 50, width - pad - 8, body_bot - 6))
    else:
        # --- 案B: 超シンプル・矢印連動型（大きめ指アイコン＋矢印＋1手＋1行メモ） ---
        mv = st.current
        hl = COL_IN if mv.way == 'in' else COL_OUT
        mid_y = (y_body + body_bot) // 2
        if mv.finger == 'both':
            _paste_icon(img, 'index_down', pad + 36, mid_y - 18, 36)
            _paste_icon(img, 'thumb', pad + 36, mid_y + 18, 36)
        else:
            _paste_icon(img, mv.finger, pad + 42, mid_y, 56)

        ax = pad + 88
        if mv.target == 'both':
            _draw_arrow(draw, ax, y_body + 14, mid_y - 6, 'down', hl, width=5)
            _draw_arrow(draw, ax, mid_y + 6, body_bot - 14, 'up', hl, width=5)
        else:
            _draw_arrow(draw, ax, y_body + 18, body_bot - 18, mv.arrow_dir, hl, width=6)

        rx = ax + 24
        ry = y_body + 10
        draw.text((rx, ry), f'{circled(mv.step_no)} {mv.label}', font=_font(25, bold=True), fill=hl)
        draw.text((rx, ry + 34), f'{mv.place_name}（{mv.how_short}）', font=_font(15, bold=True), fill=COL_TEXT)
        if st.mental is not None:
            draw.text((rx, ry + 60), f'考え方：{st.mental.equation}（{st.mental.note}）',
                      font=_font(13), fill=COL_GOAL)

    _draw_footer(draw, st, pad, height - footer_h - 2, width - pad * 2, style)

    arr = np.asarray(img, dtype=np.float32)
    arr[:, :, :3] *= arr[:, :, 3:4] * (1.0 / 255.0)   # premultiplied RGBA (render.over 準拠)
    return arr


# ---- 単体プレビュー（python soroban/procedure_panel.py） -------------------------------
def _demo():
    samples = [
        ('comp5_2plus4', ProcedureState(
            place_badge='', expr_left='2', expr_op='+', expr_target='4',
            terms=[FormulaTerm(1, '+', 5, 'current'), FormulaTerm(2, '-', 1, 'todo')],
            current=CurrentMove(1, '5 を入れる', '一の位', '人差し指の腹で下げる', 'index_down', 'in', 'down', 'heaven', 1, False, 2),
            mental=MentalBox('4 + 1 = 5', '5 を入れて 1 を払う', 1, 1, False, 0),
            done_count=0, total_count=2,
        )),
        ('combo_6plus7', ProcedureState(
            place_badge='', expr_left='6', expr_op='+', expr_target='7',
            terms=[FormulaTerm(1, '+', 2, 'current'), FormulaTerm(2, '-', 5, 'todo'), FormulaTerm(3, '+', 10, 'todo')],
            current=CurrentMove(1, '2 を入れる', '一の位', '親指の腹で上げる', 'thumb', 'in', 'up', 'earth', 2, True, 1),
            mental=MentalBox('7 = 5 + 2', 'まず 2 を入れる（5 は頭の中）', 1, 2, False, 0),
            done_count=0, total_count=3,
        )),
        ('comp10_12minus8', ProcedureState(
            place_badge='', expr_left='12', expr_op='−', expr_target='8',
            terms=[FormulaTerm(1, '-', 10, 'done'), FormulaTerm(2, '+', 2, 'current')],
            current=CurrentMove(2, '2 を入れる', '一の位', '親指の腹で上げる', 'thumb', 'in', 'up', 'earth', 2, False, 2),
            mental=MentalBox('10 − 8 = 2', '10 を払って 2 を入れる', 0, 2, False, 0),
            done_count=1, total_count=2,
        )),
    ]
    out_dir = Path(repo_path('tools', 'test_out'))
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, st in samples:
        a = cv2.cvtColor(cv2.convertScaleAbs(draw_procedure_panel(st, 'visual')[:, :, :3]), cv2.COLOR_RGB2BGR)
        b = cv2.cvtColor(cv2.convertScaleAbs(draw_procedure_panel(st, 'simple')[:, :, :3]), cv2.COLOR_RGB2BGR)
        gap = np.full((PANEL_H, 16, 3), 60, dtype=np.uint8)
        out = out_dir / f'panel_preview_{name}.png'
        cv2.imencode('.png', np.hstack([a, gap, b]))[1].tofile(str(out))
        print('saved:', out)


if __name__ == '__main__':
    _demo()