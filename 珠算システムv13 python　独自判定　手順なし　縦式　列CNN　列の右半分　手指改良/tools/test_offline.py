"""Offline check of 珠算システムv5 (Python版・四則演算), without the camera or the abacus.

  run.bat を使わずに:  uv run tools/test_offline.py [out_dir]

1. pipeline: a real 7-digit board photo (tools/samples, from the dataset of 2026-11-18) is put into a
   synthetic 1280x720 camera picture with ArUco markers 0-3 at its corners.  The detector must find the
   board.  Reading without a CNN (2026-12-05): before [c] the rule-based reader stands in; [c] on a
   board at 0 (made from a photo: each column's bead and gap patches put where 0 has them) learns the
   colours; then the colour reader must read the number in each file name.  A [c] on a board that is
   not at 0 is refused.  The test's [c] writes into out_dir/models, never into models/.
2. coaching: readings are fed to the coach for one whole problem (ご破算 -> a を置く -> b の各桁).
3. 間違いの指導 (v5, 「区切り以外は間違い」): 3 + 2 with a 区切り (途中, no 間違い), a move stopped part way, beads
   moved the other way and in another column (間違い after two readings, the words, the orange, the arrows
   that put it right), put right with the hands away and with a hand still on the board, 4 + 3 in
   another order than taught (間違い, 順番), the count in the log and on the end screen.
4. 四則演算: the keys, かけ算 / わり算 played through.
5. 毎回ちがう問題.  6. the end screen and key r.  7. ご破算 first (v4's fix).
Screens are saved as PNGs in tools/test_out (or out_dir), for looking at.
"""
import glob
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from soroban import abacus_lib, coach as coach_mod, coach_plan, config, text as text_mod  # noqa: E402
from soroban.coach import Coach                                                          # noqa: E402
from soroban.detector import Detector                                                    # noqa: E402
from soroban.fingers import Fingers                                                      # noqa: E402
from soroban.render import render                                                        # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'tools', 'test_out')
os.makedirs(OUT, exist_ok=True)
fails = []


def check(ok, what):
    print(('ok    ' if ok else 'FAIL  ') + what)
    if not ok:
        fails.append(what)


def frame_with_board(board, x0=220, y0=120, mk=70):
    """A camera picture: the board photo (board units = the quad) with the four markers in its corners."""
    h, w = board.shape[:2]
    img = np.full((720, 1280, 3), (70, 78, 86), np.uint8)
    img[y0:y0 + h, x0:x0 + w] = board
    d = abacus_lib.aruco_dict('DICT_4X4_50')
    spots = ((x0, y0), (x0 + w - mk, y0), (x0 + w - mk, y0 + h - mk), (x0, y0 + h - mk))
    for mid, (mx, my) in zip((0, 1, 2, 3), spots):
        m = cv2.aruco.generateImageMarker(d, mid, mk - 10)
        img[my:my + mk, mx:mx + mk] = 255
        img[my + 5:my + mk - 5, mx + 5:mx + mk - 5] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    return img


def save(name, img):
    cv2.imencode('.png', img)[1].tofile(os.path.join(OUT, name))


def orange(img, area):
    """Pixels of the 間違い orange (render.WRONG_COL, BGR 40, 140, 255) in an area (x0, y0, x1, y1) of the screen."""
    x0, y0, x1, y1 = area
    d = np.abs(img[y0:y1, x0:x1, :3].astype(np.int32) - np.array([40, 140, 255])).sum(axis=2)
    return int((d < 30).sum())


SCHEMA, CAMERA = (20, 72, 660, 430), (680, 72, 1260, 388)     # the drawn abacus (without its digit rows), the camera
cfg = config.load(os.path.join(HERE, 'config.json'))
cfg['coach']['Outdir'] = os.path.join(OUT, 'coach')     # the test's session logs stay out of coach/
GEO = os.path.join(OUT, 'models')                        # the test's [c] writes here: models/ (the user's own
os.makedirs(GEO, exist_ok=True)                          # [c]) is never touched
for name in os.listdir(GEO):
    os.remove(os.path.join(GEO, name))
for name in ('board_geometry.json', 'board_geometry_%d.json' % int(cfg['coach']['Columns'])):
    if os.path.exists(os.path.join(HERE, 'models', name)):
        with open(os.path.join(HERE, 'models', name), encoding='utf-8') as f:
            g = json.load(f)
        g.pop('colors', None)                            # as before any [c] of this version
        with open(os.path.join(GEO, name), 'w', encoding='utf-8') as f:
            json.dump(g, f)
cfg['detect']['Readergeometry'] = os.path.join(GEO, 'board_geometry.json')


def models_now():
    d = os.path.join(HERE, 'models')
    return sorted((f, os.path.getmtime(os.path.join(d, f))) for f in os.listdir(d))


MODELS_BEFORE = models_now()
cfg['coach']['Randomproblems'] = False                   # the Seed's set, whatever config.json says (part 5 tests random)
cfg['coach']['Wrongcoach'] = True                        # part 3 is about 間違いを指摘する; part 3b turns it off
cfg['coach']['Completemode'] = 'column'                  # the parts below feed 2 readings a step; 列のみ (columnonly) has its own part (8)
det = Detector(cfg)
co = Coach(cfg, det)
F = Fingers(cfg)

# ---- 1. pipeline -----------------------------------------------------------------------------------
samples = sorted(glob.glob(os.path.join(HERE, 'tools', 'samples', '*.png')))
check(len(samples) > 0, 'sample boards found')
photos = [(os.path.splitext(os.path.basename(p))[0].split('_')[-1], cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR))
          for p in samples]
n = det.digits


def look(board, times=3):
    det.reset()
    for _ in range(times):
        det.last_read = 0.0
        det.process(frame_with_board(board), [])
    return det.pose.get('reading') or {}


# 列CNN (2026-12-10): the column CNN (models/column_cnn.onnx) reads each photo, a whole column at a time
from soroban import slot_reader  # noqa: E402
check(slot_reader.is_column(slot_reader.load(*det.model_paths())[0]),
      '列CNN: config Cnnmodel is the column CNN (%s)' % os.path.basename(det.model_paths()[0]))
for want, board in photos:
    rd = look(board)
    frame = frame_with_board(board)
    check(det.pose.get('nwanted') == 4, '%s: 4 markers found (%s)' % (want, det.pose.get('nwanted')))
    check(rd.get('reader') == 'cnn' and rd.get('value') == want,
          '%s: the column CNN reads %s (conf %s, %s)' % (want, rd.get('value'), rd.get('conf_raw'), rd.get('columns_from')))
    check(rd.get('p_rod') is not None and np.asarray(rd['p_rod']).shape == (n, 7),
          '%s: p_rod (n, 7) made from the digits, for the drawing and [c]' % want)
save('pipeline_detect.png', det.draw_overlay(frame))
# 列CNN: [c] fits the layout with the slot CNN (Calibmodel) - the column CNN does not see the deck rows
cal = det.calib_model_path()
net_c, fixed_c = slot_reader.load(cal, det.geometry_path())
check(os.path.basename(cal) == 'slot_cnn.onnx' and not slot_reader.is_column(net_c), '列CNN: [c] uses %s' % os.path.basename(cal))
rb = det.read_board()
g_c, before_c, after_c = slot_reader.calibrate(net_c, rb['board'], {'xs': list(rb['xs']), 'pitch': rb['pitch'],
                                               'rows': list(rb['rows'])}, [int(c) for c in photos[-1][0]])
dx = max(abs(a - b) for a, b in zip(g_c['xs'], rb['xs']))
dy = max(abs(a - b) for a, b in zip(g_c['rows'], rb['rows']))
# the photo's edges are not quite the markers' quad of the real board, so the fit may move a few px: the score
# is the test, the bound only catches a fit that ran off (a quarter of a column)
check(after_c > -0.05 and dx < 30 and dy < 30, '列CNN: [c] with the slot CNN fits the %s photo (score %.4f, columns %.1f px, rows %.1f px)'
      % (photos[-1][0], after_c, dx, dy))
rd = look(photos[-1][1])
check(rd.get('value') == photos[-1][0] and slot_reader.is_column(slot_reader.load(*det.model_paths())[0]),
      '列CNN: after [c] the column CNN reads again (%s)' % rd.get('value'))

# completion: a hand (21 landmarks) inside the ROI, then gone for longer than Completems
hand_in = np.tile([[0.45, 0.45]], (21, 1)) + np.random.RandomState(0).uniform(-0.03, 0.03, (21, 2))
# (v8) no operation-completion state machine any more: only "is a hand on the board" and the reading
det.reset()
check('Completems' not in det.d and not hasattr(det, 'on_complete') and 'state' not in det.state,
      'v8: no Completems / on_complete / IDLE-OPERATING-CANDIDATE state')
det.process(frame, [])
det.process(frame, [hand_in])
check(det.pose.get('inside', 0) > 0 and det.pose.get('hands_on'), 'hand on the board -> hands_on (%s points)'
      % det.pose.get('inside'))
det.process(frame, [])
check(det.pose.get('inside') == 0 and not det.pose.get('hands_on'), 'hand gone -> hands away')
det.last_read = 0.0
det.process(frame, [])
rd = det.pose.get('reading') or {}
check(rd.get('value') == want, 'hands away -> the board is read as usual (%s)' % rd.get('value'))

# 2 markers hidden (2026-12-10, config detect.Twomarkers): the board is placed from the two still seen
from soroban import abacus_lib as L2                                    # noqa: E402
fh, fw = frame.shape[:2]
det.reset()
det.process(frame, [])
q0 = np.array(det.pose['quad']) * np.array([fw, fh])
mk = L2.detect_markers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), det.d['Markerdict'])


def hide(img, which):
    img = img.copy()
    for k in which:
        c = mk[det.ids()[k]]
        x0, y0 = np.maximum(c.min(axis=0).astype(int) - 8, 0)
        x1, y1 = c.max(axis=0).astype(int) + 8
        img[y0:y1, x0:x1] = (120, 120, 120)
    return img


shift = np.array([24.0, -14.0])
moved = cv2.warpAffine(hide(frame, [1, 2]), np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (fw, fh),
                       borderValue=(90, 90, 90))
det.pose['seen_at'] -= 5.0                                     # the last full look is long past Hold_s
det.process(moved, [])
q1 = np.array(det.pose['quad']) * np.array([fw, fh])
err = float(np.abs(q1 - (q0 + shift)).max())
check(det.pose.get('nwanted') == 2 and det.pose.get('quad_from') == 'two markers' and det.pose.get('valid')
      and err < 3.0, '2 markers hidden (both right ones) and the board moved: placed from the 2 seen, %.1f px off' % err)
save('two_markers_detect.png', det.draw_overlay(moved))
det.d['Twomarkers'] = False
det.pose['seen_at'] -= 5.0
det.process(moved, [])
check(not det.pose.get('valid'), 'Twomarkers false: 2 markers are not enough (as before)')
det.d['Twomarkers'] = True
det.reset()
det.process(frame, [])
det.pose['seen_at'] -= 5.0
det.process(hide(frame, [0, 1, 2]), [])
check(not det.pose.get('valid'), '3 markers hidden: the board is lost after Hold_s (one is not enough)')
det.reset()
det.process(frame, [])

# ---- 2. coaching -----------------------------------------------------------------------------------
coach_mod.DONE_S, coach_mod.STAMP_S = 0.05, 30.0         # steps faster than on screen; the stamp stays until checked
n = det.digits


def reading(value, conf=0.95, hand=False):
    time.sleep(0.03)                                      # a new time stamp (Windows' clock moves in ~16 ms steps)
    det.pose.update(reading={'value': str(value).zfill(n), 'conf': [conf] * n, 'conf_raw': [conf] * n,
                             'time': time.time(), 'xs': None, 'pitch': None, 'rows': None},
                    inside=21 if hand else 0, nwanted=4, hands=[hand_in] if hand else [])


def feed(value, conf=0.95, times=2):
    """A reading as the detector makes it, then one tick of the coach (twice: the guard settles first, and
    間違い needs the same board twice)."""
    for _ in range(times):
        reading(value, conf)
        co.tick()
        time.sleep(coach_plan.GUARD_SETTLE + 0.02)


co.c['Operation'] = 'add'                                 # this part is about 足し算, whatever config.json says
co.c['Operanddigits'] = 1         # 2026-12-10: 1 digit, whatever config.json says (with 6 the step "十万の位に 6 を足す"
#                                   shows the thumb icon, whose orange ring the 'no orange' check below would count)
co.c['Problems'] = max(2, int(co.c.get('Problems', 3)))   # a next problem (config.json may have Problems 1)
co.start()
p = co._problem()
steps = co.S['steps']
check(co.running() and len(steps) >= 3, 'coaching started: %s (%d steps)' % (coach_mod.ptext(p), len(steps)))
board = cv2.imdecode(np.fromfile(samples[0], np.uint8), cv2.IMREAD_COLOR)
frame = frame_with_board(board)
det.process(frame, [])
feed(1517427)                                              # an abacus left with some number: ご破算 first
check(not co.S['wrong'] and co.view.get('how') == '', 'the board left from before is no 間違い (ご破算)')
save('coach_1_clear.png', render(frame, co, F))
feed(0)
co.tick()
time.sleep(0.1)
co.tick()
check(co.S['si'] == 1, 'ご破算 done -> step 2 (%s)' % co.step()['title'])
feed(p['a'])
time.sleep(0.1)
co.tick()
check(co.S['si'] == 2, 'a placed -> step 3 (%s)' % co.step()['title'])
save('coach_2_add.png', render(frame, co, F))
img = render(frame, co, F)
check(co.view.get('tate') is None and str(p['b']) in co.view.get('head', ''),
      '縦式 only in 入門: 足し算 keeps the formula on the top line ("%s")' % co.view.get('head'))
check(orange(img, SCHEMA) < 50 and orange(img, CAMERA) < 50, 'no orange while nothing is wrong (%d / %d px)' % (
    orange(img, SCHEMA), orange(img, CAMERA)))
for k in range(co.S['si'], len(steps)):
    if k == len(steps) - 1:
        save('coach_4_last_step.png', render(frame, co, F))
    feed(steps[k]['target'])
    if k < len(steps) - 1:
        time.sleep(0.1)
        co.tick()
check(bool(co.S.get('stamp_at')), 'last step -> 正解 stamp')
time.sleep(0.4)
save('coach_5_stamp.png', render(frame, co, F))
coach_mod.STAMP_S = 0.0
co.tick()
check(co.S['q'] == 1, 'next problem: %s' % coach_mod.ptext(co._problem()))
log = os.path.join(co.S['dir'], 'log.csv')
rows = open(log, encoding='utf-8-sig').read().splitlines()
check(any(',correct,' in r for r in rows) and not any(',wrong,' in r for r in rows),
      'log.csv has the correct row and no wrong row')
check(os.path.exists(os.path.join(co.S['dir'], 'events.csv')), 'events.csv written')
co.reset()
save('coach_0_idle.png', render(frame, co, F))
img = render(frame, co, F)
pic = cv2.imdecode(np.fromfile(os.path.join(HERE, 'assets', 'hold_soroban.png'), np.uint8), cv2.IMREAD_COLOR)
k = min(640 / pic.shape[1], 470 / pic.shape[0])
small = cv2.resize(pic, (int(pic.shape[1] * k), int(pic.shape[0] * k)), interpolation=cv2.INTER_AREA)
y0, x0 = 72 + (470 - small.shape[0]) // 2, 20 + (640 - small.shape[1]) // 2
diff = np.abs(img[y0:y0 + small.shape[0], x0:x0 + small.shape[1]].astype(int) - small.astype(int)).mean()
check(not co.S['running'] and diff < 3, 'the start screen: the picture of how to hold the abacus (diff %.1f)' % diff)

# ---- 3. 間違いの指導 (v5, 2026-12-01: 「区切り以外は間違い」) ------------------------------------------------------
coach_mod.STAMP_S = 30.0


def at_step(problems_, k):
    """Start a session with these problems, the learner at step k of the first one (the boards before it done)."""
    co.start()
    co.S['problems'] = problems_
    co.S['steps'] = coach_plan.plan(problems_[0], n)
    for target in [s['target'] for s in co.S['steps'][:k]]:
        feed(target)
        time.sleep(0.1)
        co.tick()
    return co.S['steps']


def log_rows():
    import csv
    with open(os.path.join(co.S['dir'], 'log.csv'), encoding='utf-8-sig', newline='') as f:
        return list(csv.reader(f))[1:]


def arrows():
    return [(k_, [m[:4] for m in ms]) for k_, ms in co.guide()['groups']]


ONES = n - 1
steps = at_step([{'a': 3, 'b': 2, 'op': 'add', 'ans': 5}, {'a': 4, 'b': 3, 'op': 'add', 'ans': 7}], 2)
check(co.S['si'] == 2 and co.S['cur'] == 3 and co.step()['title'] == '一の位に 2 を足す',
      '3 + 2: at "%s", board %s' % (co.step()['title'], co.S['cur']))
feed(8)                                                    # ① 五珠を入れた, hands away: a 区切り
v = co.view
check(not co.S['wrong'] and v.get('how') == '' and v.get('sub') == '途中：次は ② 一の位の一珠を3つ払う'
      and arrows() == [(2, [(ONES, 'earth', 'out', 3)])],
      'board 8 (五珠を入れた): 途中, no 間違い - "%s"' % v.get('sub'))
img = render(frame, co, F)
save('coach_3_pause.png', img)
check(orange(img, SCHEMA) < 50, '  no orange')
feed(7, times=1)                                           # one 一珠 of three 払った, then the hands away
check(not co.S['wrong'] and co.view.get('how') == '' and co.view.get('sub') == '',
      'board 7 read once: no 間違い yet (it is said after two readings), the 途中 note gone')
feed(7, times=1)
v = co.view
check(co.S['wrong'] and v.get('how') == '間違い：一の位の一珠をあと2つ払います' and v.get('how_rgb') == coach_mod.WRONG_RGB
      and v.get('sub') == coach_mod.WRONG_HOW['short'] and coach_mod.WRONG_LEGEND in v.get('moves', '')
      and arrows() == [(2, [(ONES, 'earth', 'out', 2)])] and co.guide()['told'],
      'board 7 read twice: 間違い (stopped part way) - "%s" / "%s"' % (v.get('how'), v.get('sub')))
img = render(frame, co, F)
save('coach_3_short.png', img)
check(orange(img, SCHEMA) > 1500 and orange(img, CAMERA) > 100,
      '  orange frame on the drawn abacus and on the camera (%d / %d px)' % (orange(img, SCHEMA), orange(img, CAMERA)))
feed(9)                                                    # 一珠 in instead of out
v = co.view
check(co.S['wrong'] and v.get('how') == '間違い：一の位の一珠は払います' and v.get('sub') == coach_mod.WRONG_HOW['range']
      and arrows() == [(1, [(ONES, 'earth', 'out', 1)])],
      'board 9: 間違い (the other way) - "%s", the arrows put it back to 8 %s' % (v.get('how'), arrows()))
save('coach_3_wrong_back.png', render(frame, co, F))
feed(8)
check(not co.S['wrong'] and co.view.get('how') == '' and co.view.get('sub', '').startswith('途中：'),
      'put back to 8 (a 区切り): the orange is gone, 途中 again')
check(orange(render(frame, co, F), SCHEMA) < 50, '  and no orange on the screen')
feed(17, times=1)                                          # a bead in the 十の位: read once, the arrows already put it back
gd = co.guide()
check(not co.S['wrong'] and gd['fix'] and not gd['told'] and co.view.get('how') == '',
      'board 17 read once: the arrows put it back, no 間違い yet')
feed(17, times=1)
v = co.view
check(co.S['wrong'] and v.get('how') == '間違い：十の位は動かしません', 'board 17: "%s"' % v.get('how'))
save('coach_3_wrong_col.png', render(frame, co, F))
# put right while the hand is still over the board (the guard follows the coached columns)
reading(17, hand=True)
co.tick()
for _ in range(3):
    reading(8, hand=True)
    co.tick()
check(co.S['cur'] == 8 and not co.S['wrong'], 'put back to 8 with the hand still on the board: the orange goes at once')
time.sleep(coach_plan.GUARD_SETTLE + 0.05)
feed(5)
check(co.S['done_at'] and bool(co.S.get('stamp_at')), '3 + 2 = 5: 正解 after the 間違い were put right')
rows = log_rows()
ev = [r[1] for r in rows]
notes = [r[10] for r in rows if r[1] in ('wrong', 'fixed')]
check(ev.count('wrong') == 3 and ev.count('fixed') == 2 and co.S['wrong_n'] == 3
      and [r[10].split(':')[0] for r in rows if r[1] == 'wrong'] == ['short', 'range', 'range'],
      'log: wrong rows short, range, range; 2 fixed rows; 3 間違い in this problem (%s)' % notes)
check(any(r[1] == 'correct' and 'wrong moves 3' in r[10] for r in rows), '  the correct row says "wrong moves 3"')
coach_mod.STAMP_S = 0.0
co.tick()
coach_mod.STAMP_S = 30.0
check(co.S['q'] == 1 and co.S['wrong_n'] == 0 and co.S['results'][0]['wrong'] == 3, 'next problem: the count starts again')
# 4 + 3 in another order: 一珠を2つ払ってから五珠 -> 間違い (順番), the arrows go on from there
for target in [s['target'] for s in co.S['steps'][:2]]:
    feed(target)
    time.sleep(0.1)
    co.tick()
check(co.step()['title'] == '一の位に 3 を足す' and co.S['cur'] == 4, '4 + 3: at "%s"' % co.step()['title'])
feed(2)
v = co.view
check(co.S['wrong'] and v.get('how') == '間違い：順番がちがいます（先に一の位の五珠を入れる）'
      and v.get('sub') == coach_mod.WRONG_HOW['order'] and arrows() == [(1, [(ONES, 'heaven', 'in', 1)])],
      'board 2 (払ってから): 間違い (順番) - "%s" / "%s"' % (v.get('how'), v.get('sub')))
save('coach_3_order.png', render(frame, co, F))
feed(7)
check(bool(co.S.get('stamp_at')), '4 + 3 = 7: 正解')
coach_mod.STAMP_S = 0.0
co.tick()
coach_mod.STAMP_S = 30.0
check(co.S['phase'] == 'done' and co.view.get('how', '').startswith('2 問できました（間違いを直した回数 4）'),
      'end screen: "%s"' % co.view.get('how'))
save('coach_3_done.png', render(frame, co, F))
co.reset()

# the user's live run of 2026-12-01 15:55 (coach/20261201_155503, the first v5) replayed with its boards: there
# 5 + 8 with the 五珠 払った first (board 0) was only a gray note; now it is 間違い (順番), and 1 + 4 with 一珠 入れた
# (board 4) 間違い as before
co.start()
co.S['problems'] = [{'a': 5, 'b': 8, 'op': 'add', 'ans': 13}, {'a': 1, 'b': 4, 'op': 'add', 'ans': 5},
                    {'a': 8, 'b': 1, 'op': 'add', 'ans': 9}]
co.S['steps'] = coach_plan.plan(co.S['problems'][0], n)
coach_mod.STAMP_S = 0.05
seen = []
for board in (0, 5, 0, 5, 13, 0, 1, 4, 1, 5, 0, 9):
    feed(board)
    seen.append((board, co.view.get('how', '')))
    time.sleep(0.12)
    co.tick()
coach_mod.STAMP_S = 30.0
says_ = dict((b, h) for b, h in seen if h.startswith('間違い'))
check(seen[2][1] == '間違い：順番がちがいます（先に一の位の一珠を3つ入れる）' and seen[7][1] == '間違い：一の位の一珠は払います',
      "the user's run of 15:55 replayed: 5 + 8 board 0 -> \"%s\"; 1 + 4 board 4 -> \"%s\"" % (seen[2][1], seen[7][1]))
check(co.S['phase'] == 'done' and [r['wrong'] for r in co.S['results']] == [1, 1, 0],
      '  all three problems done (8 + 1 put as 9 at once: skip ahead), 間違い per problem %s' % [r['wrong'] for r in co.S['results']])
co.reset()

# the words fit the line under the title (1240 px at size 25), however long
far = lambda c: '右から %d けた目' % (c + 3)              # the longest column names (right of a わり算's answer)
lines_ = ['間違い：' + coach_plan.wrong_text([dict(w, col=c) for c in range(9)], far, most=1) for w in (
    {'part': 'earth', 'kind': 'over', 'way': 'out', 'extra': 4, 'near': None},
    {'part': 'heaven', 'kind': 'part', 'way': None, 'extra': 1, 'near': None},
    {'part': 'earth', 'kind': 'col', 'way': None, 'extra': 4, 'near': 1})]
lines_ += ['間違い：' + coach_plan.left_text([(0, 'heaven', 'in', 1), (0, 'earth', 'in', 4)], far),
           '間違い：順番がちがいます（先に%s）' % coach_plan.group_words([(0, 'heaven', 'in', 1), (0, 'earth', 'in', 4)], far, 9)]
worst = max(lines_, key=lambda s: text_mod.width(s, 25))
check(text_mod.width(worst, 25) <= 1240, 'the longest 間違い line fits: %d px of 1240 ("%s")' % (text_mod.width(worst, 25), worst))
note = '途中：次は %s %s' % (coach_plan.circled(20), coach_plan.group_words([(0, 'heaven', 'in', 1), (0, 'earth', 'in', 4)], far, 9))
longest_sub = max([note] + list(coach_mod.WRONG_HOW.values()), key=lambda s: text_mod.width(s, 21))
check(text_mod.width(longest_sub, 21) <= 1240, 'the longest note fits: %d px of 1240 ("%s")' % (
    text_mod.width(longest_sub, 21), longest_sub))
legend = max((coach_mod.SHORT_LEGEND, coach_mod.WRONG_LEGEND), key=lambda s: text_mod.width(s, 19))
check(text_mod.width(legend, 19) <= 576, 'the legend under the camera fits: %d px of 576 ("%s")' % (
    text_mod.width(legend, 19), legend))

# ---- 3b. 間違いを指摘しない (config Wrongcoach false, 2026-12-02) -----------------------------------------------
co.c['Wrongcoach'] = False
steps = at_step([{'a': 3, 'b': 2, 'op': 'add', 'ans': 5}, {'a': 4, 'b': 3, 'op': 'add', 'ans': 7}], 2)
feed(8)
check(co.view.get('how') == '' and co.view.get('sub') == '' and arrows() == [(2, [(ONES, 'earth', 'out', 3)])],
      'not told: board 8 (a 区切り) - no 途中 note, the arrows go on (%s)' % arrows())
feed(7)
gd = co.guide()
v = co.view
check(v.get('how') == '' and v.get('sub') == '' and coach_mod.WRONG_LEGEND not in v.get('moves', '')
      and not gd['told'] and gd['wrong_cols'] == [] and arrows() == [(2, [(ONES, 'earth', 'out', 2)])],
      'not told: board 7 read twice - nothing about a 間違い, the arrows show the rest %s' % arrows())
feed(9)
gd = co.guide()
check(co.view.get('how') == '' and not gd['fix'] and gd['wrong_cols'] == [] and arrows() and
      all(m[2] == 'out' for _, ms in arrows() for m in ms),
      'not told: board 9 (一珠を逆に入れた) - no orange, the arrows lead from 9 to the goal 5 %s' % arrows())
img = render(frame, co, F)
save('coach_3b_silent.png', img)
check(orange(img, SCHEMA) < 50 and orange(img, CAMERA) < 50, '  no orange on the screen')
rows = log_rows()
kinds = [r[1] for r in rows]
check('wrong' in kinds, '  the 間違い is still written in log.csv (rows %s)' % kinds)
for board in (5,):
    feed(board)
    time.sleep(0.1)
    co.tick()
check(co.S['q'] == 0 and co.S['done_at'] and co.S.get('stamp_at'), 'not told: board 5 -> 正解 as before')
co.reset()
co.S['phase'] = 'idle'
co._show()
check(co.view.get('head') == coach_mod.VERSION_TEXT_SILENT and '手順なし' in co.view.get('head'),
      'not told: the start screen says "%s"' % co.view.get('head'))
co.c['Wrongcoach'] = True
co._show()

# ---- 4. 四則演算: the keys, a かけ算 and a わり算 played through ------------------------------------------
cfg_file = os.path.join(OUT, 'config_4ops.json')       # the keys write into this copy, not into config.json
shutil.copy(os.path.join(HERE, 'config.json'), cfg_file)
cfg4 = config.load(cfg_file)
cfg4['coach']['Outdir'] = os.path.join(OUT, 'coach')
cfg4['detect']['Readergeometry'] = cfg['detect']['Readergeometry']
cfg4['coach']['Randomproblems'] = False
cfg4['coach']['Wrongcoach'] = True
cfg4['coach']['Completemode'] = 'column'                 # as cfg: these parts feed 2 readings a step
det4 = Detector(cfg4)
co4 = Coach(cfg4, det4)
n4 = det4.digits


def saved():
    with open(cfg_file, encoding='utf-8-sig') as f:
        return json.load(f)['coach']


while co4._op() != 'mul':
    co4.cycle_operation()
check(saved()['Operation'] == 'mul', 'key o: かけ算, saved as "mul"')
co4.change_second_digits(-3)
co4.set_operand_digits(9)
check(co4._mul_digits(n4) == (n4 - 1, 1) and saved()['Muldigits_a'] == n4 - 1,
      'keys [ and 9 in かけ算 (両落とし): %d 桁 × 1 桁 at most (%s)' % (n4 - 1, co4._mul_digits(n4)))
co4.set_operand_digits(2)
co4.change_second_digits(+1)
check(co4._mul_digits(n4) == (2, 2) and saved()['Muldigits_b'] == 2, 'keys 2 and ]: かけ算 2 桁 × 2 桁')
save('coach4_0_idle_mul.png', render(frame, co4, F))
co4.change_second_digits(-1)
co4.cycle_operation()
check(co4._op() == 'div' and saved()['Operation'] == 'div', 'key o again: わり算')
co4.set_operand_digits(3)
check(co4._div_digits(n4) == (3, 1), 'key 3 in わり算: 3 桁 ÷ 1 桁')
save('coach4_0_idle_div.png', render(frame, co4, F))
co4.cycle_operation()
save('coach4_0_idle_all.png', render(frame, co4, F))
co4.cycle_operation()
check(co4._op() == 'intro', 'key o goes round: 四則まぜる -> 入門 (v7)')
co4.cycle_operation()
co4.cycle_operation()
check(co4._op() == 'sub', 'key o goes round: 入門 -> 足し算 -> 引き算')
check(saved()['Operanddigits'] == cfg4['coach']['Operanddigits'], 'the 足し算 digits are kept')


def feed4(value, conf=0.95):
    for _ in range(2):
        det4.pose.update(reading={'value': str(value).zfill(n4), 'conf': [conf] * n4, 'conf_raw': [conf] * n4,
                                  'time': time.time(), 'xs': None, 'pitch': None, 'rows': None},
                         inside=0, nwanted=4)
        co4.tick()
        time.sleep(coach_plan.GUARD_SETTLE + 0.02)


def play_through(op, name, shot_role, fixed=None, slip_in=False):
    """Start a session of op and play its first problem (or the problem `fixed`) through, as a learner who
    does each step; before each step the board as the step begins is shown again (it must not count as
    done).  slip_in: at the shot step, a bead moved one column too far left first (間違い), then put back."""
    co4.c['Operation'] = op
    co4.start()
    if fixed:
        co4.S['problems'][0] = fixed
        co4.S['steps'] = coach_plan.plan(fixed, n4)
    p = co4._problem()
    steps = co4.S['steps']
    check(p['op'] == op and co4.running(), '%s: %s = %s (%d steps)' % (name, coach_mod.ptext(p),
                                                                     coach_plan.answer_text(p), len(steps)))
    det4.process(frame, [])
    shot = False
    for k in range(len(steps)):
        if k > 0:
            time.sleep(0.1)
            co4.tick()
        if co4.S['si'] != k:
            check(False, '%s: at step %d (%s), not %d' % (name, co4.S['si'] + 1, co4.step()['title'], k + 1))
            return
        if k > 0:
            feed4(steps[k - 1]['target'])              # the board as the step begins: not done yet
            if co4.S['done_at'] or co4.S['si'] != k:
                check(False, '%s: step %d taken as done before anything moved' % (name, k + 1))
                return
        if not shot and steps[k].get('role') == shot_role:
            save('coach4_%s_%s_step.png' % (op, len(str(p['b']))), render(frame, co4, F))
            parts = co4.view.get('head_parts') or []
            check(any(r for _, r in parts), '%s: step "%s", red in the problem line: %s' % (
                name, steps[k]['title'], [s for s, r in parts if r]))
            if slip_in:
                st = steps[k]
                start = steps[k - 1]['target']
                c = st['col'] - 1                      # the column left of the step's column
                wrong = start + (1 if coach_plan.digits_of(start, n4)[c] % 5 < 4 else -1) * 10 ** (n4 - 1 - c)
                feed4(wrong)
                v = co4.view
                check(co4.S['wrong'] and v.get('how', '').startswith('間違い：') and v.get('start_col') is None,
                      '%s: one bead in the column left of "%s": "%s" (the blue box waits)' % (name, st['title'], v.get('how')))
                save('coach4_%s_%s_wrong.png' % (op, len(str(p['b']))), render(frame, co4, F))
                feed4(start)
                check(not co4.S['wrong'] and co4.view.get('start_col') is not None, '%s: put back, the blue box is back' % name)
            shot = True
        feed4(steps[k]['target'])
    check(bool(co4.S.get('stamp_at')), '%s: every step done in order -> 正解 stamp' % name)
    time.sleep(0.4)
    save('coach4_%s_%s_stamp.png' % (op, len(str(p['b']))), render(frame, co4, F))
    co4.reset()


coach_mod.STAMP_S = 30.0
co4.c.update(Muldigits_a=2, Muldigits_b=1, Divdigits_a=3, Divdigits_b=1, Seed=3)
play_through('mul', 'かけ算 2×1', 'product')
co4.c.update(Muldigits_a=2, Muldigits_b=2)
play_through('mul', 'かけ算 2×2', 'product')
play_through('div', 'わり算 3÷1', 'subtract')
co4.c.update(Divdigits_a=3, Divdigits_b=2)
play_through('div', 'わり算 3÷2', 'quotient')
co4.c.update(Muldigits_a=1, Muldigits_b=1)
play_through('mul', 'かけ算 1×1', 'product')
co4.c.update(Muldigits_a=4, Muldigits_b=3)
play_through('mul', 'かけ算 4×3 (両落とし, 7 columns)', 'product')
play_through('mul', 'かけ算 27×82 (the user\'s problem; B: 2×8, 7×8, 2×2, 7×2)', 'product',
             {'a': 27, 'b': 82, 'op': 'mul', 'ans': 2214, 'order': 'kakeru'}, slip_in=True)
play_through('div', 'わり算 102÷2 (a board comes again)', 'quotient', {'a': 102, 'b': 2, 'op': 'div', 'ans': 51, 'rem': 0},
             slip_in=True)

# ---- 5. 毎回ちがう問題 (key s, config Randomproblems; 2026-11-25) ------------------------------------------
OPS_ALL = coach_plan.OPERATIONS
co4.c.update(Operation='all', Operanddigits=3, Muldigits_a=2, Muldigits_b=1, Divdigits_a=3, Divdigits_b=1, Problems=5)
co4.start()
fixed1 = list(co4.S['problems'])
co4.reset()
co4.start()
fixed2, flag = list(co4.S['problems']), co4.S.get('random')
co4.reset()
check(fixed1 == fixed2 and flag is False, '毎回同じ: two starts give the same set (Seed %d)' % co4.c['Seed'])
co4.toggle_random()
check(co4._random() and saved()['Randomproblems'] is True, 'key s: 毎回ちがう問題, saved as true')
check('毎回ちがう問題' in co4.view.get('title', '') or '毎回ちがう問題' in co4.view.get('how', ''),
      'key s: the screen says so (%s)' % co4.view.get('title'))
co4._show()
idle = co4.view
check(idle.get('how', '').startswith('毎回ちがう：') and '[s]' in idle.get('sub', ''),
      'idle screen: "%s" / "%s"' % (idle.get('how'), idle.get('sub')))
for op in OPS_ALL:
    for rnd, rem, probs in ((True, True, 99), (False, True, 99), (True, False, 5)):
        co4.c.update(Operation=op, Randomproblems=rnd, Remainder=rem, Problems=probs)
        co4._show()
        wh, ws = text_mod.width(co4.view.get('how', ''), 25), text_mod.width(co4.view.get('sub', ''), 21)
        if wh > 1240 or ws > 1240 or (rnd, rem, probs) == (True, True, 99):
            check(wh <= 1240 and ws <= 1240, 'idle lines fit (%s, %s, %d 問%s): %d / %d px of 1240  "%s"' % (
                op, co4.problem_kind_text(), probs, '、あまりあり' if rem else '', wh, ws, co4.view.get('how')))
co4.c.update(Operation='all', Randomproblems=True, Remainder=False, Problems=5)
save('coach5_idle_random.png', render(frame, co4, F))
sets = []
for _ in range(3):
    co4.start()
    S4 = co4.S
    with open(os.path.join(S4['dir'], 'session.json'), encoding='utf-8') as f:
        js = json.load(f)
    sets.append((S4['seed'], [(q['op'], q['a'], q['b']) for q in S4['problems']]))
    check(js['random_problems'] is True and js['seed'] == S4['seed'] and js['problems'] == S4['problems']
          and js['version'] == 'v11-python-own-colcnn-hands-halfright',
          '毎回ちがう問題: seed %d in session.json, %s' % (S4['seed'], ', '.join(coach_mod.ptext(q) for q in S4['problems'])))
    check(all(coach_plan.sound_problem(q, n4) for q in S4['problems']) and
          sorted({q['op'] for q in S4['problems']}) == ['add', 'div', 'mul', 'sub'],
          '  every problem can be coached on %d columns; all four operations are in the set' % n4)
    again = coach_plan.random_problems(5, S4['seed'], 'all', n4, 3, (2, 1), (3, 1))
    check(again == S4['problems'], '  the seed makes the same set again')
    time.sleep(1.1)                                          # a new session folder (named by the second)
    co4.reset()
check(len({tuple(s) for _, s in sets}) == 3, 'three starts: three different sets')
play_through('add', '毎回ちがう問題: 足し算 3 桁 played through', 'add')
co4.toggle_random()
check(not co4._random() and saved()['Randomproblems'] is False, 'key s again: 毎回同じ, saved as false')

# ---- 6. the end screen: key r goes back to the start screen ---------------------------------------------


def finish_all():
    """Start a session and end it as if the last step of the last problem was just done."""
    co4.start()
    co4.S['q'], co4.S['si'] = len(co4.S['problems']) - 1, len(co4.S['steps']) - 1
    co4._next_step()


co4.c.update(Operation='add', Problems=2)
finish_all()
v = co4.view
check(co4.S['phase'] == 'done' and v.get('sub') == '[r] で最初の画面へ' and '（間違いなし）' in v.get('how', ''),
      'end screen: "%s" / "%s" / "%s"' % (v.get('title'), v.get('how'), v.get('sub')))
save('coach6_done.png', render(frame, co4, F))
time.sleep(0.2)
co4.tick()
check(co4.S['phase'] == 'done', 'the end screen stays until a key')
co4.reset()                                                # key r
check(co4.S['phase'] == 'idle' and co4.view.get('title') == '[g] で始めます',
      'key r on the end screen: back to the start screen ("%s" / "%s")' % (co4.view.get('title'), co4.view.get('how')))

# ---- 7. ご破算 first: the board left from the problem before finishes nothing (v4, 2026-11-25) -----------


def step_to(v):
    """The learner makes the board v; then the ✓ passes and the next step begins."""
    feed4(v)
    time.sleep(0.1)
    co4.tick()


co4.c.update(Operation='add', Problems=3, Randomproblems=False)
co4.start()
co4.S['problems'] = [{'a': 5, 'b': 1, 'op': 'add', 'ans': 6}, {'a': 6, 'b': 8, 'op': 'add', 'ans': 14},
                     {'a': 8, 'b': 6, 'op': 'add', 'ans': 14}]
co4.S['steps'] = coach_plan.plan(co4.S['problems'][0], n4)
det4.process(frame, [])
step_to(0)
step_to(5)
feed4(6)
check(bool(co4.S.get('stamp_at')), 'ご破算 first: 5 + 1 = 6 played through (正解)')
co4._next_step()                                           # the stamp is over: the next problem
check(co4.S['q'] == 1 and co4.step()['kind'] == 'clear', 'next problem 6 + 8 begins with ご破算')
feed4(6)                                                   # the answer 6 is still on the board (= a of 6 + 8)
check(co4.S['si'] == 0 and not co4.S['done_at'],
      'board 6 left from before (= 6 + 8 の a): ご破算 not taken as done, nothing skipped (step %d)' % (co4.S['si'] + 1))
check(co4.S['wrong_n'] == 0 and not co4.S['wrong'], 'the board left from before is not counted as a mistake')
step_to(0)
check(co4.S['si'] == 1 and co4.step()['kind'] == 'set', 'board 0: ご破算 done -> "a を置く"')
step_to(6)
feed4(14)
check(bool(co4.S.get('stamp_at')), '6 + 8 = 14 played through (正解)')
co4._next_step()
feed4(14)                                                  # 14 is also the answer of 8 + 6
check(co4.S['q'] == 2 and co4.S['si'] == 0 and not co4.S['done_at'] and not co4.S.get('stamp_at'),
      'board 14 left from before (= the answer of 8 + 6): not taken as 正解')
step_to(0)
check(co4.S['si'] == 1, 'board 0: ご破算 done')
with open(os.path.join(co4.S['dir'], 'log.csv'), encoding='utf-8-sig') as f:
    rows = f.read()
check('skip_ahead' not in rows and ',wrong,' not in rows, 'no skip_ahead and no wrong row in the log')
co4.reset()

# ---- 8. 列ごとの離脱 (v6, 2026-12-02: config Completemode column) --------------------------------------------
from soroban import abacus_lib as L                                     # noqa: E402


def hand_at(col, shift=0.0, mirror=False):
    """A right hand seen from above: thumb and index tips on column col, the palm and the other fingers to the
    right (about 3 columns wide, as in the recordings of 2026-11-17), the wrist below the board.
    mirror: a left hand, the palm to the left of the tips (2026-12-12).
    -> 21 landmarks in normalised image coordinates."""
    pp = 1.0 / n
    cx = (col + 0.5 + shift) * pp
    if mirror:
        pts = np.array([[cx - dx * pp, v] for dx, v in ((1.6, 1.25), (0.9, 1.1), (0.5, 0.95), (0.2, 0.85),
                        (0.05, 0.75), (1.0, 0.9), (0.6, 0.7), (0.3, 0.55), (0.0, 0.45), (1.5, 0.88), (1.3, 0.65),
                        (1.1, 0.55), (1.0, 0.5), (2.0, 0.9), (1.9, 0.72), (1.8, 0.65), (1.7, 0.6), (2.4, 0.95),
                        (2.4, 0.82), (2.35, 0.75), (2.3, 0.7))])
        return L.transform(det.pose['H_b2i'], pts)
    b = [(1.6, 1.25), (0.9, 1.1), (0.5, 0.95), (0.2, 0.85), (0.05, 0.75), (1.0, 0.9), (0.6, 0.7), (0.3, 0.55),
         (0.0, 0.45), (1.5, 0.88), (1.3, 0.65), (1.1, 0.55), (1.0, 0.5), (2.0, 0.9), (1.9, 0.72), (1.8, 0.65),
         (1.7, 0.6), (2.4, 0.95), (2.4, 0.82), (2.35, 0.75), (2.3, 0.7)]
    pts = np.array([[cx + dx * pp, v] for dx, v in b])
    return L.transform(det.pose['H_b2i'], pts)


def look(value, col=None, conf=0.95, ticks=1, shift=0.0, mirror=False):
    """A reading under the guard with the hand at column col (None: hands away), then ticks of the coach."""
    for _ in range(ticks):
        time.sleep(0.03)
        hs = [hand_at(col, shift, mirror)] if col is not None else []
        inside = sum(L.points_in_roi(det.pose['H_i2b'], h, det.pose['rect'])[0] for h in hs)
        det.pose.update(reading={'value': str(value).zfill(n), 'conf': [conf] * n, 'conf_raw': [conf] * n,
                                 'time': time.time(), 'xs': None, 'pitch': None, 'rows': None},
                        inside=inside, nwanted=4, hands=hs)
        co.tick()


det.process(frame, [])
c100, c10, c1 = n - 3, n - 2, n - 1
co.c.update(Completemode='column', Columnreleasems=300, Columnpad=0.35)
look(0, c100)
check(co._covered(det.pose, {}, n) == {c100, c10, c1}, 'a hand at the 百の位 covers 百・十・一 (%s): the palm is wider than a column'
      % sorted(co._covered(det.pose, {}, n)))
steps = at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
check(co.step()['title'] == '百の位に 3 を足す' and co.S['cur'] == 120, 'column mode: 120 + 345 at "%s"' % co.step()['title'])
look(120, c100, ticks=2)
look(420, c100, ticks=3)                                       # 3 is put in; the hand is still on the 百の位
check(co.S['si'] == 2 and not co.S['done_at'], 'hand still on the 百の位 (board 420 under it): not done')
look(420, c10)                                                 # the hand goes on to the 十の位
check(not co.S['done_at'], 'hand moved to the 十の位: not done at once (the 百の位 must be left for 300 ms)')
time.sleep(0.32)
look(420, c10, ticks=2)
check(co.S['done_at'] and co.S['cur'] == 420, 'the 百の位 left for 300 ms and read 4 twice: done, with the hand still on the board')
time.sleep(0.06)
look(420, c10)
check(co.S['si'] == 3 and co.step()['title'] == '十の位に 4 を足す', 'next step "%s"' % co.step()['title'])
look(460, c10, ticks=3)
check(not co.S['done_at'], '十の位 made 6 under the hand: not done')
look(460, c1)
time.sleep(0.32)
look(460, c1, ticks=2)
check(co.S['done_at'] and co.S['cur'] == 460, 'hand moved on to the 一の位: the 十の位 step done (hand on the board)')
time.sleep(0.06)
look(460, c1)
look(465, c1, ticks=4)
check(not co.S['done_at'], 'last step: the hand stays on the 一の位: not done')
look(465, c100 - 1, ticks=2)
time.sleep(0.32)
look(465, c100 - 1, ticks=3)
check(not co.S['done_at'], 'hand moved left to the 千の位: its palm still covers the 一の位 - not done (the board way waits)')
look(465, None, ticks=3)
time.sleep(coach_plan.GUARD_SETTLE + 0.05)
look(465, None, ticks=2)
check(bool(co.S.get('stamp_at')), 'hands away: 正解 by the board way, as before')
look(465, c10)
save('column_release_detect.png', det.draw_overlay(frame))
rows = log_rows()
notes = [r[-1] for r in rows if r[1] == 'done_step']
check(sum(x.startswith('column:') for x in notes) == 2 and notes[-1] == 'board: hands away'
      and 'column: hand still on the board, left 百の位' in notes,
      'log.csv: done_step says which way (%s)' % notes)
co.reset()

# column mode: an unsure reading or a wrong digit does not finish the step
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
look(420, c100, ticks=2)
look(420, c10, conf=0.4)
time.sleep(0.32)
look(420, c10, conf=0.4, ticks=3)
check(not co.S['done_at'], 'column mode: the 百の位 left but read unsure (0.4): not done')
look(520, c10, ticks=4)
check(not co.S['done_at'], 'column mode: the 百の位 left but reads 5 (wrong): not done')
co.reset()

# board mode (the paper's way): the same moves finish nothing while the hand is on the board
co.c['Completemode'] = 'board'
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
look(420, c100, ticks=2)
look(420, c10)
time.sleep(0.32)
look(420, c10, ticks=4)
check(not co.S['done_at'], 'board mode: the hand left the 百の位 but is on the board: not done')
look(420, None, ticks=2)
time.sleep(coach_plan.GUARD_SETTLE + 0.05)
look(420, None, ticks=2)
check(co.S['done_at'] and co.S['si'] == 2, 'board mode: hands away -> done')
co.reset()
co.c['Completemode'] = 'column'

# 列のみ (2026-12-06, config Completemode columnonly): the whole board is not asked, only the step's columns
# (the boards before the step are set up the usual way, then 列のみ is switched on)
co.c.update(Columnreleasems=600)
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
co.c['Completemode'] = 'columnonly'
look(420, c100, ticks=2)
look(420, c10)
time.sleep(0.8)
look(420, c10, ticks=2)
check(co.S['done_at'] and co.S['cur'] == 420, '列のみ: the 百の位 left for Columnreleasems with the hand on the board: done')
co.reset()
co.c['Completemode'] = 'column'
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
co.c['Completemode'] = 'columnonly'
look(420, c100, ticks=2)
look(420, None, ticks=2)
time.sleep(coach_plan.GUARD_SETTLE + 0.05)
look(420, None, ticks=2)
check(not co.S['done_at'], '列のみ: hands away for 0.3 s only - the board way would be done, the 百の位 is not free 600 ms yet')
time.sleep(0.6)
look(420, None, ticks=2)
check((co.S['done_at'] and co.S['si'] == 2) or co.S['si'] == 3, '列のみ: hands away and the 百の位 free 600 ms: done by the columns')
notes = [r[-1] for r in log_rows() if r[1] == 'done_step']
check(notes and notes[-1].startswith('column only:'),
      '列のみ: log.csv done_step "column only" (%s)' % notes[-2:])
co.reset()
co.c['Completemode'] = 'column'
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 0)       # ご破算: all the columns
co.c['Completemode'] = 'columnonly'
look(0, c100, ticks=3)
time.sleep(0.8)
look(0, c100, ticks=3)
check(not co.S['done_at'], '列のみ ご破算: board 0 but a hand still over 百・十・一: not done')
look(0, None, ticks=1)
time.sleep(0.8)
look(0, None, ticks=3)
check((co.S['done_at'] and co.S['si'] == 0) or co.S['si'] == 1, '列のみ ご破算: every column free 600 ms and 0: done')
co.reset()
# 列のみ (2026-12-06, 使う人)：盤の読み取りは前のまま。読みの自信が 0.5 より低くても、盤がめざす数に
# 読めていて、そのステップの列から手が Columnreleasems 離れていれば できた
co.c['Completemode'] = 'column'
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
co.c['Completemode'] = 'columnonly'
look(420, c10, conf=0.3, ticks=2)
look(420, None, conf=0.3, ticks=1)
time.sleep(0.8)
look(420, None, conf=0.3, ticks=3)
check((co.S['done_at'] and co.S['si'] == 2) or co.S['si'] == 3,
      '列のみ: board 420 read with conf 0.3 only, the 百の位 free: done (the reading is not asked to be sure)')
co.reset()
# 列のみ (2026-12-07, 「…縦式　CNNあり」の流れから 2026-12-12 に)：2 つのステップを続けて入れた (かけ算の 42 を
# 4・2 と続けて)：先のステップまで できた
co.c['Completemode'] = 'column'
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
co.c['Completemode'] = 'columnonly'
look(460, c10, ticks=2)
look(460, None, ticks=1)
time.sleep(0.8)
look(460, None, ticks=3)
check((co.S['done_at'] and co.S['si'] == 3) or co.S['si'] == 4,
      '列のみ: 420 and 460 put in one go: done up to the 460 step (si %d)' % co.S['si'])
co.reset()
# 列のみ (2026-12-07)：ステップが始まったとき盤がもうめざす数 (✓ のあいだに次の桁を入れた)：止まらない
co.c['Completemode'] = 'column'
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
co.c['Completemode'] = 'columnonly'
co.S['cur'] = co.S['from'] = 420
look(420, None, ticks=1)
time.sleep(0.8)
look(420, None, ticks=3)
check((co.S['done_at'] and co.S['si'] == 2) or co.S['si'] == 3,
      '列のみ: the board at the goal already when the step began: done (si %d)' % co.S['si'])
co.reset()
# 列の右半分 (2026-12-10, config Completemode halfright): with the hand on the board, a column is done when
# the thumb and index tips stay right of its middle (the rod) for Halfholdms, though the palm still covers it
co.c.update(Completemode='column', Columnreleasems=100, Halfholdms=500, Halfline=0.5, Halfleft=True, Halftips=[4, 8])
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
co.c['Completemode'] = 'halfright'
look(420, c100, shift=-0.1, ticks=2)
time.sleep(0.6)
look(420, c100, shift=-0.1, ticks=2)
check(not co.S['done_at'], '列の右半分: fingers on the 百の位 rod (left of the middle) 0.6 s: not done')
look(420, c100, shift=0.25)
check(c100 in co._covered(det.pose, {}, n), '列の右半分: fingers in the right half - the palm still covers the 百の位')
time.sleep(0.3)
look(420, c100, shift=0.25, ticks=2)
check(not co.S['done_at'], '列の右半分: right of the middle 0.3 s: not yet')
time.sleep(0.3)
look(420, c100, shift=0.25, ticks=2)
check(co.S['done_at'] and co.S['cur'] == 420, '列の右半分: right of the middle 0.5 s: done, the hand still over the column')
save('halfright_detect.png', det.draw_overlay(frame))
notes = [r[-1] for r in log_rows() if r[1] == 'done_step']
check(notes and notes[-1] == 'half right: 百の位 right', '列の右半分: log.csv done_step (%s)' % notes[-1:])
co.reset()
co.c['Completemode'] = 'column'
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
co.c['Completemode'] = 'halfright'
look(520, c100, ticks=1)
look(520, c100, shift=0.3, ticks=1)
time.sleep(0.6)
look(520, c100, shift=0.3, ticks=2)
check(not co.S['done_at'], '列の右半分: right of the middle 0.6 s but the board reads 520 (not 420): not done')
look(420, c100, shift=0.1, ticks=1)
look(420, c100, shift=-0.2, ticks=1)
time.sleep(0.6)
look(420, c100, shift=-0.2, ticks=2)
check(not co.S['done_at'], '列の右半分: fingers went back left of the middle: the time starts again, not done')
co.reset()
for left_ok in (True, False):                    # 繰り上がり: the fingers go on to the column on the left
    # a right hand: its palm is over the 百の位 now - not read there (2026-12-12), so not done while it is
    co.c['Completemode'] = 'column'
    at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
    co.c.update(Completemode='halfright', Halfleft=left_ok)
    look(420, c100, shift=-0.1, ticks=1)
    look(420, c100 - 1, ticks=1)
    time.sleep(0.55)
    look(420, c100 - 1, ticks=2)
    check(not co.S['done_at'] and co.S['cur'] == 120,
          '列の右半分: right hand moved onto the 千の位 0.5 s, its palm over the 百の位, Halfleft %s: the 百 not read '
          '(cur %s), not done' % (left_ok, co.S['cur']))
    co.reset()
    # a left hand (the palm on the left): the 百の位 is free, read, and done when Halfleft
    co.c['Completemode'] = 'column'
    at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
    co.c.update(Completemode='halfright', Halfleft=left_ok)
    look(420, c100, shift=-0.1, ticks=1, mirror=True)
    look(420, c100 - 1, shift=-0.1, ticks=1, mirror=True)
    time.sleep(0.55)
    look(420, c100 - 1, shift=-0.1, ticks=2, mirror=True)
    check(bool(co.S['done_at']) == left_ok and co.S['cur'] == 420,
          '列の右半分: left hand moved onto the 千の位 0.5 s, the 百の位 free, Halfleft %s: %s (cur %s)'
          % (left_ok, 'done' if left_ok else 'not done', co.S['cur']))
    co.reset()
# 2026-12-12 (使う人「手がおおわれているときはその下の桁の処理はしないシステムがなくなっていない？普通に誤作動する」):
# putting 120, the tips right of the 百の位 rod; the 十の位 under the palm reads 6 - not taken (before: 160)
co.c['Completemode'] = 'column'
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 1)
co.c.update(Completemode='halfright', Halfleft=True)
st1 = co.step()
look(100, c100, shift=-0.1, ticks=2)
look(160, c100, shift=0.25, ticks=2)
time.sleep(0.55)
look(160, c100, shift=0.25, ticks=3)
check(st1['kind'] == 'set' and co.S['cur'] == 100 and not co.S['done_at'],
      '列の右半分: putting 120, the tips right of the 百 rod: the 百 read, the 十 under the palm (read 6) not (cur %s)'
      % co.S['cur'])
look(120, c10, shift=-0.1, ticks=2)
look(120, c10, shift=0.25, ticks=2)
time.sleep(0.55)
look(120, c10, shift=0.25, ticks=3)
check(co.S['done_at'] or co.S['si'] == 2, '列の右半分: then the tips right of the 十 rod 0.5 s: 120, done (cur %s)'
      % co.S['cur'])
co.reset()
co.c['Completemode'] = 'column'
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
co.c.update(Completemode='halfright', Halfleft=True)
look(420, c100, shift=-0.1, ticks=1)
look(420, None, ticks=1)
time.sleep(0.15)
look(420, None, ticks=2)
check(co.S['done_at'] or co.S['si'] == 3, '列の右半分: hands away for Columnreleasems (100 ms): done, as 列のみ')
co.reset()
# 列の右半分 + the 2026-12-07 fix of 列のみ (2026-12-12): the same 2 cases, the hand still on the board
co.c['Completemode'] = 'column'
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
co.c['Completemode'] = 'halfright'
look(460, c10, shift=-0.1, ticks=1)                # 4 then 2 in one go: the tips on the 十の位 rod,
look(460, c10, shift=0.25, ticks=2)                # then right of it
time.sleep(0.55)
look(460, c10, shift=0.25, ticks=3)
check((co.S['done_at'] and co.S['si'] == 3) or co.S['si'] == 4,
      '列の右半分: 420 and 460 put in one go, the fingertips right of the 十の位 rod: done up to the 460 step (si %d)'
      % co.S['si'])
co.reset()
co.c['Completemode'] = 'column'
at_step([{'a': 120, 'b': 345, 'op': 'add', 'ans': 465}], 2)
co.c['Completemode'] = 'halfright'
co.S['cur'] = co.S['from'] = 420
look(420, c100, shift=0.25, ticks=2)
time.sleep(0.55)
look(420, c100, shift=0.25, ticks=3)
check((co.S['done_at'] and co.S['si'] == 2) or co.S['si'] == 3,
      '列の右半分: the board at the goal already when the step began, the fingertips right of the 百の位 rod: done (si %d)'
      % co.S['si'])
co.reset()
co.c.update(Completemode='column', Columnreleasems=300)

# ---- 9. 入門モード (v7, 2026-12-03: Operation intro, Lesson 0-5; soroban/lessons.py) ---------------------
from soroban import lessons as lessons_mod  # noqa: E402

print('== 9. 入門モード')
co4.c.update(Operation='intro', Randomproblems=False, Problems=1, Seed=5)
co4.c['Tejunmode'] = 'off'      # 2026-12-12: config.json may have the 図解 on ([t] saves it); this folder's own is off
co4.set_operand_digits(2)                                   # key 2: lesson #2
check(co4._lesson() == 2 and saved().get('Lesson') == 2 and '#2' in co4.view.get('title', ''),
      'key 2 in 入門: lesson #2, saved (%s)' % co4.view.get('title'))
co4.set_operand_digits(7)
check(co4._lesson() == 2 and '[0]' in co4.view.get('title', ''), 'key 7: no lesson #7, the screen says [0]〜[5]')
co4._show()
v = co4.view
check('レッスン [0]〜[5]' in v.get('sub', '') and 'たし算：1は 5をたして 4をひく' in v.get('moves', '') and
      v.get('how', '').endswith('入門 #2 5玉を使ったたし算・ひき算 を 1 問'),
      'start screen: the lesson and its points ("%s")' % v.get('how'))
save('coach9_intro_idle.png', render(frame, co4, F))
# 縦式 for every 入門 足し算・引き算 (2026-12-05, 「入門の2の6-3や引き算も縦に」, 「入門の二桁も」): 13 − 6 too
for no, a_, b_, want in ((1, 7, 2, True), (2, 6, 3, True), (4, 8, 4, True), (3, 13, 6, True)):
    co4.c['Lesson'] = no
    co4.start()
    co4.S['problems'][0] = {'a': a_, 'b': b_, 'op': 'sub', 'ans': a_ - b_}
    co4.S['steps'] = co4._plan(co4.S['problems'][0])
    co4.S['si'] = 2
    co4._show()
    t = co4.view.get('tate')
    check((t is not None) == want and (not t or (t['sign'] == '−' and '−' not in co4.view['head'])),
          '入門 #%d %d − %d: 縦式 %s (%s, "%s")' % (no, a_, b_, 'yes' if want else 'no', t, co4.view.get('head')))
    if want:
        save('coach9_intro_%d_sub_tate.png' % no, render(frame, co4, F))
    co4.S['running'] = False
# 2026-12-12 (使う人「二けたのときはもう、足す二けた分は赤で…行ごとでいい」): a 2-digit 2nd number is red as a
# whole row in every step that adds / subtracts it; a 1-digit one as before
from soroban import render as render_mod  # noqa: E402
for no, a_, b_, op_, want in ((5, 41, 93, 'add', [0, 1]), (5, 70, 61, 'sub', [0, 1]), (1, 7, 2, 'sub', [0])):
    co4.c['Lesson'] = no
    co4.start()
    co4.S['problems'][0] = {'a': a_, 'b': b_, 'op': op_, 'ans': a_ + b_ if op_ == 'add' else a_ - b_}
    co4.S['steps'] = co4._plan(co4.S['problems'][0])
    reds = []
    for k, st_ in enumerate(co4.S['steps']):
        if st_['kind'] in ('add', 'sub'):
            co4.S['si'] = k
            co4._show()
            reds.append((co4.view.get('tate') or {}).get('red'))
            if (a_, b_) == (41, 93) and st_['place'] == 1:
                save('coach9_intro_5_row_red.png', render(frame, co4, F))
    check(reds and all(r == want for r in reds), '入門 #%d %d %s %d: red %s in every step (%s)'
          % (no, a_, coach_plan.OP_SIGN[op_], b_, want, reds))
    co4.S['running'] = False
t5 = {'a': '41', 'b': '93', 'sign': '+', 'red': [0, 1]}
c_row, c_one = np.zeros((720, 1280, 3), np.float32), np.zeros((720, 1280, 3), np.float32)
render_mod.draw_tate(c_row, t5)
render_mod.draw_tate(c_one, dict(t5, red=[1]))
px_ = int((c_row != c_one).any(axis=2).sum())
check(px_ > 100, '縦式 41 + 93: the 9 is drawn red too, not only the 3 (%d px differ)' % px_)
for no in range(lessons_mod.MAX_LESSON + 1):
    coach_mod.STAMP_S = 30.0                                # the 正解 stamp stays while it is checked
    co4.c['Lesson'] = no
    co4.start()
    p, steps = co4._problem(), co4.S['steps']
    name = '入門 #%d %s' % (no, coach_mod.ptext(p))
    det4.process(frame, [])
    shown = []
    tates = []
    for k in range(len(steps)):
        if k > 0:
            time.sleep(0.1)
            co4.tick()
        if co4.S['si'] != k:
            check(False, '%s: at step %d, not %d' % (name, co4.S['si'] + 1, k + 1))
            break
        v = co4.view
        shown.append(v.get('how') == '' and v.get('sub') == ''           # the 計算表 line: not shown (2026-12-03)
                     and bool(steps[k]['hint']) == (steps[k]['kind'] in ('add', 'sub'))
                     and 'ステップ' not in v.get('head', '') and '問題 1 /' in v.get('head', ''))
        pq = co4._problem()
        one = pq['op'] in ('add', 'sub', 'put')             # 2 桁 too (2026-12-05), 置く too (2026-12-06)
        t = v.get('tate')
        tates.append((t is not None) == one and (not t or (t['a'], t['b']) == (str(pq['a']), '' if pq['op'] == 'put' else str(pq['b'])))
                     and (not t or ('+' not in v.get('head', '') and '−' not in v.get('head', ''))))
        if steps[k]['kind'] in ('add', 'sub', 'set') and k == len(steps) - 1:
            save('coach9_intro_%d_step.png' % no, render(frame, co4, F))
        feed4(steps[k]['target'])
    check(all(shown) and bool(co4.S.get('stamp_at')),
          '%s: %d steps, no 計算表 line under the title (the hint "%s" kept in the step), no step count on top '
          '("%s"), 正解' % (name, len(steps), steps[-1]['hint'], co4.view.get('head')))
    check(all(tates), '%s: 縦式 for the 足し算・引き算, 2 桁 too (%s)' % (name, co4._problem()))
    co4._show()
    tt = co4.view.get('tate') or {}
    if p['op'] in ('add', 'sub'):                      # 正解 (2026-12-07): the answer under the 縦式 line
        from soroban import render as render_mod  # noqa: E402
        a1, a0 = np.zeros((720, 1280, 3), np.float32), np.zeros((720, 1280, 3), np.float32)   # as render's canvas
        render_mod.draw_tate(a1, tt)
        render_mod.draw_tate(a0, dict(tt, ans=''))
        drawn = int((a1 != a0).any(axis=2).sum())
        check(tt.get('ans') == str(p['ans']) and drawn > 200,
              '%s: 正解 - the answer %s under the 縦式 line (%s, %d px drawn)' % (name, p['ans'], tt.get('ans'), drawn))
        if no in (1, 5):
            save('coach9_intro_%d_answer.png' % no, render(frame, co4, F))
    elif p['op'] == 'put':                             # 入門 #0 (2026-12-06): the number alone, not on the top line
        check(tt.get('a') == str(p['a']) and tt.get('b') == '' and 'を置く' not in co4.view.get('head', ''),
              '%s: 置く - the number in the 縦式 place, not on the top line ("%s")' % (name, co4.view.get('head')))
    js = json.load(open(os.path.join(co4.S['dir'], 'session.json'), encoding='utf-8'))
    check(js['lesson'] == no and js['operation'] == 'intro' and js['version'] == 'v11-python-own-colcnn-hands-halfright',
          '%s: session.json lesson %d' % (name, no))
    coach_mod.STAMP_S = 0.2                                 # then short, to reach the end screen
    time.sleep(0.4)
    co4.tick()
    if co4.S['phase'] == 'done':
        nxt = co4.view.get('sub', '')
        check(('次は [%d]' % (no + 1) in nxt) if no < lessons_mod.MAX_LESSON else ('ここまで' in nxt),
              '%s: the end screen says what comes next ("%s")' % (name, nxt))
        if no == 2:
            save('coach9_intro_done.png', render(frame, co4, F))
    co4.reset()

# 入門 (2026-12-03, 北川・鈴木 2022 図7): the moves after the one to do now drawn faint.  This 「手順なし」 folder
# has no 手順 panel (no formula, no 頭の中 box): Coach.move_focus keeps only which move is to do now
from soroban import render as render_mod  # noqa: E402

coach_mod.STAMP_S = 30.0
co4.c.update(Lesson=4, Wrongcoach=False)


def intro_at(p, k):
    co4.start()
    co4.S['problems'], co4.S['steps'] = [p], co4._plan(p)
    for st_ in co4.S['steps'][:k]:
        feed4(st_['target'])
        time.sleep(0.1)
        co4.tick()
    return co4.move_focus()


# 頭の中 (2026-12-12, 使う人「頭の中のイメージは5+5で繰り上がるイメージじゃないの？」, and on 17 − 9 「このときは
# 10-9は1という感じじゃない頭の中」): adding, the pair that makes 10 (or 5) - 5 + 5 = 10 for 9 + 5, not
# 10 − 5 = 5; taking away, what is left of 10 (or 5) - 10 − 9 = 1 for 17 − 9
from soroban import procedure_panel as pp_mod  # noqa: E402
co4.c['Tejunmode'] = 'visual'                               # the 図解 panel on, for the picture
for no, p_, mid, want in ((3, {'a': 9, 'b': 5, 'op': 'add', 'ans': 14}, None, '5 + 5 = 10'),
                          (3, {'a': 8, 'b': 4, 'op': 'add', 'ans': 12}, None, '4 + 6 = 10'),
                          (3, {'a': 17, 'b': 9, 'op': 'sub', 'ans': 8}, None, '10 − 9 = 1'),
                          (3, {'a': 18, 'b': 9, 'op': 'sub', 'ans': 9}, None, '10 − 9 = 1'),
                          (3, {'a': 11, 'b': 3, 'op': 'sub', 'ans': 8}, None, '10 − 3 = 7'),
                          (2, {'a': 4, 'b': 1, 'op': 'add', 'ans': 5}, None, '1 + 4 = 5'),
                          (2, {'a': 6, 'b': 3, 'op': 'sub', 'ans': 3}, None, '5 − 3 = 2'),
                          (4, {'a': 13, 'b': 6, 'op': 'sub', 'ans': 7}, None, '10 − 6 = 4'),
                          (4, {'a': 13, 'b': 6, 'op': 'sub', 'ans': 7}, 3, '4 + 1 = 5')):
    co4.c['Lesson'] = no
    intro_at(p_, 2)
    if mid is not None:                                     # 13 − 6 after the 十の位's 1 is taken: the 4 to put in
        feed4(mid)
        time.sleep(0.1)
        co4.tick()
    mb = pp_mod.build_state(co4).mental
    check(mb is not None and mb.equation == want, '図解 頭の中 %s%s: "%s" (want "%s", "%s")' % (
        coach_mod.ptext(p_), ' after the 1st move' if mid is not None else '', mb.equation if mb else None, want,
        mb.note if mb else ''))
    if (p_['a'], p_['b']) == (9, 5):
        save('coach9_intro_mental_9p5.png', render(frame, co4, F))
    co4.reset()
# 2026-12-12 (使う人「札の+10と説明の1を入れるもそろえて」): the card under the chips says the chip's number -
# 10 for the bead on the 十の位 in a 一の位 step; a bead in the step's own column as before
for no, p_, mid, want in ((3, {'a': 9, 'b': 5, 'op': 'add', 'ans': 14}, None, ('5 を払う', ['-5', '+10'])),
                          (3, {'a': 9, 'b': 5, 'op': 'add', 'ans': 14}, 4, ('10 を入れる', ['-5', '+10'])),
                          (3, {'a': 17, 'b': 9, 'op': 'sub', 'ans': 8}, None, ('10 を払う', ['-10', '+1'])),
                          (3, {'a': 17, 'b': 9, 'op': 'sub', 'ans': 8}, 7, ('1 を入れる', ['-10', '+1'])),
                          (3, {'a': 11, 'b': 3, 'op': 'sub', 'ans': 8}, 1, ('7 を入れる', ['-10', '+7'])),
                          (5, {'a': 41, 'b': 93, 'op': 'add', 'ans': 134}, 31, ('10 を入れる', ['-1', '+10']))):
    co4.c['Lesson'] = no
    intro_at(p_, 2)
    if mid is not None:
        feed4(mid)
        time.sleep(0.1)
        co4.tick()
    ps = pp_mod.build_state(co4)
    lab = ps.current.label if ps and ps.current else None
    chips = ['%s%d' % (tm.sign, tm.value) for tm in ps.terms] if ps else []
    check((lab, chips) == want, '図解 %s%s: the card "%s", the chips %s (want %s)' % (
        coach_mod.ptext(p_), ' (board %s)' % mid if mid is not None else '', lab, chips, want))
    if (p_['a'], p_['b'], mid) == (9, 5, 4):
        save('coach9_intro_card_9p5_10.png', render(frame, co4, F))
    co4.reset()
co4.c.update(Lesson=4, Tejunmode='off')


def right_empty(scr):
    """The bottom right (where the original folder draws the 手順 panel) is only the background.  From y 600:
    above it the finger legend, one finger a line (2026-12-06), and the colour line under it."""
    area = scr[600:720, 680:1280].astype(np.int32)
    bg = np.array([c * 255.0 for c in render_mod.BG])[::-1]
    return int((np.abs(area - bg).sum(axis=2) > 12).sum()) == 0


f = intro_at({'a': 6, 'b': 7, 'op': 'add', 'ans': 13}, 2)
scr = render(frame, co4, F)
check(co4.S['si'] == 2 and f == {'nums': {1, 2, 3}, 'now': 1, 'done': set()} and right_empty(scr) and
      co4.view.get('how') == '',
      '入門 6 + 7: ① to do now (%s); no 手順 panel, nothing under the title' % f)
faint = not np.array_equal(render_mod.draw_schema(co4, F), render_mod._schema(co4, F))
check(render_mod._focus(co4) == 1 and faint, '入門 6 + 7: ② and ③ drawn faint while ① is to do')
save('coach9_tejun_nashi_6+7.png', scr)
feed4(8)                                                    # ① done: the ones column shows 8
co4.tick()
f = co4.move_focus()
check(f['now'] == 2 and f['done'] == {1} and render_mod._focus(co4) == 2, '入門 6 + 7: after ①, ② now (%s / %s)' % (
    f['now'], f['done']))
feed4(16)                                                   # ③ done first
f = co4.move_focus()
check(f['now'] == 1 and f['done'] == {3}, '入門 6 + 7: the tens bead put first - ① now, ③ done')
feed4(26)                                                   # off the plan (two beads on the tens): no "now"
f = co4.move_focus()
check(f is not None and f['now'] is None and render_mod._focus(co4) is None,
      '入門 6 + 7: a board off the plan - no move marked, nothing faint')
feed4(13)
co4.tick()
f = co4.move_focus()
check(f is not None and f['done'] == {1, 2, 3} and f['now'] is None and render_mod._focus(co4) is None,
      '入門 6 + 7: step done - every move done (%s)' % (f and f['done']))
js = json.load(open(os.path.join(co4.S['dir'], 'session.json'), encoding='utf-8'))
check(js.get('tejun_panel') in (False, 'off'), '手順なし: session.json tejun_panel off (%r)' % js.get('tejun_panel'))
f = intro_at({'a': 13, 'b': 6, 'op': 'sub', 'ans': 7}, 2)
check(f == {'nums': {1, 2, 3}, 'now': 1, 'done': set()} and right_empty(render(frame, co4, F)),
      '入門 13 − 6: ① now, no 手順 panel')
check(intro_at({'a': 3, 'b': 4, 'op': 'add', 'ans': 7}, 1) is None, '入門: nothing on 置く')
co4.reset()
co4.S['phase'] = 'idle'
co4._show()
check('手順なし' in co4.view.get('head', ''), '手順なし: the start screen says "%s"' % co4.view.get('head'))
co4.c['Operation'] = 'add'
co4.start()
co4.S['problems'], co4.S['steps'] = [{'a': 6, 'b': 7, 'op': 'add', 'ans': 13}], co4._plan({'a': 6, 'b': 7, 'op': 'add', 'ans': 13})
for st_ in co4.S['steps'][:2]:
    feed4(st_['target'])
    time.sleep(0.1)
    co4.tick()
check(co4.S['si'] == 2 and co4.move_focus() is None and render_mod._focus(co4) is None,
      '足し算 (not 入門): every move as bright as before')
co4.reset()
co4.c.update(Operation='add', Problems=5, Wrongcoach=True)

# ---- 10. 親指・人差し指の判定 (v10 手指改良, 2026-12-10: 2D, soroban/finger_check.py) -------------------------
from soroban import finger_check as fc_mod  # noqa: E402

print('== 10. 親指・人差し指の判定')
det.process(frame, [])
co.c.update(Completemode='column', Columnreleasems=300, Fingercheck='show')
xs_, pitch_, slots_, _ = fc_mod.layout(det, {}, n)
BSIZE = np.array([120.0 * n, 480.0])


def hand_tips(col, thumb, index):
    """hand_at(col) with its thumb tip and index tip put on the board: (x from the rod in column widths, y in
    board pixels)."""
    pts = np.array(hand_at(col), dtype=np.float64)
    for i, (dx, y) in ((4, thumb), (8, index)):
        pts[i] = L.transform(det.pose['H_b2i'], np.array([[xs_[col] + dx * pitch_, y]]) / BSIZE)[0]
    return pts


def look_tips(value, col, thumb, index, ticks=3):
    """Camera frames with the hand at col, its tips as given, the board reading value (under the hand)."""
    for _ in range(ticks):
        time.sleep(0.03)
        hs = [hand_tips(col, thumb, index)]
        inside = sum(L.points_in_roi(det.pose['H_i2b'], h, det.pose['rect'])[0] for h in hs)
        det.pose.update(reading={'value': str(value).zfill(n), 'conf': [0.95] * n, 'conf_raw': [0.95] * n,
                                 'time': time.time(), 'xs': None, 'pitch': None, 'rows': None},
                        inside=inside, nwanted=4, hands=hs)
        co.tick()


def finish(value):
    """The hand goes away and the board reads value: the step is done (hands away)."""
    look(value, None, ticks=2)
    time.sleep(coach_plan.GUARD_SETTLE + 0.05)
    look(value, None, ticks=2)


def finger_notes():
    return [r[-1] for r in log_rows() if r[1] == 'finger']


def changed(a, b, area):
    x0, y0, x1, y1 = area
    return int((np.abs(a[y0:y1, x0:x1].astype(int) - b[y0:y1, x0:x1].astype(int)).sum(axis=2) > 30).sum())


LEG0, LEG1, NOTE = (676, 392, 1260, 447), (676, 449, 1260, 500), (20, 660, 668, 715)
c10, c1 = n - 2, n - 1
# a: 3 + 11, the 十の位 (0 -> 1, 一珠を入れる) pushed up with the thumb: the thumb tip below the bead, the index
# finger resting near the beam
at_step([{'a': 3, 'b': 11, 'op': 'add', 'ans': 14}], 2)
check(co.step()['title'] == '十の位に 1 を足す' and co.S['cur'] == 3, '指 a: 3 + 11 at "%s"' % co.step()['title'])
check(det.pose.get('finger_paths') and len(det.pose['finger_paths']) == 1, '指 a: one push path for the detector window')
look_tips(3, c10, (0.05, 300.0), (0.1, 185.0), ticks=3)
look_tips(3, c10, (0.05, 262.0), (0.1, 175.0), ticks=2)         # the bead goes up under the thumb
save('finger_detect.png', det.draw_overlay(frame))
finish(13)
nt = finger_notes()
check(co.S['si'] == 3 or co.S['done_at'], '指 a: the step is done as before (%s)' % co.S['si'])
check(nt and nt[-1].startswith('ok: 十の位 一珠 入れる 1 - expected 親指, used 親指'), '指 a: log.csv "%s"' % (nt[-1:]))
fn = co.finger_note()
check(fn and fn['text'] == '◎ 親指で一珠を入れました' and fn['ok'] and fn['row'] == 0,
      '指 a: the screen says "%s" (legend line %s)' % (fn and fn['text'], fn and fn['row']))
img_on = render(frame, co, F)
keep, co.finger_msg = co.finger_msg, None
img_off = render(frame, co, F)
co.finger_msg = keep
check(changed(img_on, img_off, LEG0) > 300 and changed(img_on, img_off, LEG1) == 0 and changed(img_on, img_off, NOTE) > 50,
      '指 a: the thumb line of the legend framed, the words in the note line (%d / %d / %d px)' % (
          changed(img_on, img_off, LEG0), changed(img_on, img_off, LEG1), changed(img_on, img_off, NOTE)))
save('finger_ok_thumb.png', img_on)
fcsv = os.path.join(co.S['dir'], 'fingers.csv')
frows = open(fcsv, encoding='utf-8-sig').read().splitlines() if os.path.exists(fcsv) else []
check(frows and frows[0].split(',') == fc_mod.CSV_HEADER and sum(r.endswith(',thumb') for r in frows) >= 4,
      'fingers.csv: the header and the frames that voted thumb (%d rows)' % (len(frows) - 1))
js = json.load(open(os.path.join(co.S['dir'], 'session.json'), encoding='utf-8'))
check((js.get('finger_check') or {}).get('mode') == 'show', 'session.json finger_check %s' % js.get('finger_check'))
co.reset()

# b: the same bead pushed up with the index finger (the thumb tucked away below): 親指でないと言う, the step goes on
at_step([{'a': 3, 'b': 11, 'op': 'add', 'ans': 14}], 2)
look_tips(3, c10, (0.3, 460.0), (0.0, 300.0), ticks=3)
look_tips(3, c10, (0.3, 440.0), (0.0, 265.0), ticks=2)
finish(13)
nt = finger_notes()
fn = co.finger_note()
check(nt and nt[-1].startswith('ng: 十の位 一珠 入れる 1 - expected 親指, used 人差し指'), '指 b: log.csv "%s"' % nt[-1:])
check(fn and fn['text'] == '△ 一珠を入れるのは親指です（いまは人差し指）' and not fn['ok'] and fn['row'] == 0
      and fn['rgb'] == coach_mod.WRONG_RGB, '指 b: the screen says "%s" in orange' % (fn and fn['text']))
check(co.S['si'] == 3 or co.S['done_at'], '指 b: a wrong finger does not stop the step')
save('finger_ng_index.png', render(frame, co, F))
co.reset()

# c: 4 − 1, 一珠を払う with the index finger on top of the bead: right
at_step([{'a': 4, 'b': 1, 'op': 'sub', 'ans': 3}], 2)
look_tips(4, c1, (0.2, 450.0), (0.0, 300.0), ticks=4)
finish(3)
nt = finger_notes()
check(nt and nt[-1].startswith('ok: 一の位 一珠 払う 1 - expected 人差し指, used 人差し指'), '指 c: 4 − 1 log.csv "%s"' % nt[-1:])
check(co.finger_note() and co.finger_note()['text'] == '◎ 人差し指で一珠を払いました' and co.finger_note()['row'] == 1,
      '指 c: the screen says "%s"' % (co.finger_note() or {}).get('text'))
co.reset()

# d: 6 を置く (五珠と一珠を同時につまむ): the index finger on the 五珠, the thumb under the 一珠 - both right
time.sleep(1.05)                                            # a session folder of its own (named by the second)
at_step([{'a': 6, 'b': 1, 'op': 'add', 'ans': 7}], 1)
look_tips(0, c1, (0.05, 280.0), (0.0, 60.0), ticks=4)
finish(6)
nt = finger_notes()
check(len(nt) == 2 and all(x.startswith('ok:') for x in nt) and any('五珠 入れる - expected 人差し指' in x for x in nt)
      and any('一珠 入れる 1 - expected 親指' in x for x in nt), '指 d: 6 を置く - the 五珠 by the index finger, the 一珠 by the thumb (%s)' % nt)
co.reset()

# e: no hand seen near the bead: unknown - logged, nothing on the screen
at_step([{'a': 3, 'b': 11, 'op': 'add', 'ans': 14}], 2)
look(3, c1 - 4, ticks=3)                                    # a hand far left, nowhere near the 十の位's bead
finish(13)
nt = finger_notes()
check(nt and nt[-1].startswith('unknown: 十の位 一珠 入れる 1') and co.finger_note() is None,
      '指 e: unknown when no fingertip came near ("%s"), nothing shown' % nt[-1:])
co.reset()

# f: Fingercheck log (judged and logged, not shown) and off (not judged)
co.c['Fingercheck'] = 'log'
at_step([{'a': 3, 'b': 11, 'op': 'add', 'ans': 14}], 2)
look_tips(3, c10, (0.3, 460.0), (0.0, 300.0), ticks=3)
finish(13)
check(finger_notes() and finger_notes()[-1].startswith('ng:') and co.finger_note() is None,
      'Fingercheck log: the wrong finger in log.csv only (%s)' % finger_notes()[-1:])
co.reset()
co.c['Fingercheck'] = 'off'
time.sleep(1.05)                                            # a session folder of its own
at_step([{'a': 3, 'b': 11, 'op': 'add', 'ans': 14}], 2)
look_tips(3, c10, (0.3, 460.0), (0.0, 300.0), ticks=3)
finish(13)
check(not finger_notes() and co.finger_note() is None and det.pose.get('finger_paths') is None,
      'Fingercheck off: no finger rows, nothing shown')
co.reset()
co.c['Fingercheck'] = 'show'

# g: 列の右半分 (this folder's Completemode halfright): the thumb pushes the 十の位's bead up, then the fingertips
# go right of the rod and stay there - the step is done with the hand still on the board, the thumb judged right
co.c.update(Completemode='column', Halfholdms=500, Halfline=0.5, Halfleft=True, Halftips=[4, 8])
at_step([{'a': 3, 'b': 11, 'op': 'add', 'ans': 14}], 2)
co.c['Completemode'] = 'halfright'
look_tips(3, c10, (0.05, 300.0), (0.1, 185.0), ticks=3)
look_tips(13, c10, (0.25, 255.0), (0.3, 175.0), ticks=2)       # the bead went up; the tips right of the rod
time.sleep(0.55)
look_tips(13, c10, (0.25, 255.0), (0.3, 175.0), ticks=3)
nt = finger_notes()
check(co.S['done_at'] or co.S['si'] == 3, '指 g: 列の右半分 - the step done with the hand still on the board')
check(nt and nt[-1].startswith('ok: 十の位 一珠 入れる 1 - expected 親指, used 親指'), '指 g: 列の右半分 log.csv "%s"' % nt[-1:])
check(co.finger_note() and co.finger_note()['text'] == '◎ 親指で一珠を入れました', '指 g: the screen says "%s"' % (
    co.finger_note() or {}).get('text'))
co.reset()
co.c['Completemode'] = 'column'

# the votes: a tie or too few frames is unknown; the votes of moves not judged yet carry over to the next step
fk = fc_mod.FingerCheck(min_votes=2)
fk.begin(('t', 0), [(6, 'earth', 'in', 1)], [0] * 7)
fk.moves[0]['votes'] = {'thumb': 2, 'index': 2}
fk.begin(('t', 1), [(6, 'earth', 'in', 1), (5, 'earth', 'in', 1)], [0] * 7)
r1 = fk.judge([0, 0, 0, 0, 0, 0, 1])
fk2 = fc_mod.FingerCheck(min_votes=2)
fk2.begin(('t', 0), [(6, 'earth', 'in', 1)], [0] * 7)
fk2.moves[0]['votes'] = {'thumb': 1, 'index': 0}
r2 = fk2.judge([0, 0, 0, 0, 0, 0, 1])
check(len(r1) == 1 and r1[0]['votes'] == {'thumb': 2, 'index': 2} and r1[0]['verdict'] == 'unknown'
      and r2[0]['verdict'] == 'unknown', 'votes carried over; a tie and 1 frame are unknown')

print('\nscreens in', OUT)
print('ALL OK' if not fails else '%d FAILED' % len(fails))
sys.exit(1 if fails else 0)
