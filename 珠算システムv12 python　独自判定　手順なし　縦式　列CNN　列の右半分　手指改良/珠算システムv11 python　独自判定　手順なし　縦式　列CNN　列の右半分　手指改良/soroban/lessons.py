"""入門モード (珠算システムv7, 2026-12-03): lessons for real beginners, after the YouTube series
『親子で学べるそろばん』 #0-#5 (りんのそろばん教室; 10級〜9級), as summed up in 0_5.md:

  #0 そろばんの基本            put 1, 2, ..., 9 in order (ご破算, 一珠 = 1, 五珠 = 5, 梁に寄せた珠を数える)
  #1 基本のたし算・ひき算      1 桁, no 5 / 10 complement (直接) - the fingering: 一珠を入れる = 親指,
                               一珠を払う = 人差し指, 五珠 = 人差し指
  #2 5玉を使う                 1 桁, 5の補数 (1 と 4, 2 と 3)
  #3 10の位を使う              1 桁 (引き算 11-18 から), 10の補数, the ones without a 5の補数
  #4 総復習                    first the hard ones (10の補数 with a 5の補数 in the ones: 6+7, 13-6),
                               then #1-#3 mixed
  #5 2桁のたし算・ひき算       2 桁 ± 2 桁, from the 十の位 (50 / 100 の繰り上がり・繰り下がり)

Problems are ordinary {'a', 'b', 'op', 'ans'} (op add / sub), except #0: op 'put' (ご破算, then put a).
annotate() adds to each step of a plan the line the beginner sees under the title: 'hint', the rule of
the そろばん 計算表 (「4は 5をたして 1をひく」) on a 足す / 引く step; 'hint2' (once the bead moves in words)
is always '' now.  v8, 2026-12-03: the hint is not shown any more (the user: 「7は 3をひいて 10をたす この部分を
消して」).  (In the 「手順なし」 folder there is no 手順 panel or 頭の中 box either.)  The hint stays
in the steps, checked against the 計算表.  Pure functions: checked by tools/check_plans.py without the camera."""
import random

from .coach_plan import digits_of, plan, random_problems, sound_problem, technique

LESSONS = [
    {'no': 0, 'title': 'そろばんの基本（数を置く）',
     'points': ['左手でそろばんを押さえ，右手ではじく', '一珠（下）は1つで 1，五珠（上）は 5',
                '梁に寄せた珠だけを数える', 'ご破算：珠を全部 梁から離して 0']},
    {'no': 1, 'title': '基本のたし算・ひき算',
     'points': ['一珠を入れる（上げる）＝親指', '一珠を払う（下げる）＝人差し指', '五珠を入れる・払う＝人差し指',
                'はやさより，正しい指で1回で']},
    {'no': 2, 'title': '5玉を使ったたし算・ひき算',
     'points': ['たし算：1は 5をたして 4をひく', 'たし算：2は 5をたして 3をひく', 'ひき算：1は 4をたして 5をひく',
                'ひき算：2は 3をたして 5をひく']},
    {'no': 3, 'title': '10の位を使ったたし算・ひき算',
     'points': ['たし算：4は 6をひいて 10をたす', 'たし算：8は 2をひいて 10をたす', 'ひき算：5は 10をひいて 5をたす',
                'ひき算：9は 10をひいて 1をたす']},
    {'no': 4, 'title': 'たし算・ひき算の総復習',
     'points': ['5と10を両方使う（例 6＋7）', '7は 3をひいて 10をたす', '　3をひく＝2をたして 5をひく',
                '後半は #1〜#3 のまぜ問題']},
    {'no': 5, 'title': '2桁のたし算・ひき算',
     'points': ['左の位（十の位）から順に', '十の位の五珠＝50（5の補数と同じ）', '百の位へ＝100（10の補数と同じ）',
                '位がずれないように，指の位置を確かめる']},
]
MAX_LESSON = len(LESSONS) - 1


def lesson(no):
    return LESSONS[max(0, min(int(no), MAX_LESSON))]


def lesson_text(no):
    """'入門 #2 5玉を使ったたし算・ひき算'."""
    L = lesson(no)
    return '入門 #%d %s' % (L['no'], L['title'])


# ---- which technique a one-digit problem needs ------------------------------------------------------
def kind_of(p, n):
    """'put', 'direct', 'five', 'ten', 'combo' (10の補数 that needs a 5の補数 in its column) or 'other'
    (more than one 補数 step, or a complement that reaches the next column but one)."""
    if p['op'] == 'put':
        return 'put'
    steps = [s for s in plan(p, n) if s['kind'] in ('add', 'sub')]
    names = [s['tech'] for s in steps]
    if len(steps) != 1:
        return 'other'
    t, how = names[0], steps[0]['how']
    if '左の位も' in how or '左の位は' in how:
        return 'other'
    if t.startswith('直接'):
        return 'direct'
    if t.startswith('5の補数'):
        return 'five'
    return 'combo' if '5の補数' in how else 'ten'


def _singles(n):
    """Every one-digit 足し算 / 引き算 a beginner meets: a, b in 1..9 (引き算 from 2..18), by kind."""
    out = {}
    for a in range(1, 10):
        for b in range(1, 10):
            p = {'a': a, 'b': b, 'op': 'add', 'ans': a + b}
            if sound_problem(p, n):
                out.setdefault(kind_of(p, n), []).append(p)
    for a in list(range(2, 10)) + list(range(11, 19)):
        for b in range(1, 10):
            if b >= a:
                continue
            p = {'a': a, 'b': b, 'op': 'sub', 'ans': a - b}
            if a >= 10 and a % 10 >= b:              # 11-18: only with a 繰り下がり
                continue
            if sound_problem(p, n):
                out.setdefault(kind_of(p, n), []).append(p)
    return out


def _take(rng, pool, count):
    """count problems from pool, 足し算 and 引き算 in turns, no problem twice until all were used."""
    adds = [p for p in pool if p['op'] == 'add']
    subs = [p for p in pool if p['op'] == 'sub']
    rng.shuffle(adds)
    rng.shuffle(subs)
    out, i, j = [], 0, 0
    turn = 'add'
    while len(out) < count and (adds or subs):
        src = adds if (turn == 'add' and adds) or not subs else subs
        k = i if src is adds else j
        out.append(src[k % len(src)])
        if src is adds:
            i += 1
        else:
            j += 1
        turn = 'sub' if turn == 'add' else 'add'
    return out


def lesson_count(no, count):
    """How many problems lesson no gives for config Problems = count: #0 always goes through 1-9 in order
    (the user, 2026-12-03: 「1〜9 順番でいい」), so at least 9."""
    return max(int(count), 9) if lesson(no)['no'] == 0 else int(count)


def lesson_problems(no, count, seed, n):
    """count problems of lesson no for an abacus of n columns (the same seed gives the same set).
    #0: 1, 2, ..., 9 in order (then again from 1 when Problems is more than 9), whatever the seed."""
    no = lesson(no)['no']
    rng = random.Random(seed)
    if no == 0:
        return [{'a': k % 9 + 1, 'b': 0, 'op': 'put', 'ans': k % 9 + 1} for k in range(lesson_count(0, count))]
    if no == 5:
        return random_problems(count, seed, 'mix', n, 2)
    pools = _singles(n)
    if no in (1, 2, 3):
        return _take(rng, pools[{1: 'direct', 2: 'five', 3: 'ten'}[no]], count)
    hard = (count + 1) // 2                          # #4: the hard ones first, then #1-#3 mixed
    mix = []
    for _ in range(count - hard):
        mix += _take(rng, pools[rng.choice(['direct', 'five', 'ten'])], 1)
    return _take(rng, pools['combo'], hard) + mix


# ---- the beginner's words for each step -------------------------------------------------------------
# In the words of the そろばん 計算表 the video shows (the user, 2026-12-03):
#   たしざん（5だまをつかう）  1は5をたして4をひく … 4は5をたして1をひく
#   ひきざん（5だまをつかう）  1は4をたして5をひく … 4は1をたして5をひく
# and, as #3 teaches the 10, 8 + 4: 「4は 6をひいて 10をたす」, 12 - 5: 「5は 10をひいて 5をたす」.
# Only that rule was shown, in the line under the title - not shown since v8, 2026-12-03 (the second line - which place,
# which beads - is not shown; the arrows and the finger marks tell it).  hint2 stays '' (coach.py reads it).
def _rule5(op, y):
    return ('%dは 5をたして %dをひく' if op == 'add' else '%dは %dをたして 5をひく') % (y, 5 - y)


def hints(cur, st, n):
    """('hint', 'hint2') for one step, the board showing cur when it begins: hint = the rule of the 計算表
    for a 足す / 引く step, '' for ご破算 and 置く (the user, 2026-12-03); hint2 is always ''."""
    kind = st['kind']
    if kind not in ('add', 'sub'):
        return ('', '')
    y, place = st['digit'], st['place']
    x = digits_of(cur, n)[n - 1 - place]
    name, _how = technique(cur, y, place, kind, n)
    if kind == 'add':
        if x + y <= 9:
            return (_rule5('add', y) if name.startswith('5の補数') else '%dを たす' % y, '')
        return ('%dは %dをひいて 10をたす' % (y, 10 - y), '')
    if x >= y:
        return (_rule5('sub', y) if name.startswith('5の補数') else '%dを ひく' % y, '')
    return ('%dは 10をひいて %dをたす' % (y, 10 - y), '')


def annotate(steps, n):
    """Adds 'hint' and 'hint2' to every step of a plan (in place); returns the steps."""
    cur = 0
    for st in steps:
        st['hint'], st['hint2'] = hints(cur, st, n)
        cur = st['target']
    return steps


def next_lesson_text(no):
    no = lesson(no)['no']
    if no >= MAX_LESSON:
        return '入門はここまで。[o] で 足し算・引き算 の練習へ'
    return '次は [%d] で %s' % (no + 1, lesson_text(no + 1))
