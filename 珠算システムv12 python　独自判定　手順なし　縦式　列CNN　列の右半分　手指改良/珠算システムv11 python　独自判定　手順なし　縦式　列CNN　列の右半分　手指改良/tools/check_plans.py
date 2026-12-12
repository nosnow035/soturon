"""Check the plans of 珠算システムv5 (四則演算), without the camera.

  uv run tools/check_plans.py

1. the examples: かけ算 by 両落とし (the method used, 2026-11-24) as the soroban schools' pages show them
   (よみかきそろばんくらぶ 12×34, まなぶてらす 782×58, たかなし珠算教室 245×789, 100日後にそろばん完全マスター
   36×51): the order of the 九九 and where the first answer goes; then the examples of 文部科学省
   「参考資料２ 珠算編」 (わり算 pp. 53-65) on a 7-column abacus: which column each step changes, in which
   order, the board after it.
2. all problems: every かけ算 / わり算 of the sizes that fit on 7 columns (larger sizes: 20000 random
   ones) is planned and played through: each step changes the board the right way, the last board is
   the answer, and the bead moves of every step can be listed.  Also counted: the わり算 that need
   商の修正 (the problems avoid them), and the plans in which a board comes again (the coach must not take
   such a board for a step done - see the coach's tick).
3. the problem maker: the problems for several seeds are sound.
4. 間違いの判定 (v5, 2026-12-01, 「区切り以外は間違い」): for the steps of many problems, the boards on the
   taught way are 途中 (a 区切り), every single bead moved from a 区切り is judged as the taught order says
   (outside the step's range: put back; part way: short; another order: order), and the board put back
   is fine again.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from soroban import coach_plan as P  # noqa: E402

N = 7
fails = []


def check(ok, what):
    print(('ok    ' if ok else 'FAIL  ') + what)
    if not ok:
        fails.append(what)


def cols_changed(a, b, n=N):
    da, db = P.digits_of(a, n), P.digits_of(b, n)
    return [c for c in range(n) if da[c] != db[c]]


def show(p, n=N):
    """The steps as (kind, column, digit, board) after the ご破算 and the first number."""
    out = []
    for s in P.plan(p, n)[2:]:
        out.append((s['kind'], s['col'], s['digit'], s['target']))
    return out


# ---- 1. the examples --------------------------------------------------------------------------------
print('== 1a. かけ算 by 両落とし (7 columns; column 0 = leftmost, 6 = rightmost)')


def kuku_order(p):
    """The 九九 of the plan in order, e.g. ['1×3', '1×4', '2×3', '2×4'] (one entry per 九九)."""
    out = []
    for s in P.plan(p, N)[1:]:
        k = s['title'].split('＝')[0]
        if not out or out[-1] != k or s['col'] <= prev_col:
            out.append(k)
        prev_col = s['col']
    return out


A, B = 'kakerareru', 'kakeru'                         # the two orders (coach_plan MUL_ORDER_NAME)
for a, b, mo, order, first_col, src in (
        (27, 82, B, ['2×8', '7×8', '2×2', '7×2'], 4, 'B, the order used (the user: 2×8 then 7×8)'),
        (36, 24, B, ['3×2', '6×2', '3×4', '6×4'], 4, 'B, coeteco: 3×2→6×2→3×4→6×4'),
        (27, 82, A, ['2×8', '2×2', '7×8', '7×2'], 4, 'A'),
        (12, 34, A, ['1×3', '1×4', '2×3', '2×4'], 4, 'A, よみかきそろばんくらぶ: 1×3→1×4→2×3→2×4'),
        (782, 58, A, ['7×5', '7×8', '8×5', '8×8', '2×5', '2×8'], 5, 'A, まなぶてらす: 7×5→7×8→8×5→8×8→2×5→2×8, 5桁目から'),
        (245, 789, A, ['2×7', '2×8', '2×9', '4×7', '4×8', '4×9', '5×7', '5×8', '5×9'], 6, 'A, たかなし珠算教室: 2×7, 2×8, 2×9, 4×7 ...'),
        (36, 51, A, ['3×5', '3×1', '6×5', '6×1'], 4, 'A, 100日後にそろばん完全マスター: 4桁目から')):
    p = {'a': a, 'b': b, 'op': 'mul', 'ans': a * b, 'order': mo}
    st = P.plan(p, N)
    got = kuku_order(p)
    t1 = st[1]['col'] if int(st[1]['title'].split('＝')[1][:2]) >= 10 else st[1]['col'] - 1   # the 1st 九九's tens
    check(got == order and st[-1]['target'] == a * b and st[0]['kind'] == 'clear' and
          all(s['kind'] == 'add' for s in st[1:]),
          '%d × %d = %d: 九九 %s (%s)' % (a, b, a * b, '→'.join(got), src))
    check(N - t1 == first_col,
          '%d × %d: the first 九九 answer starts in the %d column from the right' % (a, b, first_col))
    if (a, b) == (36, 51):
        six = [s for s in st if s['title'].startswith('6×5')][0]
        check(N - six['col'] == 3, '36 × 51: 6×5 starts in the 3rd column (1 + 2)')
for s in P.plan({'a': 27, 'b': 82, 'op': 'mul', 'ans': 2214}, N)[1:]:
    print('      ', s['title'])

print('== 1b. 文部科学省「参考資料２ 珠算編」: わり算 (7 columns)')
ex = [
    # 68÷2: 3 two columns left of 6, take 6; 4 two columns left of 8, take 8 -> 34 at columns 3-4
    ({'a': 68, 'b': 2, 'op': 'div', 'ans': 34, 'rem': 0}, 68,
     [('add', 3, 3, 3068), ('sub', 5, 6, 3008), ('add', 4, 4, 3408), ('sub', 6, 8, 3400)]),
    # 52÷4: 1 two left of 5, take 4; 12 is left: 3 just left of it, take 12
    ({'a': 52, 'b': 4, 'op': 'div', 'ans': 13, 'rem': 0}, 52,
     [('add', 3, 1, 1052), ('sub', 5, 4, 1012), ('add', 4, 3, 1312), ('sub', 5, 1, 1302), ('sub', 6, 2, 1300)]),
    # 736÷4: 1 two left of 7, take 4; 33: 8 just left, take 32; 16: 4 just left, take 16 -> 184
    ({'a': 736, 'b': 4, 'op': 'div', 'ans': 184, 'rem': 0}, 736,
     [('add', 2, 1, 10736), ('sub', 4, 4, 10336), ('add', 3, 8, 18336), ('sub', 4, 3, 18036),
      ('sub', 5, 2, 18016), ('add', 4, 4, 18416), ('sub', 5, 1, 18406), ('sub', 6, 6, 18400)]),
    # 72÷24: 7÷2 -> 3 two left of 7, take 6 (3×2), then 12 (3×4) one column lower
    ({'a': 72, 'b': 24, 'op': 'div', 'ans': 3, 'rem': 0}, 72,
     [('add', 3, 3, 3072), ('sub', 5, 6, 3012), ('sub', 5, 1, 3002), ('sub', 6, 2, 3000)]),
    # 120÷30: 12÷3 -> 4 just left of 12, take 12 (4×3), nothing for 4×0
    ({'a': 120, 'b': 30, 'op': 'div', 'ans': 4, 'rem': 0}, 120,
     [('add', 3, 4, 4120), ('sub', 4, 1, 4020), ('sub', 5, 2, 4000)]),
    # 695÷3 = 231 あまり 2 (textbook 4.1 3.(4))
    ({'a': 695, 'b': 3, 'op': 'div', 'ans': 231, 'rem': 2}, 695,
     [('add', 2, 2, 20695), ('sub', 4, 6, 20095), ('add', 3, 3, 23095), ('sub', 5, 9, 23005),
      ('add', 4, 1, 23105), ('sub', 6, 3, 23102)]),
]
for p, set_board, want in ex:
    st = P.plan(p, N)
    got = show(p)
    name = '%d %s %d' % (p['a'], P.OP_SIGN[p['op']], p['b'])
    check(st[1]['target'] == set_board, '%s: the first number is put as %07d' % (name, st[1]['target']))
    check(got == want, '%s: steps %s' % (name, ' '.join('%s@%d:%d' % (k, c, d) for k, c, d, _ in got)))
    check(st[-1]['target'] == P.answer_board(p, N), '%s: the board ends as %07d (answer %s)' % (
        name, st[-1]['target'], P.answer_text(p)))
for s in P.plan({'a': 736, 'b': 4, 'op': 'div', 'ans': 184, 'rem': 0}, N)[2:]:
    print('      ', s['title'])
for s in P.plan({'a': 72, 'b': 24, 'op': 'div', 'ans': 3, 'rem': 0}, N)[2:]:
    print('      ', s['title'])
check(P.needs_correction({'a': 81, 'b': 27, 'op': 'div', 'ans': 3, 'rem': 0}),
      '81 ÷ 27 (8÷2 -> 4 is too big) needs 商の修正 (textbook 4.2 2.(3))')
check(not P.needs_correction({'a': 72, 'b': 24, 'op': 'div', 'ans': 3, 'rem': 0}), '72 ÷ 24 does not')

# ---- 2. every problem that fits ---------------------------------------------------------------------
print('== 2. every problem of these sizes on %d columns' % N)


def play(p, n=N):
    """'' when every step changes the board and its bead moves can be listed."""
    st = P.plan(p, n)
    prev = None
    for s in st:
        if prev is not None and s['target'] == prev:
            return 'a step that changes nothing'
        if s['kind'] in ('add', 'sub') and prev is not None:
            if not P.groups(prev, s, n):
                return 'no bead moves'
            if s['kind'] == 'add' and s['target'] <= prev or s['kind'] == 'sub' and s['target'] >= prev:
                return 'a step goes the wrong way'
        prev = s['target']
    return P.check_plan(p, n)


def repeats(p, n=N):
    ts = [s['target'] for s in P.plan(p, n)]
    return len(set(ts)) != len(ts)


def numbers(d):
    return range(2, 10) if d == 1 else range(10 ** (d - 1), 10 ** d)


import random  # noqa: E402

SAMPLE = 20000                                           # larger sizes: this many random problems
rng = random.Random(1)
t0 = time.time()
for mo, sizes in (('kakeru', ((1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (4, 1), (3, 2), (5, 1),
                                (4, 2), (3, 3), (6, 1), (5, 2), (4, 3))),
                  ('kakerareru', ((2, 2), (3, 2), (4, 3)))):
  for da, db in sizes:
    pairs = [(a, b) for a in numbers(da) for b in numbers(db)] if len(numbers(da)) * len(numbers(db)) <= 10000 \
        else [(rng.choice(numbers(da)), rng.choice(numbers(db))) for _ in range(SAMPLE)]
    bad, rep = [], 0
    for a, b in pairs:
        p = {'a': a, 'b': b, 'op': 'mul', 'ans': a * b, 'order': mo}
        why = play(p)
        rep += repeats(p)
        if why:
            bad.append((a, b, why))
    check(not bad, 'かけ算 (両落とし, %s) %d けた × %d けた: %d problems%s, %d bad %s; a board comes again in %d' % (
        P.MUL_ORDER_NAME[mo], da, db, len(pairs), '' if len(pairs) < SAMPLE else ' (random)', len(bad),
        bad[:3], rep))
for da, db in ((1, 1), (2, 1), (3, 1), (2, 2), (4, 1), (5, 1), (3, 2), (4, 2), (5, 2), (5, 3)):
    every = [(a, b) for b in numbers(db) for a in range(max(b, 10 ** (da - 1)), 10 ** da)] \
        if len(numbers(db)) * 10 ** da <= 100000 else None
    pairs = every
    if pairs is None:
        pairs = []
        while len(pairs) < SAMPLE:
            b = rng.choice(numbers(db))
            a = rng.randint(10 ** (da - 1), 10 ** da - 1)
            if a >= b:
                pairs.append((a, b))
    bad, corr, rep = [], 0, 0
    for a, b in pairs:
        q, r = divmod(a, b)
        p = {'a': a, 'b': b, 'op': 'div', 'ans': q, 'rem': r}
        corr += P.needs_correction(p)
        rep += repeats(p)
        why = play(p)
        if why:
            bad.append((a, b, why))
    check(not bad, 'わり算 %d けた ÷ %d けた: %d problems%s (with remainders), %d bad %s; %d need 商の修正; a board comes again in %d' % (
        da, db, len(pairs), '' if every else ' (random)', len(bad), bad[:3], corr, rep))
print('      (%.1f s)' % (time.time() - t0))

# ---- 3. the problem maker ---------------------------------------------------------------------------
print('== 3. problems made')
for mode, mul, div, rem in (('mul', (2, 1), (2, 1), False), ('mul', (2, 2), (2, 1), False), ('mul', (4, 3), (2, 1), False),
                            ('div', (2, 1), (2, 1), False), ('div', (3, 1), (3, 1), False),
                            ('div', (3, 2), (3, 2), False), ('div', (3, 1), (3, 1), True),
                            ('all', (2, 1), (3, 1), False)):
    probs = [q for seed in range(200) for q in P.problems(5, seed, mode, 3, mul, div, rem)]
    bad = [q for q in probs if P.check_plan(q, N) or P.needs_correction(q)]
    sizes = {(len(str(q['a'])), len(str(q['b']))) for q in probs if q['op'] in ('mul', 'div')}
    exact = sum(1 for q in probs if q['op'] == 'div' and not q.get('rem'))
    ndiv = sum(1 for q in probs if q['op'] == 'div')
    check(not bad, '%s %s: %d problems, %d bad, sizes %s, わり算 without remainder %d / %d' % (
        mode, mul if mode == 'mul' else div if mode == 'div' else (mul, div), len(probs), len(bad),
        sorted(sizes), exact, ndiv))

# ---- 3b. 毎回ちがう問題 (Randomproblems, 2026-11-25) -----------------------------------------------------
print('== 3b. random problems (a new seed at each start)')
from collections import Counter  # noqa: E402
t0 = time.time()
for mode, d, mul, div, rem in (('add', 1, (2, 1), (2, 1), False), ('add', 3, (2, 1), (2, 1), False),
                               ('add', 6, (2, 1), (2, 1), False), ('sub', 1, (2, 1), (2, 1), False),
                               ('sub', 3, (2, 1), (2, 1), False), ('mix', 2, (2, 1), (2, 1), False),
                               ('mul', 3, (1, 1), (2, 1), False), ('mul', 3, (2, 2), (2, 1), False),
                               ('mul', 3, (4, 3), (2, 1), False), ('div', 3, (2, 1), (2, 1), False),
                               ('div', 3, (2, 1), (3, 2), False), ('div', 3, (2, 1), (5, 3), True),
                               ('all', 3, (2, 1), (3, 1), False)):
    sets = [P.random_problems(5, seed, mode, N, d, mul, div, rem) for seed in range(1, 301)]
    probs = [q for s in sets for q in s]
    bad = [q for q in probs if not P.sound_problem(q, N)]
    twice = sum(1 for s in sets if len({(q['op'], q['a'], q['b']) for q in s}) < len(s))
    want = {'mix': ['add', 'sub'], 'all': ['add', 'sub', 'mul', 'div']}.get(mode, [mode])
    ops = [Counter(q['op'] for q in s) for s in sets]
    uneven = sum(1 for c in ops if max(c[k] for k in want) - min(c[k] for k in want) > 1 or set(c) - set(want))
    techs = Counter(k for q in probs for k in P.tech_kinds(q, N))
    no_mix = sum(1 for s in sets if len({k for q in s for k in P.tech_kinds(q, N)}) < 2)
    distinct = len({tuple((q['op'], q['a'], q['b']) for q in s) for s in sets})
    check(not bad and not twice and not uneven, '%s %s: %d sets, %d different; %d bad, %d with a problem twice, '
          '%d with the operations uneven; steps 直接 %d / 5の補数 %d / 10の補数 %d; sets with one technique only %d' % (
              mode, d if mode in ('add', 'sub', 'mix') else mul if mode == 'mul' else div if mode == 'div' else (d, mul, div),
              len(sets), distinct, len(bad), twice, uneven, techs['d'], techs['5'], techs['10'], no_mix))
check(P.random_problems(5, 123456, 'all', N, 3, (2, 1), (3, 1)) == P.random_problems(5, 123456, 'all', N, 3, (2, 1), (3, 1)),
      'the same seed makes the same set again')
small = P.random_problems(99, 7, 'mul', N, 3, (1, 1))
check(all(P.sound_problem(q, N) for q in small) and len({(q['a'], q['b']) for q in small}) == 64,
      'かけ算 1 桁 × 1 桁, 99 problems: all sound, all %d different ones used before any comes again' % 64)
seeds = {P.new_seed() for _ in range(1000)}
check(len(seeds) > 990 and min(seeds) >= 1 and max(seeds) < 1000000, 'new seeds: %d different of 1000' % len(seeds))
print('      (%.1f s)' % (time.time() - t0))


# ---- 4. 間違いの判定 (v5, 2026-12-01: 「区切り以外は間違い」) -----------------------------------------------------
print('== 4. 間違い: judge_board (途中 / range / short / order), check_board, fix_groups')


def path_boards(start, st, n=N):
    """The boards on the taught way through a step: after each group of its moves, in order (the 区切り)."""
    out, cur = [start], start
    for _, ms in P.groups(start, st, n):
        d = P.digits_of(cur, n)
        for c, part, way, cnt in ms:
            h, e = d[c] >= 5, d[c] % 5
            if part == 'heaven':
                h = way == 'in'
            else:
                e += cnt if way == 'in' else -cnt
            d[c] = 5 * h + e
        cur = int(''.join(map(str, d)))
        out.append(cur)
    return out


def one_bead(board, n=N):
    """Every board one bead away from board: one 五珠 moved, or one 一珠 in / out -> (col, part, way, new)."""
    d = P.digits_of(board, n)
    for c in range(n):
        h, e = d[c] >= 5, d[c] % 5
        cands = [('heaven', 'out' if h else 'in', (0 if h else 5) + e)]
        if e < 4:
            cands.append(('earth', 'in', 5 * h + e + 1))
        if e > 0:
            cands.append(('earth', 'out', 5 * h + e - 1))
        for part, way, nd in cands:
            dd = list(d)
            dd[c] = nd
            yield c, part, way, int(''.join(map(str, dd)))


def check_step(start, st, n=N, rng=None, extra=20):
    """'' when the step from start behaves; else what went wrong.
      - the boards on the taught way: 'start', then 'pause' at every 区切り, 'done' at the target
      - from each 区切り, every single bead moved, against what follows from the taught order alone:
          outside the range between the part's start and goal -> 'range', that one part named, put back to
            the 区切り by that one bead the other way
          the next group's bead, its way -> 'short' (the group has more beads) or the next 区切り
          a later group's bead, its way -> 'order', the next group named as the one to come first
          the last finished group's bead, back -> 'short', or the 区切り before
          an earlier group's bead, back -> 'order'
      - `extra` random boards near the step: the board put back has no wrong part, and only the parts
        named wrong were changed"""
    target = st['target']
    ds, dt = P.digits_of(start, n), P.digits_of(target, n)
    grps = P.groups(start, st, n)
    where = {(m[0], m[1]): (gi, m[2]) for gi, (_, ms) in enumerate(grps) for m in ms}
    total = [sum(m[3] for m in ms) for _, ms in grps]
    path = path_boards(start, st, n)
    for i, b in enumerate(path):
        want = 'start' if i == 0 else 'done' if i == len(grps) else 'pause'
        j = P.judge_board(start, target, b, st, n)
        if j['kind'] != want:
            return 'taught board %d (after %d of %d groups): %s, not %s' % (b, i, len(grps), j['kind'], want)
        if want == 'pause' and j['group'][0] != grps[i][0]:
            return 'taught board %d: next is %s, not %s' % (b, j['group'][0], grps[i][0])
        if b == target:
            continue
        for c, part, way, nb in one_bead(b, n):
            s, t = P.part_values(ds[c])[part], P.part_values(dt[c])[part]
            v = P.part_values(P.digits_of(nb, n)[c])[part]
            outside = not (min(s, t) <= v <= max(s, t))
            j = P.judge_board(start, target, nb, st, n)
            if outside:
                w, f = j['wrong'], j['fix']
                if j['kind'] != 'range' or [(x['col'], x['part']) for x in w] != [(c, part)] or f != b:
                    return 'bead %d -> %d (column %d, %s %s): %s, named %s, put back to %s' % (
                        b, nb, c, part, way, j['kind'], w, f)
                back = [m[:3] for _, ms in P.fix_groups(nb, f, n) for m in ms]
                if back != [(c, part, 'out' if way == 'in' else 'in')]:
                    return 'bead %d -> %d: put back by %s' % (b, nb, back)
                continue
            gi, gway = where[(c, part)]
            if way == gway:                                     # forward: a group not finished yet
                if gi == i:
                    want = 'short' if total[gi] > 1 else 'pause' if gi + 1 < len(grps) else 'done'
                else:
                    want = 'order'
            else:                                               # back: a finished group
                if gi == i - 1:
                    want = 'short' if total[gi] > 1 else 'pause' if gi > 0 else 'start'
                else:
                    want = 'order'
            if j['kind'] != want:
                return 'bead %d -> %d (column %d, %s %s; group %d, at 区切り %d): %s, not %s' % (
                    b, nb, c, part, way, gi + 1, i, j['kind'], want)
            if want == 'order' and j['group'][0] != grps[min(gi, i)][0]:
                return 'bead %d -> %d: order, first %s, not %s' % (b, nb, j['group'][0], grps[min(gi, i)][0])
            if want == 'short':
                rest = sum(m[3] for m in j['left'])
                if rest != (total[gi] - 1 if way == gway else 1):
                    return 'bead %d -> %d: short, %d left' % (b, nb, rest)
    rng = rng or random.Random(start * 31 + target)
    cols = sorted({c for c in range(n) if ds[c] != dt[c]} | {rng.randrange(n)})
    for _ in range(extra):
        d = list(ds)
        for c in cols:
            d[c] = rng.randrange(10)
        cur = int(''.join(map(str, d)))
        w, f = P.check_board(start, target, cur, n)
        w2, _ = P.check_board(start, target, f, n)
        named = {(x['col'], x['part']) for x in w}
        changed = {(c, part) for c in range(n) for part in ('heaven', 'earth')
                   if P.part_values(P.digits_of(cur, n)[c])[part] != P.part_values(P.digits_of(f, n)[c])[part]}
        if w2 or changed != named or (not w and f != cur):
            return 'board %d: put back to %d (%s), named %s, changed %s' % (cur, f, w2, named, changed)
    return ''


def all_steps(p, n=N):
    """(start, step) for the steps after the ご破算 of p, each starting where the one before ended."""
    st = P.plan(p, n)
    return [(st[k - 1]['target'], st[k]) for k in range(1, len(st))]


t0 = time.time()
probs4 = [{'a': 3, 'b': 2, 'op': 'add', 'ans': 5}, {'a': 13, 'b': 5, 'op': 'sub', 'ans': 8},
          {'a': 95, 'b': 7, 'op': 'add', 'ans': 102}, {'a': 27, 'b': 82, 'op': 'mul', 'ans': 2214, 'order': 'kakeru'},
          {'a': 736, 'b': 4, 'op': 'div', 'ans': 184, 'rem': 0}, {'a': 102, 'b': 2, 'op': 'div', 'ans': 51, 'rem': 0}]
for mode, d, mul, div in (('add', 1, (2, 1), (2, 1)), ('add', 3, (2, 1), (2, 1)), ('sub', 1, (2, 1), (2, 1)),
                          ('sub', 3, (2, 1), (2, 1)), ('mul', 3, (2, 2), (2, 1)), ('div', 3, (2, 1), (3, 1)),
                          ('div', 3, (2, 1), (3, 2))):
    for seed in range(1, 41):
        probs4 += P.random_problems(3, seed, mode, N, d, mul, div)
bad, steps_n = [], 0
for p in probs4:
    for start, st in all_steps(p):
        steps_n += 1
        why = check_step(start, st)
        if why:
            bad.append(('%d %s %d' % (p['a'], P.OP_SIGN[p['op']], p['b']), st['title'], why))
check(not bad, '%d problems, %d steps: 区切り = 途中, every single bead from a 区切り judged as the taught order says '
      '(range put back / short / order) (%d bad %s)' % (len(probs4), steps_n, len(bad), bad[:3]))

# every 1-digit step x + y / x - y on one column (with its carry), and every number put on an empty board
bad = []
for x in range(10):
    for y in range(1, 10):
        for op in ('add', 'sub'):
            a = 10 + x if op == 'sub' and x - y < 0 else x      # borrow from the column on the left
            tgt = a + y if op == 'add' else a - y
            why = check_step(a, {'kind': op, 'col': N - 1, 'place': 0, 'digit': y, 'target': tgt})
            if why:
                bad.append((a, op, y, why))
for v in list(range(1, 100)) + [123, 4567, 98765, 1234567]:
    why = check_step(0, {'kind': 'set', 'target': v})
    if why:
        bad.append((0, 'set', v, why))
check(not bad, 'every x + y / x − y on one column (with carry / borrow) and putting 1-99 and longer numbers: %d bad %s' % (
    len(bad), bad[:3]))

NAME = (lambda c: P.PLACES[N - 1 - c])


def says(start, target, cur, st):
    """(kind, words) as the coach puts them for a board read with the hands away."""
    j = P.judge_board(start, target, cur, st, N)
    if j['kind'] == 'range':
        return 'range', '%s -> %d' % (P.wrong_text(j['wrong'], NAME), j['fix'])
    if j['kind'] == 'short':
        return 'short', P.left_text(j['left'], NAME)
    if j['kind'] in ('order', 'pause'):
        return j['kind'], '%s %s' % (P.circled(j['group'][0]), P.group_words(j['group'][1], NAME, N))
    return j['kind'], ''


ADD1, ADD83 = {'kind': 'add', 'col': 6, 'target': 5}, {'kind': 'add', 'col': 6, 'target': 11}
SET123, SET7 = {'kind': 'set', 'target': 123}, {'kind': 'set', 'target': 7}
cases = [((3, 5, 4, ADD1), ('range', '一の位の一珠は払います -> 3')),
         ((3, 5, 13, ADD1), ('range', '十の位ではなく，一の位です -> 3')),
         ((3, 5, 18, ADD1), ('range', '十の位は動かしません -> 8')),
         ((3, 5, 9, ADD1), ('range', '一の位の一珠は払います -> 8')),
         ((0, 2, 3, {'kind': 'set', 'target': 2}), ('range', '一の位の一珠を1つ入れすぎました -> 2')),
         ((0, 2, 7, {'kind': 'set', 'target': 2}), ('range', '一の位の五珠は動かしません -> 2')),
         ((13, 8, 23, {'kind': 'sub', 'col': 6, 'target': 8}), ('range', '十の位の一珠は払います -> 13')),
         ((0, 123, 1223, SET123), ('range', '千の位は動かしません、百の位の一珠を1つ入れすぎました -> 123')),
         ((20, 1020, 10020, {'kind': 'add', 'col': 3, 'target': 1020}), ('range', '万の位ではなく，千の位です -> 20')),
         ((0, 123, 2224, SET123), ('range', '千の位は動かしません、百の位の一珠を1つ入れすぎました　ほか 1 か所 -> 123')),
         ((3, 5, 3, ADD1), ('start', '')),
         ((3, 5, 8, ADD1), ('pause', '② 一の位の一珠を3つ払う')),
         ((3, 5, 6, ADD1), ('short', '一の位の一珠をあと1つ払います')),
         ((3, 5, 0, ADD1), ('order', '① 一の位の五珠を入れる')),
         ((8, 11, 6, ADD83), ('pause', '② 一の位の五珠を払う')),
         ((8, 11, 1, ADD83), ('pause', '③ 十の位の一珠を1つ入れる')),
         ((8, 11, 7, ADD83), ('short', '一の位の一珠をあと1つ払います')),
         ((8, 11, 16, ADD83), ('order', '② 一の位の五珠を払う')),
         ((8, 11, 3, ADD83), ('order', '① 一の位の一珠を2つ払う')),
         ((0, 123, 100, SET123), ('pause', '② 十の位の一珠を2つ入れる')),
         ((0, 123, 110, SET123), ('short', '十の位の一珠をあと1つ入れます')),
         ((0, 123, 3, SET123), ('order', '① 百の位の一珠を1つ入れる')),
         ((0, 7, 5, SET7), ('short', '一の位の一珠をあと2つ入れます')),
         ((0, 7, 2, SET7), ('short', '一の位の五珠も入れます')),
         ((0, 7, 1, SET7), ('short', '一の位の五珠と，あと一珠1つを入れます'))]
bad = [(args[:3], says(*args), want) for args, want in cases if says(*args) != want]
check(not bad, 'the judgement and the words for %d examples (3 + 2 with 4, 13, 8, 6, 0; 8 + 3; 123 and 7 put) %s' % (
    len(cases), bad[:2]))
print('      (%.1f s)' % (time.time() - t0))

same = P.problems(5, 42, 'add', 3) == P.problems(5, 42, 'add', 3) and \
    [(q['a'], q['b']) for q in P.problems(5, 42, 'add', 3)] == [(754, 214), (125, 859), (381, 350), (328, 242), (854, 204)]
check(same, '足し算 Seed 42 still gives (754,214) (125,859) (381,350) (328,242) (854,204)')
# ---- 入門モード (v7, 2026-12-03): the lessons #0-#5 (soroban/lessons.py) -----------------------------------
print('== 入門モード: lessons #0-#5')
t0 = time.time()
from soroban import lessons as LS, text as TX  # noqa: E402

want = {0: {'put'}, 1: {'direct'}, 2: {'five'}, 3: {'ten'}}


for no in range(LS.MAX_LESSON + 1):
    bad, kinds, widest, ops, seen = [], set(), (0, ''), set(), set()
    for seed in range(300):
        probs = LS.lesson_problems(no, 6, seed, N)
        if no == 0 and [q['a'] for q in probs] != list(range(1, 10)):
            bad.append((seed, '#0 not 1-9 in order', [q['a'] for q in probs]))
            continue
        if len(probs) != LS.lesson_count(no, 6) or any(not P.sound_problem(q, N) for q in probs):
            bad.append((seed, 'count / not sound'))
            continue
        ks = [LS.kind_of(q, N) for q in probs]
        kinds |= set(ks)
        ops |= {q['op'] for q in probs}
        seen |= {(q['op'], q['a'], q['b']) for q in probs}
        if no in want and set(ks) - want[no]:
            bad.append((seed, ks))
        if no == 4 and (ks[:3] != ['combo'] * 3 or set(ks[3:]) - {'direct', 'five', 'ten'}):
            bad.append((seed, ks))
        if no == 5 and any(len(str(q['a'])) != 2 or len(str(q['b'])) != 2 for q in probs):
            bad.append((seed, 'not 2 桁'))
        for q in probs:
            steps = LS.annotate(P.plan(q, N), N)
            for k, st in enumerate(steps):
                arith = st['kind'] in ('add', 'sub')
                if bool(st['hint']) != arith or st['hint2']:      # ご破算 / 置く: no words; no 2nd line (2026-12-03)
                    bad.append((seed, 'words', st['title'], st['hint']))
                w = max(TX.width(st['hint'], 25), TX.width(st['hint2'], 21))
                widest = max(widest, (w, st['hint'] if TX.width(st['hint'], 25) >= TX.width(st['hint2'], 21) else st['hint2']))
                if not arith:
                    continue
                y, t = st['digit'], st['tech']                    # the rule of the 計算表, as the video shows it
                if t.startswith('5の補数'):
                    rule = '%dは 5をたして %dをひく' % (y, 5 - y) if st['kind'] == 'add' else '%dは %dをたして 5をひく' % (y, 5 - y)
                elif t.startswith('10の補数'):
                    rule = '%dは %dをひいて 10をたす' % (y, 10 - y) if st['kind'] == 'add' else '%dは 10をひいて %dをたす' % (y, 10 - y)
                else:
                    rule = '%dを %s' % (y, 'たす' if st['kind'] == 'add' else 'ひく')
                if st['hint'] != rule:
                    bad.append((seed, 'rule', st['hint'], rule))
    same = LS.lesson_problems(no, 6, 7, N) == LS.lesson_problems(no, 6, 7, N)
    check(not bad and same and widest[0] <= 1240,
          '#%d %s: 300 sets of 6, kinds %s, ops %s, %d different problems; the words on every step, widest %d px of 1240; '
          '%s' % (
              no, LS.lesson(no)['title'], sorted(kinds), sorted(ops), len(seen), widest[0], bad[:2]))
singles = LS._singles(N)
check(len(singles['five']) == 20 and len(singles['combo']) == 20 and
      {'3 + 4', '6 - 2'} <= {'%d %s %d' % (q['a'], '+' if q['op'] == 'add' else '-', q['b']) for q in singles['five']} and
      {'6 + 7', '13 - 6'} <= {'%d %s %d' % (q['a'], '+' if q['op'] == 'add' else '-', q['b']) for q in singles['combo']},
      'the video\'s examples are where they belong: 3 + 4 and 6 - 2 (#2, 5玉), 6 + 7 and 13 - 6 (#4, 5 と 10); '
      '%s' % {k: len(v) for k, v in singles.items()})
put7 = LS.annotate(P.plan({'a': 7, 'b': 0, 'op': 'put', 'ans': 7}, N), N)
check([s['kind'] for s in put7] == ['clear', 'set'] and put7[1]['hint'] == '' and
      P.check_plan({'a': 7, 'b': 0, 'op': 'put', 'ans': 7}, N) == '',
      '#0 7 を置く: ご破算, then 置く (no words: the title and the arrows tell it)')
ex = {}
for q in ({'a': 3, 'b': 4, 'op': 'add', 'ans': 7}, {'a': 6, 'b': 2, 'op': 'sub', 'ans': 4},
          {'a': 8, 'b': 4, 'op': 'add', 'ans': 12}, {'a': 12, 'b': 5, 'op': 'sub', 'ans': 7},
          {'a': 6, 'b': 7, 'op': 'add', 'ans': 13}):
    ex['%d%s%d' % (q['a'], '+' if q['op'] == 'add' else '-', q['b'])] = LS.annotate(P.plan(q, N), N)[-1]['hint']
check(ex == {'3+4': '4は 5をたして 1をひく', '6-2': '2は 3をたして 5をひく', '8+4': '4は 6をひいて 10をたす',
             '12-5': '5は 10をひいて 5をたす', '6+7': '7は 3をひいて 10をたす'},
      'the words of the 計算表: %s' % ex)
print('      (%.1f s)' % (time.time() - t0))

print('ALL OK' if not fails else '%d FAILED' % len(fails))
sys.exit(1 if fails else 0)
