"""親指・人差し指の判定 (v10 手指改良, 2026-12-10; the user: 「親指と人差し指の判定を2Dで足して」).

Which finger moved the beads of each move, from the 2D hand landmarks only (MediaPipe's image x, y; no
depth).  The thumb tip (landmark 4) and the index fingertip (8) are put on the board with the homography of
the AR markers (board pixels: 120 a column x 480, as the reader sees the board, heaven at the top), and
every frame each move of the step that is not done yet asks which of the two tips is nearer the place
where a finger must be to push its beads:

  push path   along the rod, from half a slot before the edge the finger touches to the middle of the
              beads' way.  The edge is on the side the beads are pushed from:
                earth in   (一珠を入れる, up to the beam)      the lower edge of the moving 一珠
                earth out  (一珠を払う, down from the beam)    their upper edge
                heaven in  (五珠を入れる, down to the beam)     the upper edge of the 五珠
                heaven out (五珠を払う, up from the beam)      its lower edge
              A finger only hovering over the beads (2D cannot see how high it is) is on the other side of
              them, or over their middle; the pushing finger is on this path.
  a vote      the hand with a tip nearest the path; its thumb tip or index tip, whichever is nearer by
              Fingermargin column widths or more, when that tip is within Fingerreach column widths
  judged      once, when the coach believes the move done (the part of that column shows its goal):
              more thumb votes -> 親指, more index votes -> 人差し指; fewer than Fingervotes, or a tie -> unknown

The finger to use is coach_plan.FINGER: 一珠を入れる with the thumb, everything else with the index finger.
Not judged (2D): the index finger's pad or nail (五珠を払う is taught with the nail), and the ご破算.
The coach (coach.py _finger_track) shows the result under the title and frames the finger legend's line
(config coach.Fingercheck show), and writes log.csv rows 'finger' and fingers.csv (every frame's tips and
distances, for tuning Fingerreach / Fingermargin from real recordings).
"""
import numpy as np

from . import color_reader
from . import fingers as fingers_mod
from .coach_plan import FINGER, PART_NAME, move_slots, part_values

THUMB_TIP, INDEX_TIP = 4, 8
NAME = {'thumb': '親指', 'index': '人差し指'}
EXPECT = {k: 'thumb' if v == '親指' else 'index' for k, v in FINGER.items()}
REACH = 0.6                      # a tip counts when it is this near the push path (column widths)
MARGIN = 0.1                     # ... and nearer than the other tip by this much (column widths)
MIN_VOTES = 2                    # fewer frames with a vote: unknown
APPROACH = 0.5                   # the path begins this many slots before the edge the finger touches
SHOW_S = 3.0                     # the result stays on the screen this long
MODES = ('show', 'log', 'off')
CSV_HEADER = ['time', 'q', 'step', 'move', 'expected', 'hand', 'thumb_x', 'thumb_y', 'index_x', 'index_y',
              'd_thumb', 'd_index', 'vote']
LOG_NEAR = 2.0                   # fingers.csv: rows for moves with a tip within this many Fingerreach


def layout(det, rd, n):
    """The board's columns and slots in board pixels: (xs, pitch, slots, (top, bottom)).  slots[0], [1]: the
    五珠 (top, at the beam), slots[2..6]: the 一珠 (at the beam .. bottom), each (y0, y1).  From the latest
    reading when it has the layout, else the calibrated one ([c]) - as the AR layer draws (render.py)."""
    xs, pitch, rows = rd.get('xs'), rd.get('pitch'), rd.get('rows')
    if xs is None or pitch is None or rows is None or len(xs) != n:
        lay = color_reader.geometry_for(n, det.geometry_path())
        xs, pitch, rows = lay['xs'], lay['pitch'], lay['rows']
    top, bt, bb, bot = [float(v) for v in rows]
    hv = np.linspace(top, bt, 3)
    ea = np.linspace(bb, bot, 6)
    slots = [(hv[0], hv[1]), (hv[1], hv[2])] + [(ea[j], ea[j + 1]) for j in range(5)]
    return [float(x) for x in xs], float(pitch), slots, (top, bot)


def push_path(x, slots, d0, part, direction, count):
    """Where the pushing finger is for one move in a column showing d0: two board points (a, b)."""
    now, to = move_slots(d0, part, direction, count)
    up = to[0] < now[0]                          # the beads go up: pushed from below, at their lower edge
    if up:
        edge0, edge1 = slots[now[-1]][1], slots[to[-1]][1]
    else:
        edge0, edge1 = slots[now[0]][0], slots[to[0]][0]
    s = slots[now[0]][1] - slots[now[0]][0]
    back = 1.0 if up else -1.0                   # the side the finger comes from
    return np.array([x, edge0 + back * APPROACH * s]), np.array([x, (edge0 + edge1) / 2.0])


def seg_dist(p, a, b):
    """The distance from point p to the segment ab."""
    p, a, b = (np.asarray(v, dtype=np.float64) for v in (p, a, b))
    ab = b - a
    ll = float(ab.dot(ab))
    t = 0.0 if ll < 1e-12 else float(np.clip((p - a).dot(ab) / ll, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def goal_of(d0, part, direction, count):
    """The value of the part (part_values) once the move is done."""
    v = part_values(d0)[part]
    if part == 'heaven':
        return 1 if direction == 'in' else 0
    return v + count if direction == 'in' else v - count


def move_label(m):
    """'6 earth in 2': column, part, way, beads (fingers.csv)."""
    return '%d %s %s %d' % tuple(m)


def legend_row(part, direction):
    """The line of the finger legend (fingers.LEGEND) for the move: 0 thumb, 1 index pad, 2 index nail."""
    names = [name for name, _ in fingers_mod.LEGEND]
    return names.index(fingers_mod.KEY[(part, direction)])


def note_text(res):
    """The words on the screen: '◎ 親指で一珠を入れました', '△ 一珠を入れるのは親指です（いまは人差し指）'."""
    _, part, d, _ = res['move']
    what = PART_NAME[part]
    if res['verdict'] == 'ok':
        return '◎ %sで%sを%s' % (NAME[res['used']], what, '入れました' if d == 'in' else '払いました')
    nail = '（爪の方）' if (part, d) == ('heaven', 'out') else ''
    return '△ %sを%sのは%s%sです（いまは%s）' % (what, '入れる' if d == 'in' else '払う', NAME[res['expected']], nail,
                                         NAME[res['used']])


class FingerCheck:
    """The votes of one step's moves (see the module's text)."""

    def __init__(self, reach=REACH, margin=MARGIN, min_votes=MIN_VOTES):
        self.reach, self.margin, self.min_votes = float(reach), float(margin), int(min_votes)
        self.key = None
        self.moves = []
        self.seen = None                         # the hands list last observed (one vote per camera frame)

    def begin(self, key, moves, d0):
        """A new step (key) with its planned moves [(col, part, way, count)] from the board digits d0.  Votes
        of moves not judged yet carry over (several steps done in one go keep what was seen)."""
        old = {m['key']: m for m in self.moves if not m['judged']}
        self.key = key
        self.moves = []
        for mv in moves:
            c, part, d, cnt = mv
            k = (c, part, d)
            m = {'key': k, 'move': (c, part, d, cnt), 'd0': int(d0[c]), 'goal': goal_of(int(d0[c]), part, d, cnt),
                 'votes': {'thumb': 0, 'index': 0}, 'judged': False}
            if k in old:
                m['votes'] = dict(old[k]['votes'])
            self.moves.append(m)

    def pending(self):
        return [m for m in self.moves if not m['judged']]

    def paths(self, xs, slots):
        """{move key: (a, b)} of the moves not judged yet."""
        out = {}
        for m in self.pending():
            c, part, d, cnt = m['move']
            if 0 <= c < len(xs):
                out[m['key']] = push_path(xs[c], slots, m['d0'], part, d, cnt)
        return out

    def observe(self, tips, xs, pitch, slots):
        """One camera frame.  tips: per hand (thumb tip, index tip) in board pixels.  -> what was seen, per
        move not judged yet: {'move', 'hand', 'thumb', 'index', 'd_thumb', 'd_index', 'vote'} (distances
        in column widths)."""
        out = []
        if not tips or pitch <= 0:
            return out
        paths = self.paths(xs, slots)
        for m in self.pending():
            if m['key'] not in paths:
                continue
            a, b = paths[m['key']]
            best = None
            for h, (t, i) in enumerate(tips):
                dt, di = seg_dist(t, a, b) / pitch, seg_dist(i, a, b) / pitch
                if best is None or min(dt, di) < min(best[1], best[2]):
                    best = (h, dt, di)
            h, dt, di = best
            vote = ''
            if min(dt, di) <= self.reach:
                if dt + self.margin <= di:
                    vote = 'thumb'
                elif di + self.margin <= dt:
                    vote = 'index'
            if vote:
                m['votes'][vote] += 1
            out.append({'move': m['move'], 'hand': h, 'thumb': tips[h][0], 'index': tips[h][1],
                        'd_thumb': dt, 'd_index': di, 'vote': vote})
        return out

    def judge(self, cur_d):
        """The moves that the board cur_d (digits) shows done and were not judged yet:
        [{'move', 'expected', 'used' (None = unknown), 'votes', 'verdict': 'ok' | 'ng' | 'unknown'}]."""
        res = []
        for m in self.moves:
            if m['judged']:
                continue
            c, part, d, cnt = m['move']
            if not 0 <= c < len(cur_d) or part_values(cur_d[c])[part] != m['goal']:
                continue
            m['judged'] = True
            v = m['votes']
            exp = EXPECT[(part, d)]
            used = None
            if v['thumb'] + v['index'] >= self.min_votes and v['thumb'] != v['index']:
                used = 'thumb' if v['thumb'] > v['index'] else 'index'
            verdict = 'unknown' if used is None else 'ok' if used == exp else 'ng'
            res.append({'move': m['move'], 'expected': exp, 'used': used, 'votes': dict(v), 'verdict': verdict})
        return res
