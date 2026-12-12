"""Settings.  config.json holds the parameters of the TouchDesigner components (abacus_detect,
abacus_coach, MediaPipe).  Missing keys take these defaults, so an old or short config.json still works.

Frame counts of TouchDesigner (it ran at 60 frames per second) became seconds here, because this
loop runs at the camera's rate:
  Detect Every N Frames 2      -> every frame
  Hold Pose On Loss 30 (x2)    -> Hold_s 1.0
  Read Every N Frames 10       -> Readevery_s 1/6

珠算システムv5 (2026-12-01): only the settings that change something.  The switches that v4 python　四則演算
had turned off (Focus, Stepbox, Sweepcard, Numbersoncamera, the emoji / photo finger pictures, the
片落とし, the Track mode and the Manual rectangle) are gone with what they switched; what v4 had turned
on is simply how v5 works (Simpletext, Fingermarks, Nailguide, Numbersonbeads, Reddigit, Automargin,
Autoadvance, the CNN reader).  2026-12-05: the CNN-nashi folder reads by the colours of the 0 board
(color_reader); this CNN-ari copy (2026-12-06) reads with the slot CNN again (Cnnmodel).  列CNN (2026-12-10): the
column CNN reads each whole column (Cnnmodel models/column_cnn.onnx); [c] fits the layout with the slot CNN
(Calibmodel).
"""
import copy
import json
import os

from . import path

DEFAULTS = {
    'camera': {
        'Source': 0,                 # camera index, or a video / image file for tests
        'Width': 1280, 'Height': 720, 'Fps': 30,
        'Backend': 'msmf',           # msmf | dshow | any (Windows).  C922 at 1280x720: msmf 30 fps, dshow only 10 (YUY2)
        'Mirror': False,             # the TouchDesigner version flipped MediaPipe's mirrored video back (Flip Horizontally on)
        'Autoswitch': True,          # at the start, a camera number with no picture -> try the next ones (camera.py)
    },
    'hands': {                       # v10: MediaPipe Tasks HandLandmarker, as pythonハンドトラック\\hand.py (soroban\\hands.py)
        'Api': 'tasks',              # tasks (v10) | solutions (v9: mp.solutions.hands, Modelcomplexity)
        'Model': 'models/hand_landmarker.task',
        'Maxhands': 2, 'Modelcomplexity': 1,
        'Detectconf': 0.7, 'Presenceconf': 0.5, 'Trackconf': 0.5,   # v9: 0.2 / - / 0.2
        'Smooth': 3,                 # moving average of this many frames per hand; 1 = none
        'Maxgap': 6,                 # frames a hand may be lost before its history is dropped
        'Resetratio': 1.0,           # a wrist jump of more than this many palms drops the history
    },
    'detect': {                      # abacus_detect
        'Markerdict': 'DICT_4X4_50',
        'Markerids': '0,1,2,3',      # TL, TR, BR, BL as the learner sees them
        'Twomarkers': True,          # 2026-12-10: with 2 markers hidden, place the board from the 2 seen
        'Hold_s': 1.0,               # keep the last pose this long when the markers are lost
        'Marginleft': 0.0, 'Margintop': 0.0, 'Marginbottom': 0.0,
        'Marginright': 0.183,        # the ones-side margin; the coach sets it from Columns (1.28 columns)
        'Minpoints': 1,              # landmarks in the ROI that count as a hand on the board
        'Readevery_s': 1.0 / 6.0,
        'Cnnmodel': 'models/column_cnn.onnx',   # 列CNN (2026-12-10): the column CNN reads the board (slot_cnn.onnx: per slot)
        'Calibmodel': 'models/slot_cnn.onnx',   # 列CNN: [c] fits the layout with the slot CNN ('' = Cnnmodel)
        'Readergeometry': 'models/board_geometry.json',
    },
    'coach': {                       # abacus_coach
        'Columns': 7,
        'Problems': 3, 'Seed': 1, 'Operation': 'add', 'Operanddigits': 1,
        'Randomproblems': True,      # true: a new set of problems at each start (key s); false: the Seed's set
        # 四則演算: Operation add / sub / mix / mul / div / all; the digits of a かけ算 (かけられる数,
        # かける数) and a わり算 (わられる数, わる数); Remainder: a わり算 may leave a remainder
        'Muldigits_a': 2, 'Muldigits_b': 2, 'Divdigits_a': 2, 'Divdigits_b': 1, 'Remainder': False,
        'Mulorder': 'kakeru',        # 両落とし: かける数の数字ごと (27x82: 2x8, 7x8, 2x2, 7x2); kakerareru: 2x8, 2x2, 7x8, 7x2
        'Learnerview': False,        # the camera picture turned 180 degrees (camera on the far side of the abacus)
        'Guard': True, 'Guardlive': True,
        'Wrongcoach': True,
        'Completemode': 'board',     # v6: board = hands away from the whole board (the paper); column = also when
                                     # the hand has left the step's columns (列ごとの離脱)
        'Columnreleasems': 300.0,    # v6: how long those columns must be free (ms)
        'Halfholdms': 500.0,         # 列の右半分 (Completemode halfright): fingertips right of the middle this long
        'Halfline': 0.5,             # 列の右半分: the line in the column (0 left edge, 0.5 middle, 1 right edge)
        'Halfleft': True,            # 列の右半分: fingertips moved onto a column on the left also pass it
        'Halftips': [4, 8],          # 列の右半分: MediaPipe points that operate the beads (4 thumb tip, 8 index tip)
        'Columnpad': 0.35,           # v6: a hand this near (column widths) still covers a column          # 2026-12-02: false = 間違いを画面で指摘しない (judged and logged only)
        'Tejunmode': 'visual',
        'Introcolumns': 4,           # 2026-12-05: 入門 draws only the right 4 columns (more when needed); 0 = all
        # v10 (2026-12-10): 親指・人差し指の判定 in 2D (soroban/finger_check.py): show | log | off, and its distances
        'Fingercheck': 'show',
        'Fingerreach': 0.6,          # a fingertip this near (column widths) to where a finger pushes the beads counts
        'Fingermargin': 0.1,         # ... when it is nearer than the other fingertip by this much (column widths)
        'Fingervotes': 2,            # fewer frames than this: unknown (not shown)
        'Outdir': '',                # '' = coach/ next to main.py
    },
    'window': {
        'Title': 'Abacus AR coach v5 (Python, 4 operations)',
        'Scale': 1.0,                # window size = 1280 x 720 times this
        'Fullscreen': False,
    },
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        elif not str(k).startswith('_'):
            out[k] = v
    return out


def load(file=None):
    """The settings: DEFAULTS overlaid with config.json (keys starting with '_' are comments)."""
    file = file or path('config.json')
    data = {}
    if os.path.exists(file):
        with open(file, encoding='utf-8-sig') as f:
            data = json.load(f)
    cfg = _merge(DEFAULTS, data)
    cfg['_file'] = file
    return cfg


def _json_value(value):
    """value as config.json writes it: true / false, 500, 0.183, "text"."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        s = ('%.4f' % value).rstrip('0')
        return s + '0' if s.endswith('.') else s
    return json.dumps(value, ensure_ascii=False)


def save_value(file, section, key, value):
    """Write one value into config.json, for the next start (e.g. camera.Source after [v]).  Only that value
    is replaced (the key is found by its name, which is unique in the file); comments ("_" keys), order and
    the BOM stay.  A key the file does not have yet is added to its section.  -> True when written."""
    import re
    if not file or not os.path.exists(file):
        return False
    try:
        with open(file, 'rb') as f:
            raw = f.read()
        bom = raw.startswith(b'\xef\xbb\xbf')
        text = raw.decode('utf-8-sig')
        pat = r'("%s"\s*:\s*)(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|"(?:[^"\\]|\\.)*")' % re.escape(key)
        new, hits = re.subn(pat, lambda m: m.group(1) + _json_value(value), text, count=1)
        if hits == 0:
            data = json.loads(text)
            data.setdefault(section, {})[key] = value
            new = json.dumps(data, ensure_ascii=False, indent=2) + '\n'
        with open(file, 'wb') as f:
            f.write((b'\xef\xbb\xbf' if bom else b'') + new.encode('utf-8'))
        return True
    except Exception as e:
        print('[soroban] could not save %s.%s to %s: %s' % (section, key, file, e))
        return False
