"""珠算システムv5 (Python版・四則演算) - the AR abacus coach of 珠算システムv3, without TouchDesigner.

Modules
  config        settings (config.json; the parameters of the TouchDesigner components)
  camera        the webcam, read on its own thread
  hands         MediaPipe Hands -> 21 landmarks per hand (normalised, y down)
  abacus_lib    board geometry: AR markers, homography, ROI
  bead_reader   rule-based board reader (colour), kept as the CNN's cross-check and fallback
  color_reader  only its layout helper (geometry_for) is used here: the CNN-ari copy reads with the CNN
  slot_reader   CNN board reader (列CNN: models/column_cnn.onnx, a whole column -> 0-9; or slot_cnn.onnx, per
                slot) and layout calibration ([c], with the slot CNN)
  detector      board finding + operation-completion detection + board reading
  coach_plan    the coaching plan (pure functions): steps, moves, the guard, the check of wrong moves (v5)
  coach         the coaching session: steps, guard, ちがう珠の動き (v5), log, texts for the screen
  fingers       finger marks and their legend (assets/finger_draw_*.png)
  finger_check  v10: 親指・人差し指の判定 in 2D (which fingertip pushed each move's beads)
  render        the 1280 x 720 screen (drawn abacus, camera + AR, texts, stamp)
  text          Japanese text with Pillow (Meiryo), cached
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def path(*parts):
    """A path relative to the folder of the Python version (where main.py is)."""
    p = os.path.join(*parts)
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(ROOT, p))
