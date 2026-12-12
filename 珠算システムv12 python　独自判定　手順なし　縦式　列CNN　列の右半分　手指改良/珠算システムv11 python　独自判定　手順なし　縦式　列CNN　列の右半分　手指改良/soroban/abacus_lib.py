"""
abacus_lib  -  AbaCaaS-mini / operation-completion detection helpers.

Coordinate conventions used everywhere in this component:

  image space : normalised 0..1, origin TOP-LEFT, y pointing DOWN
                (same as MediaPipe landmarks and OpenCV)
  board space : normalised 0..1 over the value-reading area (orange frame
                in Fig.4 of the paper), origin TOP-LEFT of that area.

Copied from 珠算システムv4 python　四則演算.  珠算システムv5 keeps only what the AR markers need: the
marker-free Track mode, the Manual rectangle, the board offset / scale and the test picture are left
out (they were switched off in v4).
"""

import numpy as np
import cv2

_DICTS = {}


def aruco_dict(name):
    """cv2 aruco dictionary by its DICT_* name, cached."""
    d = _DICTS.get(name)
    if d is None:
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
        _DICTS[name] = d
    return d


def _detector(name):
    key = '__det__' + name
    d = _DICTS.get(key)
    if d is None:
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        d = cv2.aruco.ArucoDetector(aruco_dict(name), params)
        _DICTS[key] = d
    return d


def detect_markers(gray, dict_name):
    """-> {id: 4x2 corner array in pixels}, clockwise from the marker's top-left."""
    if gray is None:
        return {}
    corners, ids, _ = _detector(dict_name).detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}


def board_quad(found, want_ids, h, w, min_area=0.004):
    """
    Board quad (TL, TR, BR, BL as the learner sees it) in normalised image coords,
    from the configured markers.

    Each marker contributes its corner farthest from the board centre, so a marker
    stuck on at the wrong angle still yields the right outer corner.  With one of
    the four hidden (a finger on the rim, or too blurred to read) the missing corner
    is completed as a parallelogram from the other three.  Fewer than three -> None,
    and the caller keeps the previous pose.

    A cluttered real scene throws up the odd stray "marker"; accepting one as a
    board made a phantom ROI.  To be believed a quad must carry the right IDs,
    be convex, and be board-sized.
    """
    if len(want_ids) != 4:
        return None
    seen = [k for k in range(4) if want_ids[k] in found]
    if len(seen) < 3:
        return None
    missing = [k for k in range(4) if k not in seen]
    centres = {k: found[want_ids[k]].mean(axis=0) for k in seen}
    for m in missing:
        centres[m] = centres[(m - 1) % 4] + centres[(m + 1) % 4] - centres[(m + 2) % 4]
    mid = np.mean([centres[k] for k in range(4)], axis=0)
    outer = {}
    for k in seen:
        cs = found[want_ids[k]]
        outer[k] = cs[int(np.argmax(np.linalg.norm(cs - mid, axis=1)))]
    for m in missing:
        outer[m] = outer[(m - 1) % 4] + outer[(m + 1) % 4] - outer[(m + 2) % 4]
    quad = np.array([outer[k] for k in range(4)], dtype=np.float64) * np.array([1.0 / w, 1.0 / h])
    q32 = quad.astype(np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(q32) or cv2.contourArea(q32) < min_area:
        return None
    return quad


def quad_from_two(found, want_ids, ref_quad, ref_centres, h, w, min_area=0.004, scale=(0.8, 1.25), turn_deg=25.0):
    """
    2 markers (2026-12-10): with two of the four hidden (the right hand often covers both right-hand
    markers), place the board from the two still seen.  ref_quad / ref_centres: the board quad
    (normalised) and the marker centres (pixels) the last time three or four markers were seen.  The two
    markers' move since then (shift, turn, size: a similarity) is applied to that quad - a soroban on a desk
    does not tilt, so two points are enough.  A move bigger than scale / turn_deg is not believed.
    -> quad (normalised) or None.
    """
    import cmath
    import math
    if ref_quad is None or not ref_centres or len(want_ids) != 4:
        return None
    ids = [i for i in want_ids if i in found and i in ref_centres]
    if len(ids) < 2:
        return None
    pairs = [(a, b) for k, a in enumerate(ids) for b in ids[k + 1:]]
    a, b = max(pairs, key=lambda p: float(np.linalg.norm(np.asarray(ref_centres[p[0]]) - np.asarray(ref_centres[p[1]]))))
    s0, s1 = np.asarray(ref_centres[a], dtype=np.float64), np.asarray(ref_centres[b], dtype=np.float64)
    d0, d1 = found[a].mean(axis=0).astype(np.float64), found[b].mean(axis=0).astype(np.float64)
    zs = complex(*(s1 - s0))
    if abs(zs) < 1e-6:
        return None
    z = complex(*(d1 - d0)) / zs
    if not (scale[0] <= abs(z) <= scale[1]) or abs(math.degrees(cmath.phase(z))) > turn_deg:
        return None
    pts = np.asarray(ref_quad, dtype=np.float64) * np.array([w, h])
    out = []
    for p in pts:
        q = z * complex(*(p - s0))
        out.append(d0 + np.array([q.real, q.imag]))
    quad = np.array(out) / np.array([w, h])
    q32 = quad.astype(np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(q32) or cv2.contourArea(q32) < min_area:
        return None
    return quad


def homography_board_to_image(quad):
    """3x3 mapping board unit square -> normalised image coords."""
    if quad is None:
        return None
    src = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    try:
        return cv2.getPerspectiveTransform(src, quad.astype(np.float32)).astype(np.float64)
    except cv2.error:
        return None


def invert(H):
    if H is None:
        return None
    try:
        return np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None


def transform(H, pts):
    """Apply a homography to an (N,2) array."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    hom = np.hstack([pts, np.ones((len(pts), 1))])
    out = hom.dot(H.T)
    wv = out[:, 2:3]
    wv[np.abs(wv) < 1e-12] = 1e-12
    return out[:, :2] / wv


def roi_rect_board(ml, mr, mt, mb):
    """
    The completion-detection ROI in board units (Sec.4.1).

    The board is the value-reading area; the paper adds 0.18W of slack on the
    right so that fingers working the ones digit stay inside.
    """
    return (-ml, -mt, 1.0 + mr, 1.0 + mb)      # u0, v0, u1, v1


def roi_quad(H_b2i, rect):
    u0, v0, u1, v1 = rect
    corners = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=np.float64)
    return transform(H_b2i, corners)


def points_in_roi(H_i2b, pts, rect):
    """Count landmarks whose board-space position falls inside the ROI."""
    if H_i2b is None or len(pts) == 0:
        return 0, np.zeros((0, 2))
    b = transform(H_i2b, pts)
    u0, v0, u1, v1 = rect
    m = (b[:, 0] >= u0) & (b[:, 0] <= u1) & (b[:, 1] >= v0) & (b[:, 1] <= v1)
    return int(m.sum()), b


# MediaPipe hand topology, used for the skeleton overlay of the detector window (key d).
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)
