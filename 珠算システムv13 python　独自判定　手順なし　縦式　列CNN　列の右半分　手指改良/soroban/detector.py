"""The board (AR markers), the hands on it, and the board reading.
Ported from 珠算システムv3's abacus_detect: board_detect (DAT board_detect_callbacks),
abacus_lib.read_board / log_event and the overlay.

珠算システムv8 独自判定 (2026-12-03): the operation-completion detection of the prior study (Yoshimura &
Matsuda, IPSJ 2026, Sec.4: hand in the ROI -> OPERATING, gone -> CANDIDATE, CANDIDATE held for
Completems -> COMPLETE, read the board) is taken out.  The coach never used its COMPLETE (its step
judgement is the user's own: the guard of the flowchart and 列ごとの離脱, coach.py); here it only read
the board once more and wrote COMPLETE rows.  What is left:

  board  : the four AR markers -> board quad -> homography -> ROI (with 0.18W on the ones side)
  hands  : how many hand landmarks are inside the ROI (pose['inside']; the guard's question
           「手がROIの中にある？」) and whether that makes a hand on the board (Minpoints)
  reading: the board rectified to 120 px per digit x 480, read by the slot CNN (models/slot_cnn.onnx;
           the CNN-ari copy, 2026-12-06 - bead_reader as the cross-check, and the fallback when the CNN
           fails), every Readevery_s while no hand is over the board (the coach reads for itself under a
           hand: coach._own_reading).

珠算システムv5 (2026-12-01): only the AR markers find the board (v4's Boardmode was aruco; the Track mode,
the Manual rectangle and the board offset / scale are left out), and the overlay of the detector window
(key d) always shows the ROI, the hand landmarks and the HUD.
"""
import csv
import os
import time

import cv2
import numpy as np

from . import abacus_lib as L
from . import bead_reader, slot_reader

EVENT_ROWS = 300                 # the TouchDesigner event_log kept 300 rows; here every row also goes to events.csv


class Detector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.d = cfg['detect']
        self.digits = max(1, int(cfg['coach']['Columns']))
        self.pose = {}
        self.state = self._blank()
        self.events = []                         # [time, event, detail, ms, frame]
        self.event_file = None                   # coach.py points this at the session folder
        self.frame_no = 0
        self.reader_error = None
        self.last_read = 0.0
        self.gray = None
        self.frame = None

    # ---- settings -------------------------------------------------------------------------------
    def ids(self):
        try:
            v = [int(x) for x in str(self.d['Markerids']).replace(' ', '').split(',') if x != '']
        except ValueError:
            v = []
        return (v + [0, 1, 2, 3])[:4]

    def model_paths(self):
        return slot_reader.abspath(self.d['Cnnmodel']), slot_reader.abspath(self.d['Readergeometry'])

    def calib_model_path(self):
        """列CNN (2026-12-10): the CNN [c] fits the layout with (Calibmodel: the slot CNN, as the column CNN does not
        look at the deck rows); Cnnmodel when it is empty."""
        return slot_reader.abspath(self.d.get('Calibmodel') or self.d['Cnnmodel'])

    def geometry_path(self):
        """models/board_geometry.json: the layout; [c] writes board_geometry_<n>.json beside it, with the
        colours of the 0 board (no CNN since 2026-12-05)."""
        return slot_reader.abspath(self.d['Readergeometry'])

    @staticmethod
    def _blank():
        """hands_on: a hand on the board now; board_ok: the board found (both for the log and the HUD)."""
        return {'hands_on': None, 'board_ok': None}

    def reset(self):
        self.state = self._blank()
        self.pose = {}

    # ---- the event log (TouchDesigner: event_log DAT) --------------------------------------------
    def log_event(self, event, detail='', ms=''):
        stamp = time.strftime('%H:%M:%S') + '.%03d' % int((time.time() % 1.0) * 1000)
        row = [stamp, event, detail, ms, self.frame_no]
        self.events.append(row)
        del self.events[:-EVENT_ROWS]
        if self.event_file:
            new = not os.path.exists(self.event_file)
            try:
                with open(self.event_file, 'a', encoding='utf-8-sig' if new else 'utf-8', newline='') as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(['time', 'event', 'detail', 'ms', 'frame'])
                    w.writerow(row)
            except OSError:
                pass

    # ---- one frame --------------------------------------------------------------------------------
    def process(self, frame, hands):
        """frame: BGR uint8 (1280x720), hands: list of (21,2) landmarks.  Updates self.pose / self.state."""
        self.frame_no += 1
        self.frame = frame
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.pose['hands'] = hands
        self._board()
        self._hands_on_board(hands)

    def _board(self):
        """board_detect_callbacks.onCook (the AR markers, on the full-size picture)"""
        pose = self.pose
        now = time.monotonic()
        found = L.detect_markers(self.gray, self.d['Markerdict'])
        pose['nmarkers'] = len(found)
        pose['nwanted'] = sum(1 for i in self.ids() if i in found)     # the coach's guard asks this
        h, w = self.gray.shape[:2]
        quad = L.board_quad(found, self.ids(), h, w)
        how = ''
        if quad is not None:
            how = 'markers'
            pose['ref_quad'] = np.array(quad, dtype=np.float64)          # 2 markers: where the board was
            pose['ref_centres'] = {i: found[i].mean(axis=0) for i in self.ids() if i in found}
        elif self.d.get('Twomarkers', True):             # 2026-12-10: two hidden - place it from the two seen
            quad = L.quad_from_two(found, self.ids(), pose.get('ref_quad'), pose.get('ref_centres'), h, w)
            how = 'two markers' if quad is not None else ''
        pose['quad_from'] = how
        if quad is not None:
            pose['raw'] = pose['quad'] = quad
            pose['seen_at'] = now
        quad = pose.get('quad')
        valid = quad is not None and now - pose.get('seen_at', -1e9) <= float(self.d['Hold_s'])
        pose['valid'] = valid
        rect = L.roi_rect_board(self.d['Marginleft'], self.d['Marginright'], self.d['Margintop'], self.d['Marginbottom'])
        pose['rect'] = rect
        if valid:
            H = L.homography_board_to_image(quad)
            pose['H_b2i'] = H
            pose['H_i2b'] = L.invert(H)
            pose['roi'] = L.roi_quad(H, rect) if H is not None else None
        else:
            pose['H_b2i'] = pose['H_i2b'] = pose['roi'] = None

        # periodic reading for the display / the coach, only while no hand is over the board
        if (valid and pose.get('H_b2i') is not None
                and time.time() - self.last_read >= float(self.d['Readevery_s'])
                and int(pose.get('inside', 0)) == 0):
            self.last_read = time.time()
            try:
                res = self.read_board()
            except Exception as e:
                res = None
                print('[abacus] read_board failed: %s' % e)
            if res is not None:
                res.pop('board', None)
                pose['reading'] = res

    def _hands_on_board(self, hands):
        """The hand landmarks inside the ROI (pose['inside']) and whether they make a hand on the board.
        No timer and no 操作完了 here (v8): the coach decides when a step is done.  The log gets a row
        when a hand comes onto the board or leaves it, and when the board is found / lost."""
        pose, S = self.pose, self.state
        H_i2b = pose.get('H_i2b')
        rect = pose.get('rect', (0.0, 0.0, 1.0, 1.0))
        board_ok = H_i2b is not None
        inside = 0
        for pts in hands:
            n, _ = L.points_in_roi(H_i2b, pts, rect)
            inside += n
        pose['inside'] = inside
        hands_on = board_ok and inside >= int(self.d['Minpoints'])
        pose['hands_on'] = hands_on
        if board_ok != S.get('board_ok'):
            if S.get('board_ok') is not None:
                self.log_event('board', 'found' if board_ok else 'LOST')
            S['board_ok'] = board_ok
        if board_ok and hands_on != S.get('hands_on'):
            if S.get('hands_on') is not None:
                self.log_event('hands', 'on the board' if hands_on else 'away')
            S['hands_on'] = hands_on

    # ---- reading the board (abacus_lib.read_board) ------------------------------------------------
    def read_board(self):
        """The bead values: board rectified to 120 px per digit x 480 from the current colour frame, read
        by the slot CNN (the rule-based value as the cross-check, and as the fallback).  -> dict or None."""
        H = self.pose.get('H_b2i')
        if H is None or self.frame is None:
            return None
        h, w = self.frame.shape[:2]
        n = self.digits
        ow, oh = 120 * n, 480
        B = np.array([[1.0 / ow, 0.0, 0.0], [0.0, 1.0 / oh, 0.0], [0.0, 0.0, 1.0]])   # out px -> board units
        M = np.diag([w, h, 1.0]) @ H @ B                                             # out px -> image px
        board = cv2.warpPerspective(self.frame, M, (ow, oh), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        res = bead_reader.read(board, n)
        res['reader'] = 'rule'
        try:
            res = slot_reader.read(board, n, res, *self.model_paths())
            msg = None
        except Exception as e:
            res['reader'] = 'rule (CNN failed)'
            msg = 'CNN failed, rule-based value used: ' + str(e)[:160]
        if self.reader_error != msg:
            self.reader_error = msg
            if msg:
                self.log_event('reader', msg)
        res['time'] = time.time()
        res['board'] = board
        return res

    # ---- the overlay of abacus_detect (Fig.4): for the detector window ------------------------------
    def draw_overlay(self, img):
        """The red ROI, the orange reading area, the landmarks and the HUD over a copy of the frame (BGR)."""
        out = img.copy()
        h, w = out.shape[:2]
        pose = self.pose

        def px(pts):
            return np.round(np.asarray(pts, dtype=np.float64) * np.array([w, h])).astype(np.int32)
        roi, quad = pose.get('roi'), pose.get('quad')
        board_ok = pose.get('H_i2b') is not None
        if roi is not None:
            cv2.polylines(out, [px(roi)], True, (64, 64, 255), 3, cv2.LINE_AA)
        if quad is not None and board_ok:
            cv2.polylines(out, [px(quad)], True, (40, 162, 255), 3, cv2.LINE_AA)
        H_i2b, rect = pose.get('H_i2b'), pose.get('rect', (0.0, 0.0, 1.0, 1.0))
        for pts in pose.get('hands', []):
            p = px(pts)
            for a, b in L.HAND_CONNECTIONS:
                cv2.line(out, tuple(p[a]), tuple(p[b]), (255, 200, 120), 2, cv2.LINE_AA)
            if H_i2b is not None:
                bp = L.transform(H_i2b, pts)
                u0, v0, u1, v1 = rect
                hit = (bp[:, 0] >= u0) & (bp[:, 0] <= u1) & (bp[:, 1] >= v0) & (bp[:, 1] <= v1)
            else:
                hit = np.zeros(len(p), dtype=bool)
            for i, xy in enumerate(p):
                cv2.circle(out, tuple(xy), 5 if hit[i] else 4, (150, 255, 86) if hit[i] else (236, 236, 236), -1,
                           cv2.LINE_AA)
            for i, col in ((4, (0, 140, 255)), (8, (255, 150, 40))):     # v10: the thumb tip (orange), the index tip (blue)
                if i < len(p):
                    cv2.circle(out, tuple(p[i]), 9, col, 3, cv2.LINE_AA)
        fp = pose.get('finger_paths')                    # v10: where the pushing finger must be, per move to do
        H_b2i_ = pose.get('H_b2i')
        if fp and H_b2i_ is not None:
            size = np.array([120.0 * self.digits, 480.0])
            for a, b in fp:
                q = px(L.transform(H_b2i_, np.array([a, b]) / size))
                cv2.line(out, tuple(q[0]), tuple(q[1]), (0, 230, 255), 4, cv2.LINE_AA)
        cv = pose.get('col_view')
        H_b2i = pose.get('H_b2i')
        if cv and H_b2i is not None:                     # v6: the columns - red: a hand over it, yellow: this
            n = cv['n']                                  # step's column, green: left (free) for long enough
            rd = pose.get('reading') or {}
            xs, pitch = rd.get('xs'), rd.get('pitch')
            if xs is None or pitch is None or len(xs) != n:
                xs, pitch = [60.0 + 120.0 * c for c in range(n)], 120.0
            layer = out.copy()
            for c in range(n):
                u0, u1 = (xs[c] - 0.5 * pitch) / (120.0 * n), (xs[c] + 0.5 * pitch) / (120.0 * n)
                q = px(L.transform(H_b2i, [[u0, 0.0], [u1, 0.0], [u1, 1.0], [u0, 1.0]]))
                if c in cv['covered']:
                    cv2.fillConvexPoly(layer, q, (60, 60, 230))
                elif c in cv['free']:
                    cv2.fillConvexPoly(layer, q, (90, 220, 90))
                if c in cv['coached']:
                    cv2.polylines(out, [q], True, (40, 214, 255), 3, cv2.LINE_AA)
                    if cv.get('mode') == 'halfright':   # 列の右半分: the line the fingertips must pass
                        um = (xs[c] + (float(cv.get('line', 0.5)) - 0.5) * pitch) / (120.0 * n)
                        m = px(L.transform(H_b2i, [[um, 0.0], [um, 1.0]]))
                        cv2.line(out, tuple(m[0]), tuple(m[1]), (255, 80, 255), 2, cv2.LINE_AA)
            cv2.addWeighted(layer, 0.35, out, 0.65, 0, out)
            cv2.putText(out, 'step done by: %s  covered %s  step cols %s  left %s' % (
                {'column': 'guard + column', 'columnonly': 'column only',
                 'halfright': 'right half of the column'}.get(cv['mode'], 'guard'), cv['covered'], cv['coached'], cv['free']),
                (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        self._hud(out)
        return out

    def _hud(self, out):
        pose = self.pose
        on = bool(pose.get('hands_on'))
        label = 'HAND ON BOARD' if on else 'HANDS AWAY'
        col = (150, 255, 86) if on else (195, 180, 170)
        fg = (244, 240, 238)
        bw, bh = 410, 118
        panel = out[12:12 + bh, 12:12 + bw]
        cv2.addWeighted(panel, 0.33, np.full_like(panel, (18, 12, 8)), 0.67, 0, panel)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(panel, label, (14, 36), font, 0.85, col, 2, cv2.LINE_AA)
        src = 'markers: %d' % pose.get('nmarkers', 0)
        if pose.get('quad_from') == 'two markers':
            src += ', placed from 2'
        ok = pose.get('H_i2b') is not None
        cv2.putText(panel, ('board OK  (%s)' if ok else 'board LOST  (%s)') % src, (14, 62), font, 0.5,
                    fg if ok else (110, 110, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, 'landmarks in ROI: %d' % pose.get('inside', 0), (14, 84), font, 0.5, fg, 1, cv2.LINE_AA)
        rd = pose.get('reading')
        if rd and rd.get('value'):
            age = time.time() - rd.get('time', time.time())
            tag = {'cnn': 'CNN', 'rule': 'rule'}.get(rd.get('reader', 'rule'), 'rule!')
            if rd.get('agree', True):
                txt, c = 'board value: %s  %s conf %.2f (%.0fs)' % (rd['value'], tag, min(rd['conf']), age), (120, 214, 255)
            else:
                txt, c = 'board value: %s  CNN (rule %s) %.2f' % (rd['value'], rd.get('rule_value') or '-',
                                                                  min(rd['conf'])), (90, 140, 255)
            cv2.putText(panel, txt, (14, 106), font, 0.5, c, 1, cv2.LINE_AA)
        else:
            cv2.putText(panel, 'board value: -', (14, 106), font, 0.5, fg, 1, cv2.LINE_AA)
