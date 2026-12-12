"""珠算システムv8 (Python版・独自判定) - the AR abacus coach without TouchDesigner.

v8 (2026-12-03) = v7 without the prior study's operation-completion detection (hand gone from the ROI for
Completems -> 操作完了): a step is done only by the user's own judgement - the guard of the flowchart and
列ごとの離脱 (soroban/coach.py).  MediaPipe still finds the hands: the guard and 列ごとの離脱 need them.

v7 (2026-12-03) = v6 + 入門モード: [o] -> 入門, keys [0]-[5] choose the lesson (#0 数を置く, #1 直接,
#2 5の補数, #3 10の補数, #4 総復習, #5 2桁), after 『親子で学べるそろばん』 #0-#5 (soroban/lessons.py).

珠算システムv5 python　四則演算 (2026-12-01) = 珠算システムv4 python　四則演算 as it was set up, plus the coaching of
ちがう珠の動き: when beads move the wrong way, the coach says which, frames the column in orange and shows
with the arrows how to put them back (soroban/coach_plan.py check_board, soroban/coach.py).  What v4 had
switched off is not in v5 (see README.md).

  起動.bat                        start (settings: config.json).  起動.bat passes options on:
  起動.bat --snapshot 8            run 8 s without a window, save snapshot.png (and snapshot_detect.png)
  起動.bat --start                start the coaching at once
  起動.bat --seconds 60           quit after 60 s
  起動.bat --source clip.mp4      a video / image file instead of the camera
  起動.bat --config other.json
(起動.bat = tools\\launch.ps1: it installs uv, Python 3.12 and the packages by itself on the first start
- nothing needs to be installed before - in %LOCALAPPDATA%\\soroban_coach_v3 (ASCII only, because MediaPipe cannot
load its models from a path with Japanese characters), then runs uv run main.py.)

Keys (in the window)
  g      start the coaching                         m      skip this step
  r      stop the coaching; on the end screen: back to the start screen
  v      the next camera that sends pictures (camera numbers differ from PC to PC); written into config.json
         (camera.Source).  At the start, a camera number without a picture is passed over by itself (camera.py).
  c      calibrate the layout (board at 0, hands away)
  d      show / hide the detector window (ROI, hand landmarks, HUD)
  f      full screen on / off                       q, Esc quit
  o      (before the start) the operation: 入門 -> 足し算 -> 引き算 -> 足し算・引き算 -> かけ算 -> わり算 -> 四則まぜる
  0..5   (before the start, 入門) the lesson #0-#5 (config Lesson)
  1..9   (before the start) the problems' numbers get this many digits (足し算・引き算: both, at most
         Columns - 1; かけ算: the かけられる数; わり算: the わられる数)
  [ / ]  (before the start) the かける数 / わる数 one digit fewer / more (also , and .)
  + / -  (before the start) one problem more / fewer
  s      (before the start) 毎回ちがう問題 (a new set at each start) <-> 毎回同じ問題 (the Seed's set)
  These are written into config.json (Operation, Operanddigits, Muldigits_a/_b, Divdigits_a/_b, Problems,
  Randomproblems), so they stay for the next start.

珠算システムv3 python　四則演算 (2026-11-24): the 4-operation version.  かけ算 is taught by 両落とし (only the
九九 answers on the board, from the head digits), わり算 as in 文部科学省「参考資料２ 珠算編」 - see
soroban/coach_plan.py (plan_mul, plan_div) and README.md.
"""
import argparse
import os
import sys
import time

os.environ.setdefault('OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS', '0')   # Media Foundation opens the camera in ~1 s
import cv2
import numpy as np

from soroban import config as config_mod
from soroban import path
from soroban.camera import Camera
from soroban.coach import Coach
from soroban.detector import Detector
from soroban.fingers import Fingers
from soroban.render import compose_live, scene


def fit_window(win, img):
    """The screen made the window's size here, smoothly (2026-12-06, the user: 「かすれている」「見切れてたり」):
    OpenCV's window stretches a picture by repeating or dropping pixels, so thin strokes broke or vanished
    when the window was not 1280 x 720.  The picture keeps its shape; the rest of the window is black."""
    try:
        _, _, w, h = cv2.getWindowImageRect(win)
    except cv2.error:
        return img
    ih, iw = img.shape[:2]
    if w <= 0 or h <= 0 or (w, h) == (iw, ih):
        return img
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    if (nw, nh) == (w, h):
        return small
    out = np.zeros((h, w, 3), np.uint8)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


class Processing:
    """The hands, the detector, the coach and the screen's layers on their own thread (v7, 2026-12-03: 「カメラ
    がもっさり」 - one frame took ~0.25 s: hands 50 ms, markers 20 ms, board reading 100 ms, the screen 70 ms;
    the camera moved at 3-5 frames a second).  The main loop shows the newest camera picture at the camera's
    rate (render.compose_live) over the newest screen made here.  Everything that touches the coach or the
    detector holds `lock` (the keys in the main loop too)."""

    def __init__(self, cam, hands, det, co, F):
        import threading
        self.cam, self.hands, self.det, self.co, self.F = cam, hands, det, co, F
        self.lock = threading.Lock()
        self.scene = None
        self.frame = None                              # the frame the scene was made from
        self.det_img = None                            # the detector window (when det_on)
        self.det_on = False
        self.fps = 0.0
        self.error = None
        self._stop = False
        self._redo = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def redo(self):
        """Make the screen again now (after a key), not only with the next camera frame."""
        self._redo = True

    def stop(self):
        self._stop = True
        self._thread.join(timeout=3.0)

    def _run(self):
        try:
            last_no, last_draw = -1, 0.0
            fps_t, fps_n = time.time(), 0
            while not self._stop:
                frame, no = self.cam.read()
                new = frame is not None and no != last_no and not self.cam.busy
                if not new and not self._redo and time.time() - last_draw < 0.1:
                    time.sleep(0.003)                  # wait for a new frame (the screen 10 / s without one)
                    continue
                self._redo = False
                found = None
                if new:
                    last_no = no
                    found = self.hands.find(frame)     # MediaPipe: only this thread uses it, no lock needed
                with self.lock:
                    if new:
                        self.frame = frame
                        self.det.process(frame, found)
                    if self.cam.busy:
                        self.frame = None
                    self.co.camera_label = ('カメラ %d　ちがうカメラなら [v] で切り替え' % self.cam.index
                                            if self.cam.index is not None and not self.cam.busy else '')
                    self.co.tick()
                    self.scene = scene(self.frame, self.co, self.F, self.cam.error)
                    if self.det_on and self.frame is not None:
                        dimg = self.det.draw_overlay(self.frame)
                        cv2.putText(dimg, '%.0f fps' % self.fps, (1150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                    (255, 255, 255), 2)
                        self.det_img = dimg
                last_draw = time.time()
                if new:
                    fps_n += 1
                    if time.time() - fps_t >= 1.0:
                        self.fps, fps_t, fps_n = fps_n / (time.time() - fps_t), time.time(), 0
        except Exception as e:                         # noqa: BLE001 - shown and re-raised by the main loop
            import traceback
            traceback.print_exc()
            self.error = e


def main():
    ap = argparse.ArgumentParser(description='珠算システムv5 (Python版・四則演算)')
    ap.add_argument('--config', default=None, help='settings file (default: config.json next to main.py)')
    ap.add_argument('--snapshot', type=float, default=0.0, help='run this many seconds without a window, save snapshot.png')
    ap.add_argument('--source', default=None, help='camera index or a video / image file (overrides config.json)')
    ap.add_argument('--start', action='store_true', help='start the coaching at once (as if g was pressed)')
    ap.add_argument('--seconds', type=float, default=0.0, help='with the window: quit after this many seconds')
    args = ap.parse_args()

    cfg = config_mod.load(args.config)
    if args.source is not None:
        cfg['camera']['Source'] = int(args.source) if args.source.isdigit() else args.source
    print('[soroban] settings:', cfg['_file'])
    cam = Camera(cfg)
    from soroban.hands import Hands                      # mediapipe loads slowly
    hands = Hands(cfg)
    det = Detector(cfg)
    co = Coach(cfg, det)
    F = Fingers(cfg)
    if args.start:
        co.start()

    win = cfg['window']['Title']
    show = args.snapshot <= 0
    det_win = 'detector (ROI / hands / HUD)'
    det_on = False
    full = bool(cfg['window'].get('Fullscreen', False))
    if show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        sc = float(cfg['window'].get('Scale', 1.0))
        cv2.resizeWindow(win, int(1280 * sc), int(720 * sc))
        if full:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    t_start = time.time()
    t_end = t_start + args.snapshot if args.snapshot > 0 else None
    img = None
    proc = Processing(cam, hands, det, co, F)
    lock = proc.lock
    proc.start()
    last_shown = (-1, None)
    show_n, show_t, show_fps = 0, time.time(), 0.0
    try:
        while True:
            if proc.error is not None:
                raise proc.error
            for ev in cam.pop_events():                  # another camera was chosen (no picture, or [v])
                saved = args.source is None and config_mod.save_value(cfg['_file'], 'camera', 'Source', ev['index'])
                if saved:
                    cfg['camera']['Source'] = ev['index']
                print('[camera] %s%s' % (ev['text'], '  (config.json: camera.Source = %d)' % ev['index'] if saved else ''))
                with lock:
                    if not co.running():
                        co._show(flash=ev['text'] + ('（保存しました。ちがうカメラなら [v]）' if saved else ''))
                proc.redo()
            sc = proc.scene
            live, no = cam.read()
            if cam.busy:
                live = None
            if sc is not None and (no, id(sc)) != last_shown:   # a new camera picture or a new screen
                last_shown = (no, id(sc))
                img = compose_live(sc, live)
                show_n += 1
                if time.time() - show_t >= 1.0:
                    show_fps, show_t, show_n = show_n / (time.time() - show_t), time.time(), 0
                if show:
                    cv2.imshow(win, fit_window(win, img))       # smooth, at the window's size
                    if proc.det_on and proc.det_img is not None:
                        cv2.imshow(det_win, proc.det_img)
            if show:
                k = cv2.waitKey(1) & 0xFF
                if k in (ord('q'), 27) or (args.seconds > 0 and time.time() - t_start >= args.seconds):
                    break
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if k != 255:
                    with lock:                           # the coach is shared with the processing thread
                        key_actions(k, co, cam)
                    proc.redo()
                if k == ord('d'):
                    det_on = not det_on
                    proc.det_on = det_on
                    if det_on:
                        cv2.namedWindow(det_win, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(det_win, 960, 540)
                    else:
                        cv2.destroyWindow(det_win)
                elif k == ord('f'):
                    full = not full
                    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
            else:
                if time.time() >= t_end:
                    break
                time.sleep(0.005)
    finally:
        proc.stop()
        frame = proc.frame
        if t_end is not None and img is not None:
            out = path('snapshot.png')
            cv2.imencode('.png', img)[1].tofile(out)
            if frame is not None:
                cv2.imencode('.png', det.draw_overlay(frame))[1].tofile(path('snapshot_detect.png'))
            print('[soroban] saved %s  (processing %.0f fps, screen %.0f fps, camera: %s, markers %s, board %s, reading %s)' % (
                out, proc.fps, show_fps, cam.error or 'ok', det.pose.get('nwanted'),
                'found' if det.pose.get('H_b2i') is not None else 'LOST', (det.pose.get('reading') or {}).get('value')))
        if co.running():
            co.reset()
        cam.close()
        hands.close()
        cv2.destroyAllWindows()


def key_actions(k, co, cam):
    """The keys that change the coach (main.py holds the processing lock while they run).  d and f (the
    windows) are handled in the main loop."""
    if k == ord('g'):
        co.start()
    elif k == ord('m'):
        co.skip()
    elif k == ord('r'):
        co.reset()
    elif k == ord('c'):
        co.calibrate()
    elif ord('0') <= k <= ord('9'):                          # before the start: digits / 入門: the lesson 0-5
        co.set_operand_digits(k - ord('0'))
    elif k in (ord('+'), ord(';'), ord('=')):                # + is Shift+; on a Japanese keyboard
        co.change_problems(+1)
    elif k == ord('-'):
        co.change_problems(-1)
    elif k == ord('s'):                                      # before the start: 毎回ちがう問題 <-> 毎回同じ問題
        co.toggle_random()
    elif k == ord('v'):                                      # the next camera (camera numbers differ by PC)
        if not cam.switch():
            co._show(flash='カメラではなくファイルを読んでいるので、切り替えられません')
    elif k == ord('o'):                                      # before the start: + − ± × ÷ 四則
        co.cycle_operation()
    elif k in (ord('['), ord(',')):                          # before the start: かける数 / わる数 one digit fewer
        co.change_second_digits(-1)
    elif k in (ord(']'), ord('.')):                          # ... one digit more
        co.change_second_digits(+1)
    elif k == ord('t'):                                      # 手順表示: off -> 案A (visual) -> 案B (simple)
        co.cycle_tejun()


if __name__ == '__main__':
    main()
