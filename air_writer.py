"""
AIR WRITER - write text in the air with one hand.

    Index finger up (only) ........ pen down: write with your fingertip
    Fold the index finger ......... pen up (e.g. two fingers up, or a fist)
    Open palm, hold ~1 s .......... space (once after each letter)
    Thumb out, other fingers folded, hold ~1 s ... delete (keep holding to delete more)

Lift the pen and wait ~1 second: the letter is read and added to the text.
A letter can have several strokes (t, i, x, E, k ...): put the pen down again
before the second runs out.

By default Air Writer reads CAPITAL LETTERS ONLY. Start it with --small-letters to write both:
then case is your choice. Hold the LITTLE FINGER up (only) for ~1 s, or press Tab,
to switch CAPITALS on/off, like Caps Lock. The network only decides which letter it is.

PRACTICE MODE (key P): the app asks for letters one by one and saves what you write
with the right answer. Then run  python finetune_letters.py  to teach the network
your own writing. The more letters you practise, the better it reads you.

The mouse also works: hold the left button to write.

Keys:  Space  Backspace  Enter   Tab = CAPS on/off   1/2/3 = replace the last letter with guess 1/2/3
       P practice mode   S save text   C clear   M mirror   F full screen   H help   Esc quit
"""
import argparse
import json
import random
import threading
import time
import traceback

import cv2
import numpy as np

from letter_model import LetterReader
from hand_common import HAND_CONNECTIONS, MODEL_PATH, dist, ensure_model, text_box
from paths import APP_DIR

WINDOW = "Air Writer"
FONT = cv2.FONT_HERSHEY_SIMPLEX
COMMIT_DELAY = 1.0          # seconds of pen-up before the letter is read
HOLD_TIME = 0.8             # hold space / delete gestures this long
LIFT_TIME = 0.15            # the finger must be folded this long before the pen lifts
START_SKIP = 0.0            # ignore the first moment of a stroke (off: it opens loops like o)
END_SKIP = 0.0              # ... and the last moment before the finger folds (off, same reason)
AFTER_PEN_GAP = 0.6         # space / delete don't count until this long after the pen lifted
REPEAT_GAP = 1.0            # ... or this soon after the last space / delete
PEN_COLOR = (255, 220, 80)
PRACTICE_FILE = APP_DIR / "text_strokes" / "practice.jsonl"

# writing lines, as fractions of the frame height
TOP_LINE, MID_LINE, BASE_LINE, DESC_LINE = 0.34, 0.545, 0.75, 0.88
ALL_LETTERS = [chr(c) for c in range(ord("a"), ord("z") + 1)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]


class TwoHandTracker:
    """MediaPipe hand tracker (any number of hands; Air Writer uses one)."""

    def __init__(self, num_hands=1, min_conf=0.6, with_z=False):
        self.with_z = with_z
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        ensure_model()
        self.mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
            running_mode=vision.RunningMode.VIDEO, num_hands=num_hands,
            min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
            min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_ts = 0

    def detect(self, frame_bgr):
        """Returns a list of (label 'Left'/'Right', 21 pixel points). With with_z each point also has
        a depth (in the same pixel scale as x), so finger lengths can be measured in 3D."""
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)
        self.last_ts = ts
        res = self.landmarker.detect_for_video(image, ts)
        if self.with_z:
            return [(hd[0].category_name, [(l.x * w, l.y * h, l.z * w) for l in lms])
                    for lms, hd in zip(res.hand_landmarks, res.handedness)]
        return [(hd[0].category_name, [(l.x * w, l.y * h) for l in lms])
                for lms, hd in zip(res.hand_landmarks, res.handedness)]

    def close(self):
        self.landmarker.close()


class Camera(threading.Thread):
    """Reads the webcam on its own thread, so a slow, missing or unplugged camera never freezes the
    window. It keeps only the newest picture and reconnects by itself when the picture stops.

    state: "connecting" -> "live"; "missing" (never found one) or "lost" (it stopped), both retried."""

    RETRY_EVERY = 2.0
    STALE_AFTER = 2.0          # no new picture for this long -> treated as lost

    def __init__(self, index, width, height):
        super().__init__(daemon=True, name="camera")
        self.index, self.size = index, (width, height)
        self.cond = threading.Condition()
        self.frame, self.frame_id, self.frame_time = None, 0, 0.0
        self.state, self.ever_live = "connecting", False
        self.stopping = False

    def _open(self):
        for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            if self.stopping:
                return None, None
            cap = None
            try:
                cap = cv2.VideoCapture(self.index, api)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size:
                        print(f"camera {self.index} opened ({frame.shape[1]}x{frame.shape[0]}, api {api})",
                              flush=True)
                        return cap, frame
            except Exception as e:                       # a broken driver must not kill the thread
                print(f"camera open error (api {api}): {e!r}", flush=True)
            if cap is not None:
                cap.release()
        return None, None

    def _put(self, frame):
        with self.cond:
            self.frame, self.frame_id, self.frame_time = frame, self.frame_id + 1, time.time()
            self.state, self.ever_live = "live", True
            self.cond.notify_all()

    def _wait(self, seconds):
        end = time.time() + seconds
        while not self.stopping and time.time() < end:
            time.sleep(0.05)

    def run(self):
        cap, fails = None, 0
        while not self.stopping:
            try:
                if cap is None:
                    cap, frame = self._open()
                    if cap is None:
                        self.state = "lost" if self.ever_live else "missing"
                        self._wait(self.RETRY_EVERY)
                        continue
                    fails = 0
                    self._put(frame)
                ok, frame = cap.read()
                if not ok or frame is None or not frame.size:
                    fails += 1
                    if fails >= 25:                      # about a second of nothing: reconnect
                        print("camera stopped sending pictures - reconnecting", flush=True)
                        cap.release()
                        cap, self.state = None, "lost"
                    else:
                        time.sleep(0.04)
                    continue
                fails = 0
                self._put(frame)
            except Exception:
                print("camera thread error:\n" + traceback.format_exc(), flush=True)
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                cap, self.state = None, "lost" if self.ever_live else "missing"
                self._wait(self.RETRY_EVERY)
        if cap is not None:
            cap.release()

    def latest(self, after_id, timeout):
        """The newest picture if it is newer than after_id (waits up to timeout), else None."""
        with self.cond:
            if self.frame_id <= after_id:
                self.cond.wait(timeout)
            if self.frame_id > after_id:
                return self.frame, self.frame_id
        return None, after_id

    def status(self):
        if self.state == "live" and time.time() - self.frame_time > self.STALE_AFTER:
            return "lost"
        return self.state

    def stop(self):
        self.stopping = True
        self.join(timeout=3)


def set_window_icon(title, ico_path):
    """Give the OpenCV window the app icon (Windows only; silently skipped elsewhere)."""
    try:
        import ctypes
        user32 = ctypes.windll.user32
        user32.FindWindowW.restype = ctypes.c_void_p
        user32.LoadImageW.restype = ctypes.c_void_p
        user32.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        hwnd = user32.FindWindowW(None, title)
        if not hwnd or not ico_path.exists():
            return False
        for which, size in ((0, 16), (1, 32)):          # ICON_SMALL, ICON_BIG
            icon = user32.LoadImageW(None, str(ico_path), 1, size, size, 0x10)   # IMAGE_ICON, LR_LOADFROMFILE
            if icon:
                user32.SendMessageW(hwnd, 0x80, which, icon)                      # WM_SETICON
        return True
    except Exception:
        return False


def dist3(a, b):
    """Distance in 3D when the points have depth, else in 2D. In 3D a finger pointing at the
    camera still measures as straight (in 2D it looks short, i.e. folded)."""
    d = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
    if len(a) > 2 and len(b) > 2:
        d += (a[2] - b[2]) ** 2
    return d ** 0.5


def _fingers_up(p, index_ratio=1.12):
    ratios = (index_ratio, 1.12, 1.12, 1.12)
    return [dist3(p[0], p[t]) > dist3(p[0], p[q]) * r
            for (t, q), r in zip(((8, 6), (12, 10), (16, 14), (20, 18)), ratios)]


def one_hand_gesture(p, pen_down):
    """pen / space / delete / rest for the writing hand."""
    index, middle, ring, pinky = _fingers_up(p, 1.04 if pen_down else 1.12)   # easier to stay down
    if index and middle and ring and pinky:
        return "space"
    if index and not middle:
        return "pen"
    if pinky and not (index or middle or ring):
        return "caps"                                       # little finger up: CAPS on/off
    palm = max(dist3(p[0], p[9]), 1e-6)
    if not (index or middle or ring or pinky) and dist3(p[4], p[5]) / palm > 0.75 \
            and dist3(p[0], p[4]) > dist3(p[0], p[3]):
        return "delete"                                     # thumb sticking out of a fist
    return "rest"


def control_gesture(p, was_pen):
    """Two-hand control gesture (used by multi_writer.py)."""
    palm = max(dist(p[0], p[9]), 1e-6)
    if dist(p[4], p[8]) / palm < (0.55 if was_pen else 0.35):
        return "pen"
    up = _fingers_up(p)
    if all(up):
        return "space"
    if up[0] and up[1] and not up[2] and not up[3]:
        return "delete"
    return "rest"


class Writer:
    def __init__(self, args):
        self.args = args
        self.reader = LetterReader()
        self.text = ""
        self.strokes = []          # finished strokes of the letter being written
        self.cur, self.cur_t = [], []   # stroke being drawn right now (+ time of each point)
        self.pen, self.pen_votes, self.pen_up_at, self.pen_down_at = False, 0, 0.0, 0.0
        self.smooth, self.last_pt = None, None
        self.release_at, self.release_len = None, 0
        self.last_guesses = []     # [(char, prob)] for the last letter
        self.mirror, self.show_help, self.mode = True, True, "one hand"
        self.ctrl_gesture, self.ctrl_since, self.ctrl_fired = "rest", 0.0, False
        self.ctrl_cand, self.ctrl_cand_since, self.last_fire = "rest", 0.0, 0.0
        self.space_armed = False   # a space is allowed once after each letter
        self.capitals_only = not getattr(args, "small_letters", False)
        self.caps = self.capitals_only   # CAPS on/off (little finger up, or Tab) when small letters are allowed
        self.mouse_down, self.mouse_pos = False, (0, 0)
        self.flash = None          # (text, colour, time)
        self.log_path = APP_DIR / "text_strokes" / "letters.jsonl"
        self.camera_state = "live"      # live / connecting / missing / lost / mouse (shown by the screen)
        self.fps = 0.0
        self.gesture = "rest"
        # practice mode
        self.practice = False
        self.prompts, self.prompt = [], None
        self.practice_done, self.practice_right = 0, 0
        self.result = None         # (message, colour, time) of the last practice letter
        self.last_letter = None    # the letter just read (so a late i/j dot can still be added)

    # ---- geometry ---------------------------------------------------------- #
    def line_y(self, frac):
        return int(frac * self.h)

    def on_mouse(self, event, x, y, flags, _):
        self.mouse_pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.mouse_down = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.mouse_down = False

    # ---- pen ----------------------------------------------------------------- #
    def update_pen(self, want_down, pt, now):
        # 2 frames to put the pen down; the finger must stay folded for LIFT_TIME to lift it,
        # so a gesture that flickers for a moment does not break the stroke
        if want_down and not self.pen:
            self.pen_votes += 1
            if self.pen_votes >= 2:
                self.pen, self.pen_votes, self.pen_down_at = True, 0, now
                self.release_at = None
        elif not want_down and self.pen:
            if self.release_at is None:
                self.release_at, self.release_len = now, len(self.cur)
            elif now - self.release_at >= LIFT_TIME:
                # drop what was drawn while the finger was folding
                keep = sum(1 for t in self.cur_t[:self.release_len] if t < self.release_at - END_SKIP)
                del self.cur[max(keep, 1):]
                del self.cur_t[max(keep, 1):]
                self.pen, self.release_at = False, None
                self.end_stroke(now)
        else:
            self.pen_votes, self.release_at = 0, None

        if self.pen and pt is not None:
            self.last_pt = pt
            if now - self.pen_down_at >= START_SKIP:
                if self.smooth is None or not self.cur:
                    self.smooth = pt
                a = 0.5
                self.smooth = (self.smooth[0] * (1 - a) + pt[0] * a, self.smooth[1] * (1 - a) + pt[1] * a)
                if not self.cur or dist(self.cur[-1], self.smooth) > 1.5:
                    self.cur.append(self.smooth)
                    self.cur_t.append(now)

        if not self.pen and self.strokes and now - self.pen_up_at > COMMIT_DELAY:
            self.commit()

    def end_stroke(self, now):
        if not self.cur and self.last_pt is not None:     # a quick tap: keep it as a dot (i, j)
            self.cur = [self.last_pt]
        if self.cur:
            self.strokes.append(self.cur)
        self.cur, self.cur_t = [], []
        self.smooth, self.last_pt = None, None
        self.pen_up_at = now

    # ---- letters ------------------------------------------------------------- #
    # ---- files (a full disk or a read-only folder must never stop the app) ------ #
    def append_record(self, path, record):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            self._practice_cache = None
            return True
        except OSError as e:
            print(f"could not write {path}: {e}", flush=True)
            self.say(f"Could not save to {path.parent.name}\\{path.name} ({e.strerror or e})", (80, 80, 255))
            return False

    def practice_lines(self):
        """The practice file's lines, skipping damaged ones. [] if it cannot be read."""
        try:
            if not PRACTICE_FILE.exists():
                return []
            return [l for l in PRACTICE_FILE.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        except OSError as e:
            print(f"could not read {PRACTICE_FILE}: {e}", flush=True)
            return []

    def write_practice_lines(self, lines):
        try:
            tmp = PRACTICE_FILE.with_suffix(".tmp")
            tmp.write_text("".join(l + "\n" for l in lines), encoding="utf-8")
            tmp.replace(PRACTICE_FILE)                     # never leaves a half-written file
            self._practice_cache = None
            return True
        except OSError as e:
            print(f"could not write {PRACTICE_FILE}: {e}", flush=True)
            self.say("Could not update the practice file", (80, 80, 255))
            return False

    def save_text(self, name=None):
        try:
            folder = APP_DIR / "texts"
            folder.mkdir(exist_ok=True)
            path = folder / (name or time.strftime("text_%Y%m%d_%H%M%S.txt"))
            path.write_text(self.text, encoding="utf-8")
            return path
        except OSError as e:
            print(f"could not save the text: {e}", flush=True)
            self.say(f"Could not save the text ({e.strerror or e})", (80, 80, 255))
            return None

    def commit(self):
        strokes, self.strokes = [s for s in self.strokes if len(s)], []
        if not strokes:
            return
        pts = np.vstack([np.asarray(s, np.float32).reshape(-1, 2) for s in strokes])
        w, h = pts.max(0) - pts.min(0)
        if max(w, h) < 0.06 * self.h:               # too small: a late i/j dot, or an accidental touch
            if not self.add_late_dot(strokes, pts):
                self.say("(a tiny mark was ignored - write letters bigger)", (170, 170, 170))
            return
        if w > 2.2 * h or (len(strokes) >= 3 and w > 1.6 * h):
            self.say("That looked like MORE THAN ONE letter - write one letter, then fold your finger "
                     "and wait for the green circle", (80, 160, 255))
            self.result = ("not saved: more than one letter?", (80, 160, 255), time.time())
            return
        cap = self.line_y(BASE_LINE) - self.line_y(TOP_LINE)
        top_frac = (pts[:, 1].min() - self.line_y(TOP_LINE)) / max(cap, 1)
        caps = self.prompt.isupper() if self.practice else self.caps
        guesses = self.reader.read_letter(strokes, caps, capitals_only=self.capitals_only)
        self.last_guesses = guesses
        self.last_letter = {"strokes": strokes, "bbox": (pts.min(0), pts.max(0)), "caps": caps,
                            "char": guesses[0][0], "label": self.prompt if self.practice else None}
        record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "read": guesses[0][0],
                  "guesses": [[c, round(p, 3)] for c, p in guesses],
                  "top_frac": round(float(top_frac), 3),
                  "lines": [self.line_y(TOP_LINE), self.line_y(MID_LINE), self.line_y(BASE_LINE)],
                  "strokes": [[[round(x, 1), round(y, 1)] for x, y in s] for s in strokes]}
        if self.practice:
            record["label"] = self.prompt
            got = guesses[0][0]
            ok = got == self.prompt
            self.practice_done += 1
            self.practice_right += ok
            self.append_record(PRACTICE_FILE, record)
            if ok:
                self.result = (f"'{self.prompt}' saved - read right", (120, 255, 120), time.time())
            else:
                self.result = (f"'{self.prompt}' saved - read as '{got}'", (80, 160, 255), time.time())
            print(f"practice: asked '{self.prompt}', read '{guesses[0][0]}' {guesses[0][1] * 100:.0f}%")
            self.next_prompt()
            return
        self.text += guesses[0][0]
        self.space_armed = True
        print(f"read '{guesses[0][0]}' {guesses[0][1] * 100:.0f}%   also: "
              + ", ".join(f"{c} {p * 100:.0f}%" for c, p in guesses[1:]))
        self.append_record(self.log_path, record)

    def add_late_dot(self, dot_strokes, pts):
        """A small mark just above the letter written last is its dot (i, j) when the writer
        paused after the stem: add it to that letter and read the letter again."""
        last = self.last_letter
        if not last:
            return False
        (x0, y0), (x1, y1) = last["bbox"]
        lw, lh = x1 - x0, y1 - y0
        margin = 0.6 * max(lw, 0.3 * lh)
        cx, cy = pts.mean(0)
        if not (x0 - margin <= cx <= x1 + margin and cy < y0 + 0.3 * lh):
            return False
        strokes = last["strokes"] + dot_strokes
        if self.capitals_only:
            return False                                    # no i / j in capitals
        guesses = self.reader.read_letter(strokes, last["caps"])
        new = guesses[0][0]
        if new.lower() not in "ij":
            return False
        self.last_letter = None
        if last["label"] is not None:                       # practice: fix the record just saved
            lines = self.practice_lines()
            try:
                rec = json.loads(lines[-1])
            except (IndexError, ValueError):
                return True
            rec["strokes"] = [[[round(x, 1), round(y, 1)] for x, y in s] for s in strokes]
            rec["read"], rec["guesses"] = new, [[c, round(p, 3)] for c, p in guesses]
            lines[-1] = json.dumps(rec)
            self.write_practice_lines(lines)
            self.practice_right += (new == last["label"]) - (last["char"] == last["label"])
            ok = new == last["label"]
            self.result = (f"'{last['label']}' dot added - read as '{new}'" + (" (right)" if ok else ""),
                           (120, 255, 120) if ok else (80, 160, 255), time.time())
            print(f"practice: dot added, '{last['label']}' now read '{new}'")
        elif self.text and self.text[-1] == last["char"]:
            self.text = self.text[:-1] + new
            self.last_guesses = guesses
            self.say(f"dot added: '{last['char']}' -> '{new}'", (120, 255, 120))
        return True

    def space(self):
        self.last_letter = None
        if self.strokes or self.cur:
            self.end_stroke(time.time())
            self.commit()
        if self.practice:                            # in practice mode: skip this letter
            self.say(f"Skipped '{self.prompt}'")
            self.next_prompt()
            return
        self.text += " "
        self.last_guesses = []
        self.space_armed = False

    def delete(self):
        self.last_letter = None
        if self.strokes or self.cur:
            self.strokes, self.cur, self.cur_t = [], [], []
            self.say("Unfinished letter removed", (80, 80, 255))
        elif self.practice:
            self.undo_practice()
        elif self.text:
            self.text = self.text[:-1]
        self.last_guesses = []
        self.space_armed = bool(self.text) and not self.text[-1].isspace()

    def pick(self, n):
        if len(self.last_guesses) > n and self.text and not self.practice:
            self.text = self.text[:-1] + self.last_guesses[n][0]
            g = self.last_guesses
            g[0], g[n] = g[n], g[0]

    def say(self, msg, color=(255, 255, 255)):
        self.flash = (msg, color, time.time())

    # ---- practice mode -------------------------------------------------------- #
    def toggle_practice(self):
        self.practice = not self.practice
        self.strokes, self.cur, self.cur_t, self.last_guesses = [], [], [], []
        self.last_letter = None
        if self.practice:
            self.prompts = []
            self.next_prompt()
            self.say("Training mode on: write the target letter")
        else:
            self.say(f"Training off: {self.practice_done} samples saved (run finetune_letters.py)")

    def next_prompt(self):
        if not self.prompts:
            self.prompts = [c for c in ALL_LETTERS if c.isupper() or not self.capitals_only]
            random.shuffle(self.prompts)
        self.prompt = self.prompts.pop()

    def undo_practice(self):
        if self.practice_done <= 0:                    # only this session's letters can be removed
            self.say("Nothing to redo yet", (170, 170, 170))
            return
        lines = self.practice_lines()
        if not lines:
            return
        try:
            last = json.loads(lines[-1])
            label = str(last["label"])
        except (ValueError, KeyError, TypeError):
            label = None                                # damaged line: just remove it
            last = {}
        if not self.write_practice_lines(lines[:-1]):
            return
        if label:
            self.prompts.append(self.prompt)
            self.prompt = label
        self.practice_done = max(0, self.practice_done - 1)
        self.practice_right = max(0, self.practice_right - (last.get("read") == label))
        self.say(f"Removed - write '{self.prompt}' again", (80, 160, 255))

    def practice_count(self):
        """Number of saved practice letters (cached: the screen asks for it every frame)."""
        cache = getattr(self, "_practice_cache", None)
        if cache is None:
            cache = self._practice_cache = len(self.practice_lines())
        return cache

    # ---- space / delete gestures ---------------------------------------------- #
    def hold_start(self):
        """When the current space/delete hold started counting. Nothing counts while the pen is
        down, for a moment after it lifts, or right after the last space/delete."""
        return max(self.ctrl_since, self.pen_up_at + AFTER_PEN_GAP, self.last_fire + REPEAT_GAP)

    def control(self, gesture, now):
        """Space / delete fire once after being held still for HOLD_TIME."""
        if gesture != self.ctrl_gesture:
            if gesture != self.ctrl_cand:                      # ignore one-off flickers
                self.ctrl_cand, self.ctrl_cand_since = gesture, now
            if now - self.ctrl_cand_since < 0.15:
                return
            self.ctrl_gesture, self.ctrl_since, self.ctrl_fired = gesture, now, False
        self.ctrl_cand = gesture
        if self.pen or self.ctrl_fired or gesture not in ("space", "delete", "caps"):
            return
        if gesture == "space" and not self.space_armed and not self.practice:
            return                                             # one space per gap between words
        if gesture == "caps" and (self.practice or self.capitals_only):
            return                                             # practice follows the prompt's case
        if now - self.hold_start() > HOLD_TIME:
            {"space": self.space, "delete": self.delete, "caps": self.toggle_caps}[gesture]()
            self.ctrl_fired, self.last_fire = True, now

    def toggle_caps(self):
        if self.capitals_only:
            self.say("Capital letters only (start with --small-letters to write small letters too)")
            return
        self.caps = not self.caps
        self.say("CAPITALS on" if self.caps else "small letters", (120, 255, 255))

    # ---- drawing ------------------------------------------------------------- #
    def draw_lines(self, img):
        w = self.w
        for frac, label, col, dashed in ((TOP_LINE, "write letters about this big", (200, 200, 200), False),
                                         (MID_LINE, "", (130, 130, 130), True),
                                         (BASE_LINE, "baseline", (200, 200, 200), False),
                                         (DESC_LINE, "", (110, 110, 110), True)):
            y = self.line_y(frac)
            if dashed:
                for x in range(0, w, 30):
                    cv2.line(img, (x, y), (x + 16, y), col, 1, cv2.LINE_AA)
            else:
                cv2.line(img, (0, y), (w, y), col, 1, cv2.LINE_AA)
            if label:
                cv2.putText(img, label, (w - 230, y - 6), FONT, 0.45, col, 1, cv2.LINE_AA)

    def draw_text_panel(self, img):
        img[0:150] = (img[0:150] * 0.25).astype(np.uint8)
        if self.practice:
            case = "capital" if self.prompt.isupper() else "small"
            cv2.putText(img, "Write:", (20, 70), FONT, 1.2, (200, 200, 200), 2, cv2.LINE_AA)
            cv2.putText(img, self.prompt, (160, 95), FONT, 3.0, (120, 255, 255), 5, cv2.LINE_AA)
            cv2.putText(img, f"({case} letter)", (250, 70), FONT, 0.9, (200, 200, 200), 2, cv2.LINE_AA)
            if self.result and time.time() - self.result[2] < 3.0:
                cv2.putText(img, self.result[0], (560, 70), FONT, 0.8, self.result[1], 2, cv2.LINE_AA)
            acc = f"  -  read right {self.practice_right}/{self.practice_done}" if self.practice_done else ""
            cv2.putText(img, f"PRACTICE  |  this session: {self.practice_done} letters{acc}  |  "
                        f"saved in total: {self.practice_count()}  |  P = stop",
                        (20, 138), FONT, 0.55, (120, 230, 255), 1, cv2.LINE_AA)
            return
        lines, line = [], ""
        for ch in self.text + ("|" if int(time.time() * 2) % 2 == 0 else " "):
            if ch == "\n" or cv2.getTextSize(line + ch, FONT, 1.4, 2)[0][0] > self.w - 40:
                lines.append(line)
                line = "" if ch == "\n" else ch
            else:
                line += ch
        lines.append(line)
        for i, ln in enumerate(lines[-2:]):
            cv2.putText(img, ln, (20, 50 + i * 50), FONT, 1.4, (255, 255, 255), 2, cv2.LINE_AA)
        if self.last_guesses:
            c, p = self.last_guesses[0]
            alts = "   ".join(f"{i + 1}: '{a}' {q * 100:.0f}%" for i, (a, q) in enumerate(self.last_guesses))
            cv2.putText(img, f"read '{c}' ({p * 100:.0f}%)    {alts}    (keys 1-3 fix it)",
                        (20, 138), FONT, 0.55, (120, 230, 255), 1, cv2.LINE_AA)

    def render(self, frame, hand, cursor):
        """Computer-style heads-up display (hud.py)."""
        if getattr(self, "hud", None) is None or (self.hud.w, self.hud.h) != (self.w, self.h):
            from hud import HUD
            self.hud = HUD(self.w, self.h, {"top": self.line_y(TOP_LINE), "base": self.line_y(BASE_LINE),
                                            "mid": None if self.capitals_only else self.line_y(MID_LINE)})
        return self.hud.render(self, frame, hand, cursor)

    def render_plain(self, frame, hand, cursor):
        """The old, plain look (kept for reference)."""
        now = time.time()
        img = frame.copy() if frame is not None else np.full((self.h, self.w, 3), 25, np.uint8)
        self.draw_lines(img)

        for s in self.strokes + [self.cur]:
            if len(s) == 1:
                cv2.circle(img, tuple(map(int, s[0])), 6, PEN_COLOR, -1, cv2.LINE_AA)
            elif len(s) > 1:
                arr = np.array(s, np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [arr], False, PEN_COLOR, 9, cv2.LINE_AA)
                cv2.polylines(img, [arr], False, (255, 255, 255), 3, cv2.LINE_AA)

        if hand is not None:
            for a, b in HAND_CONNECTIONS:
                cv2.line(img, tuple(map(int, hand[a][:2])), tuple(map(int, hand[b][:2])), PEN_COLOR, 2,
                         cv2.LINE_AA)

        if cursor is not None:
            c = tuple(map(int, cursor))
            cv2.circle(img, c, 9, PEN_COLOR, -1 if self.pen else 2, cv2.LINE_AA)
            if not self.pen and self.strokes:      # countdown until the letter is read
                k = min(1.0, (now - self.pen_up_at) / COMMIT_DELAY)
                cv2.ellipse(img, c, (22, 22), -90, 0, 360 * k, (120, 255, 120), 3, cv2.LINE_AA)

        g = self.ctrl_gesture
        if hand is not None and g in ("space", "delete", "caps") and not self.ctrl_fired \
                and not self.pen and now > self.hold_start() \
                and (g == "delete" or (g == "space" and (self.space_armed or self.practice))
                     or (g == "caps" and not self.practice and not self.capitals_only)):
            k = min(1.0, (now - self.hold_start()) / HOLD_TIME)
            c = tuple(map(int, hand[9][:2]))
            col = {"space": (120, 255, 120), "delete": (80, 80, 255), "caps": (120, 255, 255)}[g]
            name = {"space": "SKIP" if self.practice else "SPACE", "delete": "REDO" if self.practice else "DELETE",
                    "caps": "small" if self.caps else "CAPS"}[g]
            cv2.ellipse(img, c, (40, 40), -90, 0, 360 * k, col, 5, cv2.LINE_AA)
            cv2.putText(img, name, (c[0] - 40, c[1] + 70), FONT, 0.7, col, 2, cv2.LINE_AA)

        self.draw_text_panel(img)
        state = "PEN DOWN" if self.pen else "pen up"
        case = "CAPITALS only" if self.capitals_only else \
            (("CAPITALS" if self.prompt.isupper() else "small") if self.practice else
             ("CAPITALS" if self.caps else "small letters"))
        text_box(img, f"{case} | {state} | hand: {self.gesture} | {self.fps:4.1f} FPS",
                 (16, 182), 0.5, PEN_COLOR if self.pen else (230, 230, 230))
        if self.flash and now - self.flash[2] < 2.5:
            text_box(img, self.flash[0], (16, 214), 0.55, self.flash[1])
        if self.show_help:
            help_lines = [
                "INDEX FINGER up = write.  Fold it (or show two fingers) = lift.  Wait ~1 s and the letter is read.",
                "Hold OPEN PALM = space.  Hold THUMB OUT (fist with thumb out) = delete."
                + ("  Capital letters only." if self.capitals_only else "  Hold LITTLE FINGER up = CAPITALS on/off."),
                "Keys: Space Backspace Enter" + ("" if self.capitals_only else " Tab(caps)")
                + " | 1/2/3 fix last letter | P practice  S save  C clear  M mirror  H help  Esc",
            ]
            for i, ln in enumerate(help_lines):
                text_box(img, ln, (16, self.h - 16 - 28 * (len(help_lines) - 1 - i)), 0.46, (235, 235, 235))
        return img

    # ---- main loop ----------------------------------------------------------- #
    def reset_letter(self):
        self.strokes, self.cur, self.cur_t = [], [], []
        self.pen, self.pen_votes, self.smooth, self.last_pt = False, 0, None, None
        self.release_at = None

    def window_open(self):
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def handle_key(self, key):
        """One key press. Returns False to quit."""
        k = key & 0xFF if key != -1 else -1
        if k == 27:
            return False
        if k == 32:
            self.space()
        elif k == 8:
            self.delete()
        elif k == 13 and not self.practice:
            self.text += "\n"
        elif k == 9:
            self.toggle_caps()
        elif k in (ord("1"), ord("2"), ord("3")):
            self.pick(k - ord("1"))
        elif k in (ord("p"), ord("P")):
            self.toggle_practice()
        elif k in (ord("s"), ord("S")):
            path = self.save_text()
            if path:
                self.say(f"Saved to texts\\{path.name}", (120, 255, 120))
        elif k in (ord("c"), ord("C")):
            self.text, self.last_guesses = "", []
            self.reset_letter()
        elif k in (ord("m"), ord("M")):
            self.mirror = not self.mirror
        elif k in (ord("h"), ord("H")):
            self.show_help = not self.show_help
        elif k in (ord("f"), ord("F")):
            full = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)
        return True

    def step(self, camera, tracker, last_id, now):
        """One frame: read the newest picture, track the hand, update the pen, draw. Returns the
        id of the picture used."""
        frame, hand = None, None
        if camera is not None:
            got, fid = camera.latest(last_id, timeout=0.05)
            self.camera_state = camera.status()
            if got is not None and self.camera_state == "live":
                last_id = fid
                if (got.shape[1], got.shape[0]) != (self.w, self.h):
                    if not getattr(self, "_size_set", False):   # first picture: use the camera's size
                        self.h, self.w = got.shape[:2]
                        cv2.resizeWindow(WINDOW, self.w, self.h)
                        self.reset_letter()
                    else:
                        got = cv2.resize(got, (self.w, self.h))
                self._size_set = True
                frame = cv2.flip(got, 1) if self.mirror else got
                hands = tracker.detect(frame)
                hand = hands[0][1] if hands else None
                self._last = (frame, hand)
            elif self.camera_state == "live" and getattr(self, "_last", None) is not None:
                # no new picture yet: redraw the last one, without counting it as a new observation
                frame, hand = self._last
                cursor = self.mouse_pos if self.mouse_down else (hand[8][:2] if hand is not None else None)
                cv2.imshow(WINDOW, self.render(frame, hand, cursor))
                return last_id

        live = camera is not None and self.camera_state == "live"
        cursor, want_down, pt = None, False, None
        if self.mouse_down or not live:
            want_down, pt = self.mouse_down, self.mouse_pos
            cursor = self.mouse_pos
            self.gesture = "mouse" if not live else self.gesture
        elif hand is not None:
            pt = cursor = hand[8][:2]
            self.gesture = one_hand_gesture(hand, self.pen)
            want_down = self.gesture == "pen"
            self.control(self.gesture, now)
        else:
            self.gesture = "no hand"
        self.update_pen(want_down, pt, now)
        cv2.imshow(WINDOW, self.render(frame, hand, cursor))
        return last_id

    def run(self):
        camera, tracker = None, None
        self.w, self.h = self.args.width, self.args.height
        if self.args.mouse:
            self.mode, self.camera_state = "mouse", "mouse"
        else:
            tracker = TwoHandTracker(num_hands=1, with_z=True)
            camera = Camera(self.args.camera, self.args.width, self.args.height)
            camera.start()
            self.camera_state = "connecting"
        if self.args.practice:
            self.toggle_practice()

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, self.w, self.h)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        print("Air Writer is running. Press Esc in the window to quit.", flush=True)
        last, last_id, errors, icon_set = time.time(), 0, 0, False
        max_frames = getattr(self.args, "frames", 0) or 0      # for tests: stop after this many frames
        frames = 0
        try:
            while True:
                now = time.time()
                try:
                    last_id = self.step(camera, tracker, last_id, now)
                    errors = 0
                except Exception:
                    errors += 1
                    print(f"frame error #{errors}:\n" + traceback.format_exc(), flush=True)
                    self.reset_letter()
                    self.say("Something went wrong - recovered (details in logs\\airwriter.log)", (80, 80, 255))
                    if errors >= 50:                        # failing every frame: give up cleanly
                        raise
                    time.sleep(0.05)
                self.fps = 0.9 * self.fps + 0.1 / max(time.time() - last, 1e-6)
                last = time.time()
                if not icon_set:
                    icon_set = set_window_icon(WINDOW, APP_DIR / "airwriter.ico")

                key = cv2.waitKeyEx(1)
                if not self.window_open():                  # closed with the X button
                    break
                try:
                    if not self.handle_key(key):
                        break
                except Exception:
                    print("key error:\n" + traceback.format_exc(), flush=True)
                frames += 1
                if max_frames and frames >= max_frames:
                    break
        finally:
            if camera is not None:
                camera.stop()
            if tracker is not None:
                try:
                    tracker.close()
                except Exception:
                    pass
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
            print(f"(speed at the end: {self.fps:.1f} frames per second)", flush=True)
            if self.practice_done:
                print(f"Practice: {self.practice_done} letters saved this session, "
                      f"{self.practice_right} read right. Total saved: {self.practice_count()}")
            if self.text.strip():                            # never lose what was written
                path = self.save_text("last_session.txt")
                print("\nYour text:\n" + self.text + (f"\n(saved to {path})" if path else ""), flush=True)


def main():
    ap = argparse.ArgumentParser(description="Write text in the air with one hand.")
    ap.add_argument("--practice", action="store_true", help="start in practice mode")
    ap.add_argument("--small-letters", action="store_true",
                    help="write small letters too (default: capital letters only)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--mouse", action="store_true", help="no webcam: write with the mouse")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--frames", type=int, default=0, help=argparse.SUPPRESS)   # tests: quit after N frames
    args, _unknown = ap.parse_known_args()
    Writer(args).run()


if __name__ == "__main__":
    main()
