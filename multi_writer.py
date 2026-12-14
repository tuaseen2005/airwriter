"""
MULTI WRITER - several people write in the air at the same time (default up to 3 people = 6 hands).

Every person writes with TWO hands (Air Writer itself uses one):
    one hand's index fingertip is the pen,
    the other hand: pinch & hold = pen down, open palm (hold) = space, two fingers (hold) = delete.
The hand you pinch with becomes your control hand by itself, so left-handers need no setting.
Lift the pen and wait ~1 second: the letter is read and added to YOUR line of text.

How hands are matched to people: a body tracker (MediaPipe Pose) finds each person's
shoulders and wrists, and every hand goes to the person whose wrist it sits on.
So stand far enough back that your head and shoulders are in view, and don't cross arms
with your neighbour. A grey hand means it could not be matched to anyone.

    python multi_writer.py                 # up to 3 people
    python multi_writer.py --people 2
    python multi_writer.py --sections      # no body tracking: the screen is split into
                                           # one column per person instead (stay in your column)

Keys:  S save everyone's text   C clear all   M mirror   H help   Esc quit
"""
import argparse
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from air_writer import COMMIT_DELAY, FONT, HOLD_TIME, TwoHandTracker, Writer, control_gesture
from letter_model import LetterReader
from hand_common import HAND_CONNECTIONS, classify_hand, dist, text_box

APP_DIR = Path(__file__).resolve().parent
WINDOW = "Multi Writer"
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
POSE_PATH = APP_DIR / "models" / "pose_landmarker_lite.task"
COLORS = [(255, 200, 60), (90, 225, 110), (70, 150, 255), (230, 110, 230)]   # BGR, one per person
POSE_HAND_POINTS = range(15, 23)    # pose landmarks: wrists, pinkies, index fingers, thumbs
ROW_H = 44                          # text panel row height per person


def ensure_pose_model():
    if not POSE_PATH.exists():
        print("Downloading the body-tracking model (~6 MB)...")
        POSE_PATH.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(POSE_URL, POSE_PATH)


class PoseTracker:
    def __init__(self, num_poses):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        ensure_pose_model()
        self.mp = mp
        options = vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_buffer=POSE_PATH.read_bytes()),
            running_mode=vision.RunningMode.VIDEO, num_poses=num_poses,
            min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self.last_ts = 0

    def detect(self, frame_bgr):
        """-> list of {'anchor': shoulder midpoint, 'scale': shoulder width, 'hands': [points]}"""
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)
        self.last_ts = ts
        res = self.landmarker.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
        people = []
        for lms in res.pose_landmarks:
            pt = lambda i: (lms[i].x * w, lms[i].y * h)
            ls, rs = pt(11), pt(12)
            people.append({
                "anchor": ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2),
                "scale": max(dist(ls, rs), 0.05 * w),
                "hands": [pt(i) for i in POSE_HAND_POINTS],
            })
        return people

    def close(self):
        self.landmarker.close()


class Person(Writer):
    """One writer. Reuses Air Writer's pen, letter and gesture logic; shares the app's network."""

    def __init__(self, app, slot):    # Writer.__init__ is skipped on purpose (it would load the network again)
        self.reader, self.w, self.h, self.log_path = app.reader, app.w, app.h, app.log_path
        self.slot, self.color = slot, COLORS[slot % len(COLORS)]
        self.text, self.strokes, self.cur, self.last_guesses = "", [], [], []
        self.pen, self.pen_votes, self.pen_up_at, self.smooth = False, 0, 0.0, None
        self.ctrl_gesture, self.ctrl_since, self.ctrl_fired = "rest", 0.0, False
        self.ctrl_cand, self.ctrl_cand_since, self.last_fire = "rest", 0.0, 0.0
        self.space_armed = False
        self.release_at, self.release_len = None, 0
        self.cur_t, self.pen_down_at, self.last_pt, self.practice = [], 0.0, None, False
        self.flash = None
        self.anchor, self.scale, self.pose_hands, self.last_seen = None, 0.1 * app.w, [], 0.0
        self.ctrl_on_left = True      # control hand is the one further left on screen (right-handed default)
        self.swap_votes = 0
        self.both_seen_at = 0.0
        self.last_tip = None
        self.pen_hand = self.ctrl_hand = None
        self.mode = ""

    @property
    def name(self):
        return f"P{self.slot + 1}"

    def step(self, hands, now):
        """hands: this person's 0-2 hands (21 points each) for this frame."""
        self.pen_hand = self.ctrl_hand = None
        want, pt = False, None
        if len(hands) >= 2:
            self.both_seen_at = now
            a, b = sorted(hands[:2], key=lambda p: p[0][0])            # left / right on screen
            ga = control_gesture(a, self.pen and self.ctrl_on_left)
            gb = control_gesture(b, self.pen and not self.ctrl_on_left)
            # whoever pinches is the control hand: swap roles if the other hand keeps pinching
            if (ga == "pen") != (gb == "pen") and (ga == "pen") != self.ctrl_on_left and not self.pen:
                self.swap_votes += 1
                if self.swap_votes >= 4:
                    self.ctrl_on_left, self.swap_votes = not self.ctrl_on_left, 0
            else:
                self.swap_votes = 0
            ctrl, pen, g = (a, b, ga) if self.ctrl_on_left else (b, a, gb)
            self.pen_hand, self.ctrl_hand = pen, ctrl
            want, pt = g == "pen", pen[8]
            self.control(g, now)
            self.mode = "two hands"
        elif len(hands) == 1:
            p = hands[0]
            if now - self.both_seen_at < 0.6:                        # the other hand blinked out
                is_pen = self.last_tip is not None and dist(p[8], self.last_tip) < 2 * self.scale
                if is_pen:
                    self.pen_hand, want, pt = p, self.pen, p[8]
                else:
                    self.ctrl_hand = p
                    g = control_gesture(p, self.pen)
                    want = g == "pen"
                    self.control(g, now)
            else:                                                    # really one hand: finger-up writes
                self.pen_hand, pt = p, p[8]
                want = classify_hand(p, False) == "draw"
                self.mode = "one hand"
        self.update_pen(want, pt, now)
        if pt is not None:
            self.last_tip = pt


class MultiWriter:
    def __init__(self, args):
        self.args = args
        self.reader = LetterReader()
        self.people = []
        self.orphans = []
        self.mirror, self.show_help, self.fps = True, True, 0.0
        self.log_path = APP_DIR / "text_strokes" / "letters_multi.jsonl"
        self.log_path.parent.mkdir(exist_ok=True)
        self.flash = None

    def line_y(self, frac):
        return int(frac * self.h)

    # ---- who is who ------------------------------------------------------------ #
    def match_people(self, poses, now):
        """Give every detected body a stable Person (nearest shoulders to last time)."""
        pairs = sorted(((dist(po["anchor"], pe.anchor), i, pe) for i, po in enumerate(poses)
                        for pe in self.people if pe.anchor is not None), key=lambda t: t[0])
        res, used = [None] * len(poses), set()
        for d, i, pe in pairs:
            if res[i] is None and id(pe) not in used and d < 0.35 * self.w:
                res[i] = pe
                used.add(id(pe))
        for i, po in enumerate(poses):
            if res[i] is not None:
                continue
            if len(self.people) < self.args.people:
                pe = Person(self, len(self.people))
                self.people.append(pe)
            else:                         # someone new: take over the slot of a person who left
                gone = [pe for pe in self.people if id(pe) not in used and now - pe.last_seen > 2.0]
                if not gone:
                    continue
                pe = min(gone, key=lambda q: dist(q.anchor, po["anchor"]) if q.anchor else 0)
            res[i] = pe
            used.add(id(pe))
        for po, pe in zip(poses, res):
            if pe is not None:
                pe.anchor, pe.scale, pe.pose_hands, pe.last_seen = po["anchor"], po["scale"], po["hands"], now

    def split_by_body(self, hands, now):
        live = [pe for pe in self.people if now - pe.last_seen < 0.5 and pe.pose_hands]
        costs = []
        for hi, h in enumerate(hands):
            for pe in live:
                d = min(min(dist(h[0], q), dist(h[9], q)) for q in pe.pose_hands)
                if d < max(0.9 * pe.scale, 0.06 * self.w):
                    costs.append((d, hi, pe))
        out, used = {id(pe): [] for pe in self.people}, set()
        for d, hi, pe in sorted(costs, key=lambda t: t[0]):
            if hi not in used and len(out[id(pe)]) < 2:
                out[id(pe)].append(hands[hi])
                used.add(hi)
        return out, [h for i, h in enumerate(hands) if i not in used]

    def split_by_section(self, hands):
        n = self.args.people
        while len(self.people) < n:
            self.people.append(Person(self, len(self.people)))
        out = {id(pe): [] for pe in self.people}
        orphans = []
        for h in hands:
            pe = self.people[min(n - 1, int(h[0][0] / self.w * n))]
            (out[id(pe)] if len(out[id(pe)]) < 2 else orphans).append(h)
        return out, orphans

    # ---- drawing ------------------------------------------------------------------ #
    def render(self, frame, now):
        img = frame.copy()
        Writer.draw_lines(self, img)
        if self.args.sections:
            for i in range(1, self.args.people):
                x = int(self.w * i / self.args.people)
                cv2.line(img, (x, 0), (x, self.h), (200, 200, 200), 1, cv2.LINE_AA)

        for h in self.orphans:
            for a, b in HAND_CONNECTIONS:
                cv2.line(img, tuple(map(int, h[a])), tuple(map(int, h[b])), (140, 140, 140), 1, cv2.LINE_AA)

        for pe in self.people:
            col = pe.color
            for s in pe.strokes + [pe.cur]:
                if len(s) == 1:
                    cv2.circle(img, tuple(map(int, s[0])), 6, col, -1, cv2.LINE_AA)
                elif len(s) > 1:
                    arr = np.array(s, np.int32).reshape(-1, 1, 2)
                    cv2.polylines(img, [arr], False, col, 9, cv2.LINE_AA)
                    cv2.polylines(img, [arr], False, (255, 255, 255), 3, cv2.LINE_AA)
            for hand, thick in ((pe.pen_hand, 3), (pe.ctrl_hand, 1)):
                if hand is not None:
                    for a, b in HAND_CONNECTIONS:
                        cv2.line(img, tuple(map(int, hand[a])), tuple(map(int, hand[b])), col, thick, cv2.LINE_AA)
            if pe.pen_hand is not None:
                c = tuple(map(int, pe.pen_hand[8]))
                cv2.circle(img, c, 9, col, -1 if pe.pen else 2, cv2.LINE_AA)
                if not pe.pen and pe.strokes:
                    k = min(1.0, (now - pe.pen_up_at) / COMMIT_DELAY)
                    cv2.ellipse(img, c, (22, 22), -90, 0, 360 * k, (120, 255, 120), 3, cv2.LINE_AA)
            if pe.ctrl_hand is not None and pe.ctrl_gesture in ("space", "delete") and not pe.ctrl_fired \
                    and not pe.pen and now > pe.hold_start():
                k = min(1.0, (now - pe.hold_start()) / HOLD_TIME)
                c = tuple(map(int, pe.ctrl_hand[9]))
                cv2.ellipse(img, c, (30, 30), -90, 0, 360 * k, col, 4, cv2.LINE_AA)
            if pe.anchor is not None and now - pe.last_seen < 0.5:
                x, y = int(pe.anchor[0]), int(pe.anchor[1] - 1.3 * pe.scale)
                text_box(img, pe.name, (x - 14, max(y, self.panel_h + 80)), 0.7, col, thick=2)

        # text panel: one row per person
        ph = self.panel_h
        img[0:ph] = (img[0:ph] * 0.25).astype(np.uint8)
        blink = "|" if int(now * 2) % 2 == 0 else " "
        for i, pe in enumerate(self.people):
            y = 34 + i * ROW_H
            away = now - pe.last_seen > 2.0 and not self.args.sections
            col = tuple(int(c * 0.55) for c in pe.color) if away else pe.color
            label = f"{pe.name}{' (away)' if away else ''}: "
            cv2.putText(img, label, (14, y), FONT, 0.8, col, 2, cv2.LINE_AA)
            x0 = 14 + cv2.getTextSize(label, FONT, 0.8, 2)[0][0]
            shown = pe.text.replace("\n", " ") + blink
            while len(shown) > 1 and cv2.getTextSize(shown, FONT, 1.0, 2)[0][0] > self.w - x0 - 260:
                shown = shown[1:]
            cv2.putText(img, shown, (x0, y), FONT, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            if pe.last_guesses:
                c, p = pe.last_guesses[0]
                cv2.putText(img, f"read '{c}' {p * 100:.0f}%", (self.w - 230, y), FONT, 0.55, col, 1, cv2.LINE_AA)
        if not self.people:
            cv2.putText(img, "Step into view: head, shoulders and both hands", (14, 34), FONT, 0.8,
                        (230, 230, 230), 2, cv2.LINE_AA)

        mode = "column per person" if self.args.sections else "body tracking"
        text_box(img, f"{len(self.people)}/{self.args.people} people | {mode} | {self.fps:4.1f} FPS",
                 (16, ph + 26), 0.5, (230, 230, 230))
        if self.orphans and not self.args.sections:
            text_box(img, "Grey hand = not matched to a person: step back so your shoulders are in view",
                     (16, ph + 58), 0.5, (170, 170, 170))
        if self.flash and now - self.flash[2] < 2.0:
            text_box(img, self.flash[0], (16, ph + 90), 0.55, self.flash[1])
        if self.show_help:
            lines = ["Each person: one index finger = pen.  Other hand: PINCH & hold = pen down,  "
                     "OPEN PALM = space,  TWO FINGERS = delete",
                     "Lift the pen ~1 s to finish a letter.  Keys: S save  C clear  M mirror  H help  Esc quit"]
            for i, ln in enumerate(lines):
                text_box(img, ln, (16, self.h - 16 - 28 * (len(lines) - 1 - i)), 0.46, (235, 235, 235))
        return img

    # ---- main loop ------------------------------------------------------------------ #
    def run(self):
        cap = cv2.VideoCapture(self.args.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("Could not open the webcam.")
        self.h, self.w = frame.shape[:2]
        self.panel_h = 14 + ROW_H * self.args.people
        hands_tracker = TwoHandTracker(num_hands=2 * self.args.people, min_conf=0.5)
        pose_tracker = None if self.args.sections else PoseTracker(self.args.people)
        print(f"Multi Writer is running ({self.w}x{self.h}). Press Esc in the window to quit.")

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, self.w, self.h)
        last, frame_no = time.time(), 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    continue
                now = time.time()
                frame_no += 1
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                hands = [p for _, p in hands_tracker.detect(frame)]
                if pose_tracker is not None:
                    if frame_no % 2 == 0:                     # bodies move slowly: every other frame
                        self.match_people(pose_tracker.detect(frame), now)
                    by_person, self.orphans = self.split_by_body(hands, now)
                else:
                    by_person, self.orphans = self.split_by_section(hands)
                for pe in self.people:
                    pe.step(by_person.get(id(pe), []), now)

                cv2.imshow(WINDOW, self.render(frame, now))
                self.fps = 0.9 * self.fps + 0.1 / max(time.time() - last, 1e-6)
                last = time.time()

                key = cv2.waitKeyEx(1)
                k = key & 0xFF if key != -1 else -1
                if k == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if k in (ord("s"), ord("S")):
                    self.save()
                elif k in (ord("c"), ord("C")):
                    for pe in self.people:
                        pe.text, pe.strokes, pe.cur, pe.last_guesses = "", [], [], []
                elif k in (ord("m"), ord("M")):
                    self.mirror = not self.mirror
                elif k in (ord("h"), ord("H")):
                    self.show_help = not self.show_help
        finally:
            cap.release()
            hands_tracker.close()
            if pose_tracker is not None:
                pose_tracker.close()
            cv2.destroyAllWindows()
            for pe in self.people:
                if pe.text.strip():
                    print(f"{pe.name}: {pe.text}")

    def save(self):
        folder = APP_DIR / "texts"
        folder.mkdir(exist_ok=True)
        path = folder / time.strftime("multi_%Y%m%d_%H%M%S.txt")
        path.write_text("\n".join(f"{pe.name}: {pe.text}" for pe in self.people), encoding="utf-8")
        self.flash = (f"Saved to texts\\{path.name}", (120, 255, 120), time.time())


def main():
    ap = argparse.ArgumentParser(description="Several people write in the air at once.")
    ap.add_argument("--people", type=int, default=3, choices=range(1, 5), help="how many people (1-4, default 3)")
    ap.add_argument("--sections", action="store_true", help="no body tracking: one screen column per person")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    MultiWriter(ap.parse_args()).run()


if __name__ == "__main__":
    main()
