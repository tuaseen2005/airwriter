"""
The heads-up display of Air Writer: a computer-terminal look drawn over the camera picture.

    - the camera is darkened and tinted, with scan lines, a faint grid and a vignette
    - your text is written large ON the screen, in a monospace font with a glow; every new letter
      "decodes" through random symbols before it settles
    - strokes glow like neon, the fingertip gets a targeting reticle
    - status readouts sit in the corners, and events scroll in a small log

Everything expensive (fonts, glow, grid) is drawn once and cached, so the camera keeps its frame rate.
"""
import math
import os
import random
import time
from collections import OrderedDict, deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# colours (BGR)
CYAN = (255, 232, 64)
CYAN_DIM = (150, 125, 30)
CYAN_FAINT = (70, 55, 12)
GREEN = (130, 255, 80)
AMBER = (40, 185, 255)
RED = (90, 80, 255)
WHITE = (255, 255, 255)
GREY = (175, 170, 160)

FONT_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
GLITCH = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789#$%&@*+=?"
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

_fonts = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        names = ["consolab.ttf", "CascadiaMono.ttf", "lucon.ttf"] if bold else ["consola.ttf", "lucon.ttf"]
        for name in names:
            try:
                _fonts[key] = ImageFont.truetype(str(FONT_DIR / name), size)
                break
            except OSError:
                continue
        else:
            _fonts[key] = ImageFont.load_default(size)
    return _fonts[key]


class Sprite:
    """A piece of text drawn once with PIL (optionally glowing), kept as premultiplied BGR + alpha."""

    def __init__(self, text, size, color, bold=False, glow=0):
        f = font(size, bold)
        ascent, descent = f.getmetrics()
        self.width = f.getlength(text)
        self.pad = pad = int(glow * 3) + 3
        w = int(math.ceil(self.width)) + 2 * pad + 4
        h = ascent + descent + 2 * pad
        rgb = (color[2], color[1], color[0])
        core_rgb = tuple(int(c + (255 - c) * 0.30) for c in rgb) if glow else rgb
        core = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(core).text((pad, pad + ascent), text, font=f, fill=core_rgb + (255,), anchor="ls")
        if glow:
            halo = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(halo).text((pad, pad + ascent), text, font=f, fill=rgb + (255,), anchor="ls")
            halo = halo.filter(ImageFilter.GaussianBlur(glow))
            a = np.asarray(halo).astype(np.float32)
            a[..., 3] = np.clip(a[..., 3] * 1.7, 0, 255)
            core = Image.alpha_composite(Image.fromarray(a.astype(np.uint8)), core)
        arr = np.asarray(core).astype(np.float32) / 255.0
        self.a = arr[..., 3:4]
        self.rgb = arr[..., [2, 1, 0]] * self.a          # premultiplied
        self.ascent = ascent


class Sprites:
    """Cache of drawn texts with a memory budget: texts used every frame stay, one-off texts
    (the clock, coordinates, old versions of your text line) are dropped, least recently used first."""

    def __init__(self, budget_mb=64):
        self.cache = OrderedDict()
        self.budget, self.used = budget_mb * 1_000_000, 0

    def get(self, text, size, color, bold=False, glow=0):
        key = (text, size, color, bold, glow)
        sp = self.cache.get(key)
        if sp is not None:
            self.cache.move_to_end(key)
            return sp
        sp = self.cache[key] = Sprite(text, size, color, bold, glow)
        sp.nbytes = sp.a.nbytes + sp.rgb.nbytes
        self.used += sp.nbytes
        while self.used > self.budget and len(self.cache) > 1:
            _, old = self.cache.popitem(last=False)
            self.used -= old.nbytes
        return sp


def blit(img, sp, x, y, alpha=1.0):
    """Draw a sprite with its text baseline starting at (x, y)."""
    x0, y0 = int(round(x)) - sp.pad, int(round(y)) - sp.pad - sp.ascent
    h, w = sp.a.shape[:2]
    ih, iw = img.shape[:2]
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + w, iw), min(y0 + h, ih)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    sx, sy = cx0 - x0, cy0 - y0
    a = sp.a[sy:sy + cy1 - cy0, sx:sx + cx1 - cx0]
    rgb = sp.rgb[sy:sy + cy1 - cy0, sx:sx + cx1 - cx0]
    if alpha < 1.0:
        a, rgb = a * alpha, rgb * alpha
    region = img[cy0:cy1, cx0:cx1].astype(np.float32) * (1.0 / 255)
    img[cy0:cy1, cx0:cx1] = np.clip((rgb + region * (1 - a)) * 255, 0, 255).astype(np.uint8)


def brackets(img, x0, y0, x1, y1, color, length=18, thick=2):
    for (x, y, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(img, (x, y), (x + dx * length, y), color, thick, cv2.LINE_AA)
        cv2.line(img, (x, y), (x, y + dy * length), color, thick, cv2.LINE_AA)


def darken(img, x0, y0, x1, y1, keep=0.35):
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(img.shape[1], x1), min(img.shape[0], y1)
    if x0 < x1 and y0 < y1:
        img[y0:y1, x0:x1] = cv2.convertScaleAbs(img[y0:y1, x0:x1], alpha=keep)


class HUD:
    def __init__(self, w, h, lines):
        """lines: dict of guide line heights in pixels: top, mid (or None), base."""
        self.w, self.h, self.lines = w, h, lines
        self.sp = Sprites()
        self.char_times, self.prev_text = [], None
        self.log = deque(maxlen=4)
        self.last_flash = self.last_result = None
        self.t0 = time.time()
        self.fps_shown, self.fps_at = 0, 0.0
        self._last_cam = None
        self.big = 60                                    # main text size
        self.adv = font(self.big, True).getlength("M")
        self._build_static()
        for msg in ("HAND TRACKER ............ ONLINE", "LETTER NETWORK .......... LOADED",
                    "RAISE YOUR INDEX FINGER TO WRITE"):
            self.add_log(msg, CYAN)

    # ---- static layers (built once) ---------------------------------------- #
    def _build_static(self):
        w, h = self.w, self.h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        vignette = np.clip(1.15 - 0.45 * r ** 2, 0.35, 1.0)
        scan = np.where((np.arange(h) % 3) == 0, 0.78, 1.0)[:, None]
        self.mask = np.repeat((0.52 * vignette * scan * 255)[..., None], 3, 2).astype(np.uint8)

        layer = np.zeros((h, w, 3), np.uint8)
        layer[:] = (14, 7, 0)                                       # blue-ish tint
        for x in range(0, w, 64):
            cv2.line(layer, (x, 0), (x, h), (34, 26, 6), 1)
        for y in range(0, h, 64):
            cv2.line(layer, (0, y), (w, y), (34, 26, 6), 1)
        for x in range(0, w, 64):
            for y in range(0, h, 64):
                cv2.line(layer, (x - 3, y), (x + 3, y), (80, 64, 14), 1)
                cv2.line(layer, (x, y - 3), (x, y + 3), (80, 64, 14), 1)
        # writing zone
        top, base, mid = self.lines["top"], self.lines["base"], self.lines.get("mid")
        zx0, zx1 = int(0.04 * w), int(0.96 * w)
        for y, label in ((top, "CAP HEIGHT"), (base, "BASELINE")):
            for x in range(zx0, zx1, 14):
                cv2.line(layer, (x, y), (x + 7, y), (110, 90, 22), 1, cv2.LINE_AA)
            blit(layer, self.sp.get(label, 13, CYAN_DIM), zx1 - 95, y - 6)
        if mid:
            for x in range(zx0, zx1, 22):
                cv2.line(layer, (x, mid), (x + 5, mid), (70, 56, 14), 1, cv2.LINE_AA)
        brackets(layer, zx0, top - 14, zx1, base + 22, CYAN_DIM, 26, 2)
        blit(layer, self.sp.get("INPUT ZONE", 13, CYAN_DIM), zx0 + 12, top + 20)
        # screen corners
        brackets(layer, 8, 8, w - 9, h - 9, CYAN_DIM, 34, 2)
        self.static = layer

    # ---- events ---------------------------------------------------------------- #
    def add_log(self, msg, color=GREY):
        self.log.append((time.time(), msg, color))

    def _track_text(self, text, guesses, now):
        prev = self.prev_text
        if text == prev:
            return
        if prev is None:                                   # first look: existing text is not "new"
            self.char_times, self.prev_text = [0.0] * len(text), text
            return
        n = 0
        while n < min(len(text), len(prev)) and text[n] == prev[n]:
            n += 1
        self.char_times = self.char_times[:n] + [now] * (len(text) - n)
        new = text[n:]
        if new.strip() and guesses:
            c, p = guesses[0]
            self.add_log(f"READ '{c}'  CONFIDENCE {p * 100:.0f}%", GREEN if p > 0.6 else AMBER)
        elif new == "\n":
            self.add_log("NEW LINE", GREEN)
        elif new and not new.strip():
            self.add_log("SPACE", GREEN)
        elif len(text) < len(prev):
            self.add_log(f"DELETED '{prev[len(text):]}'", RED)
        self.prev_text = text

    # ---- main draw ---------------------------------------------------------------- #
    def render(self, wr, frame, hand, cursor):
        now = time.time()
        w, h = self.w, self.h
        if frame is None:
            img = np.full((h, w, 3), 18, np.uint8)
        else:
            img = cv2.multiply(frame, self.mask, scale=1 / 255)
        img = cv2.add(img, self.static)

        if wr.flash is not None and wr.flash is not self.last_flash:
            self.last_flash = wr.flash
            self.add_log(wr.flash[0].upper(), wr.flash[1])
        if getattr(wr, "result", None) is not None and wr.result is not self.last_result:
            self.last_result = wr.result
            self.add_log(wr.result[0].upper(), wr.result[1])
        self._track_text(wr.text, wr.last_guesses, now)

        if wr.practice:
            self._practice_box(img, wr, now)
        else:
            self._text_box(img, wr, now)
        self._strokes(img, wr)
        self._hand(img, wr, hand, cursor, now)
        self._corners(img, wr, now)
        self._camera_alert(img, wr, now)
        return img

    def _camera_alert(self, img, wr, now):
        state = getattr(wr, "camera_state", "live")
        if state != self._last_cam:
            if self._last_cam is not None:
                msg = {"live": ("CAMERA ONLINE", GREEN), "lost": ("CAMERA SIGNAL LOST - RECONNECTING", RED),
                       "missing": ("NO CAMERA FOUND - RETRYING", RED),
                       "connecting": ("CONNECTING TO CAMERA", AMBER)}.get(state)
                if msg:
                    self.add_log(*msg)
            self._last_cam = state
        if state in ("live", "mouse"):
            return
        title, lines, col = {
            "connecting": ("CONNECTING TO CAMERA", ["STARTING THE WEBCAM..."], AMBER),
            "missing": ("NO CAMERA FOUND", ["CONNECT A WEBCAM, OR CLOSE THE APP USING IT.",
                                            "RETRYING AUTOMATICALLY. YOU CAN WRITE WITH THE MOUSE MEANWHILE."], RED),
            "lost": ("CAMERA SIGNAL LOST", ["THE WEBCAM STOPPED SENDING PICTURES.",
                                            "RECONNECTING AUTOMATICALLY. YOUR TEXT IS SAFE."], RED),
        }.get(state, ("CAMERA " + state.upper(), [], AMBER))
        w, h = self.w, self.h
        x0, x1 = int(0.22 * w), int(0.78 * w)
        y0 = int(0.42 * h)
        y1 = y0 + 70 + 26 * len(lines)
        darken(img, x0, y0, x1, y1, 0.25)
        blink = int(now * 2) % 2 == 0
        brackets(img, x0, y0, x1, y1, col if blink else CYAN_DIM, 22, 2)
        sp = self.sp.get(("[!] " if blink else "    ") + title, 26, col, True, 4)
        blit(img, sp, (w - sp.width) / 2, y0 + 42)
        for i, line in enumerate(lines):
            s = self.sp.get(line, 15, GREY)
            blit(img, s, (w - s.width) / 2, y0 + 74 + 26 * i)

    # ---- the text, written on the screen ------------------------------------------ #
    def _box(self, img, title, right=""):
        w, h = self.w, self.h
        x0, y0, x1, y1 = int(0.06 * w), 40, int(0.94 * w), 40 + 172
        darken(img, x0, y0, x1, y1, 0.42)
        brackets(img, x0, y0, x1, y1, CYAN, 22, 2)
        cv2.line(img, (x0 + 30, y0), (x0 + 30 + 120, y0), CYAN, 1, cv2.LINE_AA)
        blit(img, self.sp.get(title, 14, CYAN, True), x0 + 16, y0 + 22)
        if right:
            sp = self.sp.get(right, 14, CYAN_DIM)
            blit(img, sp, x1 - 16 - sp.width, y0 + 22)
        return x0, y0, x1, y1

    def _text_box(self, img, wr, now):
        text = wr.text
        x0, y0, x1, y1 = self._box(img, "OUTPUT // TEXT", f"CHARS {len(text):03d}   LINES {text.count(chr(10)) + 1:02d}")
        prefix = self.sp.get(">", self.big, CYAN_DIM, True)
        left = x0 + 26 + prefix.width + 14
        cols = max(8, int((x1 - 26 - left) / self.adv) - 1)
        # wrap into lines of `cols` characters, remembering where each character came from
        rows, row = [], []
        for i, ch in enumerate(text):
            if ch == "\n":
                rows.append(row)
                row = []
                continue
            row.append(i)
            if len(row) > cols:                      # wrap at the last space, like a text editor
                cut = max((k for k, j in enumerate(row) if text[j] == " "), default=0)
                if cut > 0:
                    rows.append(row[:cut])
                    row = row[cut + 1:]
                else:
                    rows.append(row[:-1])
                    row = row[-1:]
        rows.append(row)
        shown = rows[-2:]
        baselines = [y0 + 96, y0 + 158] if len(shown) == 2 else [y0 + 124]
        for r, (idxs, by) in enumerate(zip(shown, baselines)):
            blit(img, prefix, x0 + 26, by)
            # settled letters at the start of the row: one cached image for all of them
            ages = [now - (self.char_times[i] if i < len(self.char_times) else 0) for i in idxs]
            n_settled = 0
            while n_settled < len(idxs) and ages[n_settled] >= 0.8:
                n_settled += 1
            if n_settled:
                run = "".join(text[i] for i in idxs[:n_settled])
                blit(img, self.sp.get(run, self.big, CYAN, True, 5), left, by)
            for k, i in enumerate(idxs):
                if k < n_settled:
                    continue
                ch = text[i]
                if ch == " ":
                    continue
                age = ages[k]
                x = left + k * self.adv
                if age < 0.32:                                   # decoding
                    rnd = random.Random(i * 1000 + int(now * 24))
                    sp = self.sp.get(rnd.choice(GLITCH), self.big, WHITE, True, 5)
                elif age < 0.8:                                  # just settled: hot
                    sp = self.sp.get(ch, self.big, WHITE, True, 9)
                else:
                    sp = self.sp.get(ch, self.big, CYAN, True, 5)
                blit(img, sp, x, by)
            if r == len(shown) - 1 and int(now * 2.2) % 2 == 0:  # block cursor
                cx = int(left + len(idxs) * self.adv)
                cv2.rectangle(img, (cx + 3, by - int(self.big * 0.62)), (cx + int(self.adv * 0.72), by + 4), CYAN, -1)
        if not text:
            blit(img, self.sp.get("WRITE A LETTER IN THE INPUT ZONE...", 20, CYAN_DIM),
                 left + self.adv + 16, baselines[0] - 14)
        if wr.last_guesses:                                   # in the header row
            c, p = wr.last_guesses[0]
            info = f"LAST READ '{c}' {p * 100:3.0f}%"
            alts = "   ".join(f"[{i + 1}] {a} {q * 100:.0f}%" for i, (a, q) in enumerate(wr.last_guesses[1:], 1))
            sp = self.sp.get(info, 14, GREEN if p > 0.6 else AMBER, True)
            blit(img, sp, x0 + 250, y0 + 22)
            blit(img, self.sp.get("ALT " + alts + "  (KEYS 1-3)", 14, CYAN_DIM), x0 + 250 + sp.width + 24, y0 + 22)

    def _practice_box(self, img, wr, now):
        total = wr.practice_count()
        x0, y0, x1, y1 = self._box(img, "TRAINING MODE // WRITE THE TARGET LETTER", f"STORED SAMPLES {total:04d}")
        blit(img, self.sp.get("TARGET", 22, CYAN_DIM, True), x0 + 40, y0 + 108)
        sp = self.sp.get(wr.prompt or "?", 104, CYAN, True, 8)
        blit(img, sp, x0 + 150, y0 + 140)
        cv2.rectangle(img, (x0 + 136, y0 + 40), (x0 + 150 + int(sp.width) + 14, y0 + 160), CYAN_DIM, 1, cv2.LINE_AA)
        stats = [f"SESSION  {wr.practice_done:03d}", f"MATCHED  {wr.practice_right:03d}",
                 f"RATE     {100 * wr.practice_right / max(wr.practice_done, 1):3.0f}%"]
        for i, s in enumerate(stats):
            blit(img, self.sp.get(s, 18, CYAN), x1 - 260, y0 + 70 + i * 30)
        res = getattr(wr, "result", None)
        if res and now - res[2] < 3.5:
            ok = res[1] == (120, 255, 120)
            tag = "[ OK ]" if ok else "[MISS]"
            blit(img, self.sp.get(f"{tag} {res[0].upper()}", 18, GREEN if ok else AMBER, True), x0 + 360, y0 + 108)
        blit(img, self.sp.get("PALM = SKIP    THUMB = REDO LAST    P = EXIT TRAINING", 14, CYAN_DIM), x0 + 360, y1 - 14)

    # ---- strokes, hand, reticle ---------------------------------------------------- #
    def _strokes(self, img, wr):
        strokes = [s for s in wr.strokes + [wr.cur] if len(s)]
        if not strokes:
            return
        h, w = img.shape[:2]
        # glow: drawn small, blurred, then added on top (cheap)
        pts = np.vstack([np.asarray(s, np.float32).reshape(-1, 2) for s in strokes])
        x0, y0 = (pts.min(0) - 40).astype(int).clip(0)
        x1, y1 = np.minimum(pts.max(0) + 40, [w, h]).astype(int)
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            glow = np.zeros(((y1 - y0) // 4 + 1, (x1 - x0) // 4 + 1, 3), np.uint8)
            for s in strokes:
                q = ((np.asarray(s, np.float32) - (x0, y0)) / 4).astype(np.int32).reshape(-1, 1, 2)
                if len(q) == 1:
                    cv2.circle(glow, tuple(q[0, 0]), 3, CYAN, -1)
                else:
                    cv2.polylines(glow, [q], False, CYAN, 4, cv2.LINE_AA)
            glow = cv2.GaussianBlur(glow, (0, 0), 3)
            glow = cv2.resize(glow, (x1 - x0, y1 - y0))
            img[y0:y1, x0:x1] = cv2.add(img[y0:y1, x0:x1], glow)
        for s in strokes:
            q = np.asarray(s, np.int32).reshape(-1, 1, 2)
            live = s is wr.cur
            if len(q) == 1:
                cv2.circle(img, tuple(q[0, 0]), 6, WHITE, -1, cv2.LINE_AA)
            else:
                cv2.polylines(img, [q], False, CYAN, 5, cv2.LINE_AA)
                cv2.polylines(img, [q], False, WHITE, 2 if live else 1, cv2.LINE_AA)

    def _hand(self, img, wr, hand, cursor, now):
        if hand is not None:
            pts = [tuple(int(v) for v in p[:2]) for p in hand]
            for a, b in HAND_LINKS:
                cv2.line(img, pts[a], pts[b], CYAN_DIM, 1, cv2.LINE_AA)
            for i, p in enumerate(pts):
                cv2.circle(img, p, 3 if i % 4 == 0 else 2, CYAN, -1, cv2.LINE_AA)
            # hold gestures (space / delete / caps)
            g = wr.ctrl_gesture
            showing = g in ("space", "delete", "caps") and not wr.ctrl_fired and not wr.pen \
                and now > wr.hold_start() \
                and (g == "delete" or (g == "space" and (wr.space_armed or wr.practice))
                     or (g == "caps" and not wr.practice and not wr.capitals_only))
            if showing:
                from air_writer import HOLD_TIME
                k = min(1.0, (now - wr.hold_start()) / HOLD_TIME)
                col = {"space": GREEN, "delete": RED, "caps": AMBER}[g]
                name = {"space": "SKIP" if wr.practice else "SPACE", "delete": "REDO" if wr.practice else "DELETE",
                        "caps": "CASE"}[g]
                c = pts[9]
                cv2.circle(img, c, 48, CYAN_FAINT, 1, cv2.LINE_AA)
                cv2.ellipse(img, c, (48, 48), -90, 0, 360 * k, col, 4, cv2.LINE_AA)
                blit(img, self.sp.get(f"{name} {int(k * 100):3d}%", 16, col, True, 3), c[0] - 45, c[1] + 76)

        if cursor is not None:
            c = (int(cursor[0]), int(cursor[1]))
            col = GREEN if wr.pen else CYAN
            cv2.circle(img, c, 15, col, 1, cv2.LINE_AA)
            for ang in (0, 90, 180, 270):
                a = math.radians(ang)
                cv2.line(img, (int(c[0] + 19 * math.cos(a)), int(c[1] + 19 * math.sin(a))),
                         (int(c[0] + 27 * math.cos(a)), int(c[1] + 27 * math.sin(a))), col, 2, cv2.LINE_AA)
            spin = (now * 140) % 360
            cv2.ellipse(img, c, (22, 22), spin, 0, 55, col, 2, cv2.LINE_AA)
            cv2.ellipse(img, c, (22, 22), spin + 180, 0, 55, col, 2, cv2.LINE_AA)
            if wr.pen:
                cv2.circle(img, c, 5, col, -1, cv2.LINE_AA)
            else:
                cv2.circle(img, c, 2, col, -1, cv2.LINE_AA)
            blit(img, self.sp.get(f"X{c[0]:04d} Y{c[1]:04d}", 12, CYAN_DIM), c[0] + 30, c[1] - 22)
            if not wr.pen and wr.strokes:                    # countdown until the letter is read
                from air_writer import COMMIT_DELAY
                k = min(1.0, (now - wr.pen_up_at) / COMMIT_DELAY)
                cv2.ellipse(img, c, (34, 34), -90, 0, 360 * k, AMBER, 3, cv2.LINE_AA)
                blit(img, self.sp.get("ANALYZING", 13, AMBER, True), c[0] + 30, c[1] + 46)

    # ---- corner readouts ------------------------------------------------------------- #
    def _corners(self, img, wr, now):
        w, h = self.w, self.h
        blit(img, self.sp.get("AIR//WRITER", 17, CYAN, True, 3), 22, 28)
        blit(img, self.sp.get("v2.0  NEURAL HANDWRITING INTERFACE", 13, CYAN_DIM), 150, 28)
        if now - self.fps_at > 0.5:
            self.fps_shown, self.fps_at = int(round(wr.fps)), now
        right = f"FPS {self.fps_shown:02d}   {time.strftime('%H:%M:%S')}"
        sp = self.sp.get(right, 14, CYAN_DIM)
        blit(img, sp, w - 24 - sp.width, 28)

        # status panel, bottom right
        pen = ("DOWN", GREEN) if wr.pen else ("UP", CYAN_DIM)
        mode = "TRAINING" if wr.practice else ("MOUSE" if wr.mode == "mouse" else "WRITE")
        case = "CAPITALS" if (wr.capitals_only or wr.caps) else "small"
        rows = [("PEN", pen[0], pen[1]), ("GESTURE", str(wr.gesture).upper(), CYAN),
                ("MODE", mode, CYAN), ("CASE", case, CYAN)]
        px0, py0 = w - 250, h - 62 - 22 * (len(rows) - 1)
        darken(img, px0 - 14, py0 - 22, w - 18, h - 44, 0.5)
        brackets(img, px0 - 14, py0 - 22, w - 18, h - 44, CYAN_DIM, 12, 1)

        # watermark, bottom right corner
        mark = self.sp.get("Tuaseen Builds", 15, CYAN, True, 2)
        blit(img, mark, w - 46 - mark.width, h - 18, 0.75)
        cv2.line(img, (int(w - 46 - mark.width - 46), h - 23), (int(w - 46 - mark.width - 12), h - 23),
                 CYAN_DIM, 1, cv2.LINE_AA)
        for i, (k, v, col) in enumerate(rows):
            y = py0 + i * 22
            blit(img, self.sp.get(f"{k:<9}", 15, CYAN_DIM), px0, y)
            blit(img, self.sp.get(v, 15, col, True), px0 + 100, y)
        if wr.pen:
            cv2.circle(img, (px0 + 180, py0 - 5), 5, GREEN, -1, cv2.LINE_AA)

        # event log, bottom left
        lx, ly = 24, h - 28
        for i, (t, msg, col) in enumerate(reversed(self.log)):
            age = now - t
            alpha = 1.0 if age < 5 else max(0.0, 1 - (age - 5) / 3)
            if alpha <= 0:
                continue
            blit(img, self.sp.get(f"> {msg[:62]}", 14, col), lx, ly - i * 21, alpha * (1 - 0.15 * i))

        # gesture hints, just under the writing zone
        if wr.show_help:
            hint = "INDEX UP = WRITE  |  FOLD = LIFT  |  PALM = SPACE  |  THUMB OUT = DELETE  |  F = FULL SCREEN  |  H = HIDE"
            sp = self.sp.get(hint, 13, CYAN_DIM)
            blit(img, sp, (w - sp.width) / 2, self.lines["base"] + 46)
