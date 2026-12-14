"""
Letter recogniser for air writing: a small CNN trained on EMNIST "balanced".

EMNIST balanced has 47 classes: digits, A-Z, and the lowercase letters whose shape
differs from the capital (a b d e f g h n q r t). Look-alike pairs such as C/c, O/o,
S/s, X/x are ONE class there, so for those the app decides upper or lower case from
how high the letter reaches on the on-screen writing lines (see decide_case).

Air strokes are turned into 28x28 images the same way EMNIST images were made:
letter centred in a square, aspect ratio kept, 2 px border, white ink on black.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from paths import APP_DIR  # noqa: E402
MODEL_PATH = APP_DIR / "models" / "letters_cnn.pt"            # the model the app uses
BASE_MODEL_PATH = APP_DIR / "models" / "letters_cnn_base.pt"  # trained on EMNIST only (before fine-tuning)

BALANCED = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")   # EMNIST label order
LETTER_IDX = [i for i, ch in enumerate(BALANCED) if ch.isalpha()]      # we only want letters
LETTERS = [BALANCED[i] for i in LETTER_IDX]                            # 37 letter classes
MERGED = set("CIJKLMOPSUVWXYZ")    # one class covers both cases -> decided by size/position

STROKE_WIDTH = 0.085   # pen thickness relative to the letter's longest side (matches EMNIST ink)


class LetterNet(nn.Module):
    def __init__(self, n_classes=len(LETTERS)):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))   # 28 -> 3
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 3 * 3, 256),
                                  nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


# --------------------------------------------------------------------------- #
# strokes -> 28x28 image
# --------------------------------------------------------------------------- #
def render_strokes(strokes, size=28, width_scale=1.0):
    """Draw a letter made of one or more strokes as an EMNIST-style image (float 0..1)."""
    strokes = [np.asarray(s, np.float64).reshape(-1, 2) for s in strokes if len(s)]
    if not strokes:
        return np.zeros((size, size), np.float32)
    pts = np.vstack(strokes)
    mn, mx = pts.min(0), pts.max(0)
    longest = max(float((mx - mn).max()), 1.0)
    S = size * 4                       # draw big, then shrink (smooth edges)
    inner = S * (size - 4) / size      # 2 px border on each side at 28x28
    scale = inner / longest
    offset = (S - (mx - mn) * scale) / 2 - mn * scale
    canvas = np.zeros((S, S), np.uint8)
    width = max(2, int(round(STROKE_WIDTH * width_scale * inner)))
    for s in strokes:
        q = np.round((s * scale + offset) * 16).astype(np.int32)
        if len(q) == 1 or np.abs(q - q[0]).max() < 16 * 2:          # a dot (i, j)
            c = tuple(int(v) for v in q.mean(0).round())
            cv2.circle(canvas, c, int(width * 0.7 * 16), 255, -1, cv2.LINE_AA, shift=4)
        else:
            cv2.polylines(canvas, [q.reshape(-1, 1, 2)], False, 255, width, cv2.LINE_AA, shift=4)
    canvas = cv2.GaussianBlur(canvas, (0, 0), 2.0)
    img = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    return img / max(img.max(), 1.0)


# --------------------------------------------------------------------------- #
# cleaning air strokes
# --------------------------------------------------------------------------- #
def clean_strokes(strokes):
    """Even point spacing + a light smoothing, so tracking jitter doesn't look like ink."""
    arrs = [np.asarray(s, np.float64).reshape(-1, 2) for s in strokes if len(s)]
    if not arrs:
        return arrs
    allp = np.vstack(arrs)
    step = max(float((allp.max(0) - allp.min(0)).max()) / 48.0, 0.5)
    out = []
    for s in arrs:
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))] if len(s) > 1 else np.zeros(1)
        if len(s) < 3 or d[-1] < step * 2:
            out.append(s)
            continue
        t = np.linspace(0, d[-1], max(int(d[-1] / step), 4))
        r = np.stack([np.interp(t, d, s[:, 0]), np.interp(t, d, s[:, 1])], 1)
        if len(r) >= 5:
            pad = np.vstack([r[:1], r[:1], r, r[-1:], r[-1:]])
            r = np.stack([np.convolve(pad[:, k], np.ones(5) / 5, "valid") for k in range(2)], 1)
        out.append(r)
    return out


def trim_strokes(strokes, a, b):
    """Cut a fraction a off the start and b off the end of every longer stroke (lead-in / tail hooks)."""
    out = []
    for s in strokes:
        size = float((s.max(0) - s.min(0)).max()) if len(s) else 0.0
        closed = len(s) >= 2 and np.hypot(*(s[0] - s[-1])) < 0.25 * size   # o, O, 0: trimming opens them
        if len(s) < 8 or closed:
            out.append(s)
            continue
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]
        keep = (d >= a * d[-1]) & (d <= (1 - b) * d[-1])
        out.append(s[keep] if keep.sum() >= 4 else s)
    return out


VIEW_TRIMS = [(0, 0), (0.05, 0), (0, 0.05), (0.05, 0.05)]


# --------------------------------------------------------------------------- #
# case of look-alike letters
# --------------------------------------------------------------------------- #
def class_of(ch):
    """Network class for a written letter: i/I/l are all 'a straight line' (I), and look-alike
    small letters (c, o, s, ...) share the capital's class."""
    if ch in "iIl":
        return LETTERS.index("I")
    if ch.upper() in MERGED:
        return LETTERS.index(ch.upper())
    return LETTERS.index(ch)


def decide_case(ch, top_frac, prev_char=""):
    """
    ch       : the network's answer (for merged classes it is the capital)
    top_frac : where the top of the letter is on the writing lines:
               0 = top line, 0.5 = middle line, 1 = baseline
    """
    if ch not in MERGED:
        return ch
    tall = top_frac < 0.3                       # reaches (nearly) the top line
    if ch == "I":                               # a plain vertical line
        if not tall:
            return "i"
        return "l" if prev_char.isalpha() and prev_char.islower() else "I"
    return ch if tall else ch.lower()


def _is_upright_line(strokes):
    """True for a thin, roughly vertical mark (I, l, or i with its dot)."""
    arrays = [np.asarray(s, np.float32).reshape(-1, 2) for s in strokes]
    main = max(arrays, key=lambda a: float(np.ptp(a, axis=0).max()) if len(a) > 1 else 0.0)
    if len(main) < 2:
        return False
    size = float(np.ptp(main, axis=0).max())
    # any other stroke must be just a dot (the i-dot), not a bar like in H or t
    if any(a is not main and len(a) > 1 and float(np.ptp(a, axis=0).max()) > 0.25 * size for a in arrays):
        return False
    _, (w, h), _ = cv2.minAreaRect(main.reshape(-1, 1, 2))
    if max(w, h) < 1e-6 or min(w, h) / max(w, h) > 0.2:
        return False
    evals, evecs = np.linalg.eigh(np.cov((main - main.mean(0)).T))
    vx, vy = evecs[:, np.argmax(evals)]
    return np.degrees(np.arctan2(abs(vx), abs(vy))) < 30        # within 30 degrees of vertical


def _has_dot(strokes):
    """True if one stroke is a tiny mark next to a bigger one (the dot of i or j)."""
    arrays = [np.asarray(s, np.float32).reshape(-1, 2) for s in strokes]
    if len(arrays) < 2:
        return False
    sizes = [float(np.ptp(a, axis=0).max()) if len(a) > 1 else 0.0 for a in arrays]
    return min(sizes) < 0.2 * max(sizes)


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #
class LetterReader:
    def __init__(self, path=MODEL_PATH):
        if not Path(path).exists():
            raise FileNotFoundError(f"No trained model at {path}. Run:  python train_letters.py")
        torch.set_num_threads(2)
        self.net = LetterNet()
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
        self.net.eval()

    @classmethod
    def from_net(cls, net):
        reader = cls.__new__(cls)
        reader.net = net.eval()
        return reader

    @torch.no_grad()
    def probs(self, strokes):
        """Class probabilities, averaged over a few trims of the stroke ends."""
        cleaned = clean_strokes(strokes)
        x = torch.from_numpy(np.stack([render_strokes(trim_strokes(cleaned, a, b)) for a, b in VIEW_TRIMS]))
        return torch.softmax(self.net(x[:, None]), dim=1).mean(0).numpy()

    @torch.no_grad()
    def read_letter(self, strokes, caps, k=3, capitals_only=False):
        """Which LETTER was written (a and A count as the same), in the case the user chose.
        capitals_only: the writer only writes capitals, so small-letter shapes are left out.
        Returns [(char, probability), ...] best first (k entries)."""
        p = self.probs(strokes)
        letters = {}
        for i, prob in enumerate(p):
            if capitals_only and not LETTERS[i].isupper():
                continue
            key = LETTERS[i].upper()
            letters[key] = letters.get(key, 0.0) + float(prob)
        if capitals_only:
            total = sum(letters.values()) or 1.0
            letters = {c: v / total for c, v in letters.items()}
        # a plain upright line is I / l / i (EMNIST files the plain line "l" under L)
        if max(letters, key=letters.get) == "L" and _is_upright_line(strokes):
            letters["I"] = max(letters["I"], letters["L"] + 1e-3)
        ranked = sorted(letters.items(), key=lambda kv: -kv[1])
        has_dot = _has_dot(strokes)
        out = []
        for ch, prob in ranked:
            if not caps:
                ch = ("i" if has_dot else "l") if ch == "I" else ch.lower()
            if all(ch != c for c, _ in out):          # I and L can both become "l"
                out.append((ch, prob))
            if len(out) == k:
                break
        return out

    @torch.no_grad()
    def read(self, strokes, top_frac=0.0, prev_char="", k=3):
        """Returns [(char, probability), ...] best first (k entries); case from the writing lines."""
        p = self.probs(strokes)
        order = list(np.argsort(-p)[:k])
        # A tall thin stroke is I / l / i. EMNIST files the plain line "l" under L,
        # so the network says "L" for it: move "I" to the front instead.
        if LETTERS[order[0]] == "L" and _is_upright_line(strokes):
            i_idx = LETTERS.index("I")
            order = [i_idx] + [i for i in order if i != i_idx][:k - 1]
            p = p.copy()
            p[i_idx] = max(p[i_idx], p[order[1]] if len(order) > 1 else 0.0, 0.5)
        return [(decide_case(LETTERS[i], top_frac, prev_char), float(p[i])) for i in order]
