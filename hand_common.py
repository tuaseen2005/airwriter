"""
Hand-tracking helpers for Air Writer (air_writer.py, multi_writer.py): the MediaPipe hand model
(downloaded on first start), the hand skeleton, distances, a simple gesture classifier and the
shaded text box.
"""
import math
import urllib.request

import cv2
import numpy as np

from paths import APP_DIR

MODEL_PATH = APP_DIR / "models" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
FONT = cv2.FONT_HERSHEY_SIMPLEX

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def ensure_model():
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the MediaPipe hand model (~7.5 MB, one time only)...")
    tmp = MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.replace(MODEL_PATH)
    print("Saved to", MODEL_PATH)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def classify_hand(p, was_pinching):
    """Turn 21 landmarks into a gesture name."""
    palm = max(dist(p[0], p[9]), 1e-6)
    pinch = dist(p[4], p[8]) / palm
    if pinch < (0.45 if was_pinching else 0.30):
        return "pinch"
    up = [dist(p[0], p[tip]) > dist(p[0], p[pip]) * 1.12
          for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))]
    index, middle, ring, pinky = up
    if index and middle and ring and pinky:
        return "palm"
    if index and middle:
        return "hover"
    if index:
        return "draw"
    return "idle"


def text_box(img, text, org, scale=0.6, color=(255, 255, 255), bg=(20, 20, 20), alpha=0.6, thick=1, pad=8):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    x, y = org
    x0, y0, x1, y1 = x - pad, y - th - pad, x + tw + pad, y + base + pad
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 > x0 and y1 > y0:
        roi = img[y0:y1, x0:x1]
        roi[:] = (roi * (1 - alpha) + np.array(bg) * alpha).astype(np.uint8)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)
    return tw
