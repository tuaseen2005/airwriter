"""
Export the letter network for the browser version (docs/, which GitHub Pages publishes).

    python export_web.py

Writes
    docs/letters.bin          the network's weights (float32), batch-norm folded into the convolutions
    docs/test/parity.json     sample letters with the Python app's answers, so the browser version
                              can be checked against it (open docs/test/test.html via web_server.py)

Run it again after finetune_letters.py, so the browser version reads your writing as well.
"""
import json
import random
import shutil

import numpy as np
import torch

from letter_model import LETTERS, MODEL_PATH, VIEW_TRIMS, LetterReader, clean_strokes, render_strokes, trim_strokes
from paths import APP_DIR

WEB = APP_DIR / "docs"


def folded_weights(sd):
    out = []
    for b in range(3):
        for conv, bn in ((0, 1), (3, 4)):
            w = sd[f"features.{b}.{conv}.weight"].double()
            bias = sd[f"features.{b}.{conv}.bias"].double()
            g, beta = sd[f"features.{b}.{bn}.weight"].double(), sd[f"features.{b}.{bn}.bias"].double()
            mean, var = sd[f"features.{b}.{bn}.running_mean"].double(), sd[f"features.{b}.{bn}.running_var"].double()
            scale = g / torch.sqrt(var + 1e-5)
            out += [w * scale[:, None, None, None], (bias - mean) * scale + beta]
    out += [sd["head.2.weight"].double(), sd["head.2.bias"].double(),
            sd["head.5.weight"].double(), sd["head.5.bias"].double()]
    return [t.float().numpy() for t in out]


def main():
    sd = torch.load(MODEL_PATH, map_location="cpu")
    parts = folded_weights(sd)
    (WEB / "test").mkdir(parents=True, exist_ok=True)
    blob = np.concatenate([p.ravel() for p in parts]).astype("<f4")
    (WEB / "letters.bin").write_bytes(blob.tobytes())
    print(f"letters.bin: {blob.size:,} numbers, {blob.nbytes / 1e6:.2f} MB")

    # hand tracker model (same file the desktop app uses)
    shutil.copyfile(APP_DIR / "models" / "hand_landmarker.task", WEB / "hand_landmarker.task")

    # parity samples: letters written with the app, with the right answer
    reader = LetterReader()
    recs = []
    for name in ("practice.jsonl", "practice_from_drawings.jsonl", "letters.jsonl"):
        path = APP_DIR / "text_strokes" / name
        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    r = json.loads(line)
                    if r.get("strokes"):
                        recs.append(r)
                except ValueError:
                    pass
    random.Random(7).shuffle(recs)
    samples = []
    for r in recs[:160]:
        strokes = [np.asarray(s, np.float64).reshape(-1, 2) for s in r["strokes"] if len(s)]
        p = reader.probs(strokes)
        img = render_strokes(trim_strokes(clean_strokes(strokes), *VIEW_TRIMS[0]))
        caps_read = reader.read_letter(strokes, True, capitals_only=True)
        samples.append({"label": r.get("label"), "strokes": r["strokes"],
                        "probs": [round(float(v), 5) for v in p],
                        "img": [round(float(v), 4) for v in img.ravel()],
                        "caps_read": [[c, round(q, 5)] for c, q in caps_read]})
    (WEB / "test" / "parity.json").write_text(json.dumps({"letters": LETTERS, "samples": samples}), encoding="utf-8")
    print(f"parity.json: {len(samples)} samples")


if __name__ == "__main__":
    main()
