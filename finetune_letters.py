"""
Teach the letter network YOUR air-writing.

    1. Run Air Writer and press P (practice mode). Write the letters it asks for.
       Two or three rounds of the alphabet (about 100-150 letters) is a good start.
    2. Run:  python finetune_letters.py
    3. Restart Air Writer.

Every letter you practised is turned into many slightly different copies (tilted,
stretched, wobblier, thicker or thinner, ends cut a little), and the network is trained
on those mixed with the original EMNIST letters, so it learns your style without forgetting
everyone else's. It always starts again from the EMNIST-only model
(models/letters_cnn_base.pt), so you can run it again any time you have practised more.

It first holds back 1 in 5 of your letters to measure how much it helps, then trains
on all of them and saves models/letters_cnn.pt.
"""
import argparse
import json
import math
import shutil
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from letter_model import (APP_DIR, BASE_MODEL_PATH, LETTERS, MODEL_PATH, LetterNet, LetterReader, class_of,
                          clean_strokes, render_strokes)
from train_letters import augment, get_data

SAMPLE_GLOB = "practice*.jsonl"


def load_samples():
    samples = []
    for path in sorted((APP_DIR / "text_strokes").glob(SAMPLE_GLOB)):
        for line in open(path):
            r = json.loads(line)
            if not (r.get("label") and r["label"].isalpha()):
                continue
            strokes = [np.asarray(s, np.float64).reshape(-1, 2) for s in r["strokes"]]
            w, h = np.vstack(strokes).max(0) - np.vstack(strokes).min(0)
            if max(w, h) < 40 or w > 2.2 * h or (len(strokes) >= 3 and w > 1.6 * h) or len(strokes) > 4:
                continue                       # a blip, a scribble, or probably more than one letter
            samples.append((strokes, r["label"]))
    return samples


def vary(strokes, rng):
    """One random variation of a written letter (in point space, before drawing)."""
    pts = np.vstack(strokes)
    c = pts.mean(0)
    size = max(float((pts.max(0) - pts.min(0)).max()), 1.0)
    a = math.radians(rng.uniform(-8, 8))
    sh = rng.uniform(-0.15, 0.15)
    sx, sy = rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15)
    M = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array([[sx, sh], [0, sy]])
    out = []
    for s in strokes:
        s = (s - c) @ M.T + c
        if len(s) >= 5:
            noise = rng.normal(0, 0.012 * size, s.shape)
            k = np.ones(5) / 5
            noise = np.stack([np.convolve(noise[:, d], k, "same") for d in range(2)], 1)
            s = s + noise
        if len(s) >= 10 and rng.random() < 0.5:        # cut a little off the ends
            n = len(s)
            s = s[int(n * rng.uniform(0, 0.06)): n - int(n * rng.uniform(0, 0.06))]
        out.append(s)
    return out


def render_sample(strokes, rng=None):
    if rng is None:
        return render_strokes(clean_strokes(strokes))
    return render_strokes(clean_strokes(vary(strokes, rng)), width_scale=rng.uniform(0.8, 1.25))


@torch.no_grad()
def accuracy(net, samples, capitals_only=False):
    """Share of letters read as the right letter (case is chosen by the user, so it doesn't count)."""
    reader = LetterReader.from_net(net)
    ok = sum(reader.read_letter(s, caps=True, capitals_only=capitals_only)[0][0]
             == ("I" if lab in "iIl" else lab.upper()) for s, lab in samples)
    return ok / max(len(samples), 1)


CAPITAL_CLASSES = [i for i, c in enumerate(LETTERS) if c.isupper()]


def finetune(samples, epochs, variants, seed=0, lr=1e-3, emnist_share=1.0, capitals_only=False):
    """emnist_share: EMNIST images per image of yours in each round (keeps the general skill).
    capitals_only: mix in only EMNIST capital letters."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = LetterNet()
    net.load_state_dict(torch.load(BASE_MODEL_PATH, map_location="cpu"))
    xtr, atr, ytr = get_data("train")
    if capitals_only:
        keep = np.isin(ytr, CAPITAL_CLASSES)
        xtr, atr, ytr = xtr[keep], atr[keep], ytr[keep]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n_user = len(samples) * variants
    n_em = int(n_user * emnist_share)
    batch = 128
    steps = epochs * math.ceil((n_user + n_em) / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    y_user = torch.tensor([class_of(lab) for _, lab in samples]).repeat_interleave(variants)
    for epoch in range(epochs):
        net.train()
        t0 = time.time()
        user = torch.from_numpy(np.stack([render_sample(s, rng) for s, _ in samples for _ in range(variants)]))[:, None]
        idx = torch.from_numpy(rng.choice(len(ytr), n_em, replace=False))
        use_air = torch.rand(n_em) < 0.5
        em = torch.from_numpy(np.where(use_air[:, None, None].numpy(), atr[idx], xtr[idx]).astype(np.float32) / 255)[:, None]
        X = torch.cat([user, augment(em)])
        Y = torch.cat([y_user, torch.from_numpy(ytr[idx.numpy()])])
        perm = torch.randperm(len(Y))
        total = 0.0
        for i in range(0, len(Y), batch):
            j = perm[i:i + batch]
            loss = F.cross_entropy(net(X[j]), Y[j], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(j)
        print(f"  round {epoch + 1}/{epochs}  loss {total / len(Y):.3f}  {time.time() - t0:.0f}s", flush=True)
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--variants", type=int, default=40, help="copies made of every practised letter per round")
    ap.add_argument("--no-check", action="store_true", help="skip the before/after measurement")
    args = ap.parse_args()
    torch.set_num_threads(max(1, (torch.get_num_threads())))

    if not BASE_MODEL_PATH.exists():
        shutil.copy(MODEL_PATH, BASE_MODEL_PATH)
        print(f"Kept the EMNIST-only model as {BASE_MODEL_PATH.name}")
    samples = load_samples()
    if len(samples) < 10:
        raise SystemExit(f"Only {len(samples)} practised letters found. Practise more first (Air Writer, key P).")
    counts = Counter(lab for _, lab in samples)
    print(f"{len(samples)} practised letters, {len(counts)} different: "
          + " ".join(f"{c}x{n}" for c, n in sorted(counts.items())))

    base = LetterNet()
    base.load_state_dict(torch.load(BASE_MODEL_PATH, map_location="cpu"))

    if not args.no_check and len(samples) >= 30:
        rng = np.random.default_rng(1)
        order = rng.permutation(len(samples))
        test = [samples[i] for i in order[: len(samples) // 5]]
        train = [samples[i] for i in order[len(samples) // 5:]]
        print(f"\nMeasuring: training on {len(train)}, testing on {len(test)} letters it hasn't seen...")
        before = accuracy(base, test)
        after = accuracy(finetune(train, args.epochs, args.variants), test)
        print(f"Held-back letters read right: before {before * 100:.0f}%  ->  after {after * 100:.0f}%")

    print(f"\nTraining on all {len(samples)} letters...")
    net = finetune(samples, args.epochs, args.variants)
    torch.save(net.state_dict(), MODEL_PATH)
    print(f"Saved {MODEL_PATH}. Restart Air Writer to use it.")
    print("To go back to the EMNIST-only model: copy models\\letters_cnn_base.pt over models\\letters_cnn.pt")


if __name__ == "__main__":
    main()
