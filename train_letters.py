"""
Train the air-writing letter network on EMNIST "balanced" (letters only).

    python train_letters.py              # ~10 epochs, saves models/letters_cnn.pt
    python train_letters.py --epochs 4   # quicker, a bit less accurate

Needs data/emnist/gzip.zip (EMNIST from NIST:
https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip).

Air-written strokes are smooth lines of even thickness, while EMNIST is scanned
pen writing. To close that gap, every training image also gets an "air" version
(skeleton redrawn with an even pen) and training mixes both, plus random tilt,
stretch, shift and pen thickness.
"""
import argparse
import gzip
import math
import os
import shutil
import time
import zipfile

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from letter_model import APP_DIR, BALANCED, LETTER_IDX, LETTERS, MODEL_PATH, LetterNet

DATA_DIR = APP_DIR / "data" / "emnist"


def extract():
    names = [f"emnist-balanced-{split}-{kind}.gz" for split in ("train", "test")
             for kind in ("images-idx3-ubyte", "labels-idx1-ubyte")]
    missing = [n for n in names if not (DATA_DIR / n).exists()]
    if missing:
        with zipfile.ZipFile(DATA_DIR / "gzip.zip") as z:
            for n in missing:
                with z.open("gzip/" + n) as src, open(DATA_DIR / n, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    return names


def load(split):
    with gzip.open(DATA_DIR / f"emnist-balanced-{split}-images-idx3-ubyte.gz") as f:
        imgs = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(DATA_DIR / f"emnist-balanced-{split}-labels-idx1-ubyte.gz") as f:
        labels = np.frombuffer(f.read(), np.uint8, offset=8)
    imgs = imgs.transpose(0, 2, 1)                 # EMNIST is stored transposed
    lut = np.full(len(BALANCED), -1, np.int64)
    lut[LETTER_IDX] = np.arange(len(LETTER_IDX))
    y = lut[labels]
    keep = y >= 0                                   # letters only, no digits
    return np.ascontiguousarray(imgs[keep]), y[keep]


def air_version(imgs, seed=0):
    """Redraw every letter's skeleton with an even pen, like an air-written stroke."""
    rng = np.random.default_rng(seed)
    out = np.empty_like(imgs)
    for i, im in enumerate(imgs):
        big = cv2.resize(im, (112, 112), interpolation=cv2.INTER_CUBIC)
        _, b = cv2.threshold(big, 110, 255, cv2.THRESH_BINARY)
        skel = cv2.ximgproc.thinning(b)
        w = int(rng.integers(8, 13))
        pen = cv2.dilate(skel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, w)))
        pen = cv2.GaussianBlur(pen, (0, 0), 2.0)
        small = cv2.resize(pen, (28, 28), interpolation=cv2.INTER_AREA).astype(np.float32)
        out[i] = np.clip(small / max(small.max(), 1.0) * 255, 0, 255).astype(np.uint8)
    return out


def get_data(split):
    cache = DATA_DIR / f"balanced_letters_{split}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["x"], d["air"], d["y"]
    x, y = load(split)
    t = time.time()
    print(f"  making air-style copies of {len(x)} {split} images...", flush=True)
    air = air_version(x, seed=1 if split == "train" else 2)
    print(f"  done in {time.time() - t:.0f}s", flush=True)
    np.savez_compressed(cache, x=x, air=air, y=y)
    return x, air, y


def augment(x):
    """Random tilt, stretch, shear, shift and pen thickness, per image."""
    b = x.shape[0]
    ang = (torch.rand(b) * 2 - 1) * math.radians(12)
    s = 1.0 / (0.8 + torch.rand(b) * 0.3)            # letter size 80..110 %
    sx = s * (0.9 + torch.rand(b) * 0.2)
    sh = (torch.rand(b) * 2 - 1) * 0.2
    tx, ty = (torch.rand(b) * 2 - 1) * 0.1, (torch.rand(b) * 2 - 1) * 0.1
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([sx * cos, -s * sin + sh, tx], 1),
                         torch.stack([sx * sin, s * cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    r = torch.rand(b)[:, None, None, None]
    thick = F.max_pool2d(x, 3, 1, 1)
    thin = -F.max_pool2d(-x, 3, 1, 1)
    return torch.where(r < 0.2, thick, torch.where(r > 0.88, thin, x))


@torch.no_grad()
def evaluate(net, x, y):
    net.eval()
    correct = 0
    for i in range(0, len(x), 2048):
        correct += (net(x[i:i + 2048]).argmax(1) == y[i:i + 2048]).sum().item()
    return correct / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    torch.manual_seed(0)

    print("Preparing EMNIST balanced (letters)...", flush=True)
    extract()
    xtr, atr, ytr = get_data("train")
    xte, ate, yte = get_data("test")
    print(f"train {len(ytr)}  test {len(yte)}  classes {len(LETTERS)}", flush=True)

    to_t = lambda a: torch.from_numpy(a.astype(np.float32) / 255.0)[:, None]
    Xtr, Atr, Ytr = to_t(xtr), to_t(atr), torch.from_numpy(ytr)
    Xte, Ate, Yte = to_t(xte), to_t(ate), torch.from_numpy(yte)

    net = LetterNet()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(Ytr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    best = 0.0
    MODEL_PATH.parent.mkdir(exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        net.train()
        t0, perm, total_loss = time.time(), torch.randperm(len(Ytr)), 0.0
        for i in range(0, len(Ytr), args.batch):
            idx = perm[i:i + args.batch]
            use_air = (torch.rand(len(idx)) < 0.5)[:, None, None, None]
            xb = augment(torch.where(use_air, Atr[idx], Xtr[idx]))
            loss = F.cross_entropy(net(xb), Ytr[idx], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total_loss += loss.item() * len(idx)
        acc, acc_air = evaluate(net, Xte, Yte), evaluate(net, Ate, Yte)
        print(f"epoch {epoch}/{args.epochs}  loss {total_loss / len(Ytr):.3f}  "
              f"test {acc * 100:.1f}%  test(air-style) {acc_air * 100:.1f}%  "
              f"{time.time() - t0:.0f}s", flush=True)
        if acc + acc_air > best:
            best = acc + acc_air
            torch.save(net.state_dict(), MODEL_PATH)
    print("saved", MODEL_PATH, flush=True)


if __name__ == "__main__":
    main()
