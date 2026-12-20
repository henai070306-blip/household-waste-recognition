# -*- coding: utf-8 -*-
"""End-to-end fine-tuning of MobileNetV2 on TrashNet.

Same split as the frozen-feature experiments (data/split.json), same test set and
the same four-view TTA protocol, so the numbers are directly comparable with
results/experiments.json.

  python src/finetune.py --epochs 6
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
import dsconf

IMG = dsconf.IMG_ROOT
RES = os.path.join(ROOT, "results")
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CN = {"cardboard": "纸板", "glass": "玻璃", "metal": "金属",
      "paper": "纸张", "plastic": "塑料", "trash": "其他垃圾"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 224


def read_index():
    with open(dsconf.INDEX, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def open_image(path, tries=6):
    """OneDrive placeholders / AV scanners can make a read fail transiently."""
    last = None
    for _ in range(tries):
        try:
            return Image.open(path).convert("RGB")
        except (PermissionError, OSError) as e:  # noqa: PERF203
            last = e
            time.sleep(1.5)
    raise last


def resize_short(im, short=256):
    w, h = im.size
    if w <= h:
        nw, nh = short, int(round(h * short / w))
    else:
        nw, nh = int(round(w * short / h)), short
    return im.resize((nw, nh), Image.BICUBIC)


def center_crop(im, size=SIZE):
    w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2
    return im.crop((l, t, l + size, t + size))


def rand_crop(im, rng, size=SIZE, scale=(0.65, 1.0)):
    w, h = im.size
    for _ in range(10):
        s = rng.uniform(*scale)
        cw, ch = int(w * s), int(h * s)
        if cw < size or ch < size:
            continue
        l, t = rng.randint(0, w - cw), rng.randint(0, h - ch)
        return im.crop((l, t, l + cw, t + ch)).resize((size, size), Image.BICUBIC)
    return center_crop(im, size)


def to_tensor(im):
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


def randomize_background(im, rng, frac=0.7):
    """Replace the outer ring with a random solid colour; keep the centre."""
    a = np.asarray(im, dtype=np.float32).copy()
    h, w = a.shape[:2]
    sh, sw = int(round(h * frac)), int(round(w * frac))
    lh, lw = (h - sh) // 2, (w - sw) // 2
    color = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
    mask = np.ones((h, w), dtype=bool)
    mask[lh:lh + sh, lw:lw + sw] = False
    a[mask] = color
    return Image.fromarray(a.astype(np.uint8))


def mask_path(rel):
    stem = os.path.splitext(rel)[0]
    return os.path.join(ROOT, "masks", stem.replace("/", os.sep) + ".png")


def open_mask(rel, size):
    m = Image.open(mask_path(rel)).convert("L")
    if m.size != size:
        m = m.resize(size, Image.NEAREST)
    return m


def rand_crop_pair(im, mask, rng, size=SIZE, scale=(0.65, 1.0)):
    w, h = im.size
    for _ in range(10):
        s = rng.uniform(*scale)
        cw, ch = int(w * s), int(h * s)
        if cw < size or ch < size:
            continue
        l, t = rng.randint(0, w - cw), rng.randint(0, h - ch)
        im2 = im.crop((l, t, l + cw, t + ch)).resize((size, size), Image.BICUBIC)
        m2 = mask.crop((l, t, l + cw, t + ch)).resize((size, size), Image.NEAREST)
        return im2, m2
    return center_crop(im, size), center_crop(mask, size)


def randomize_background_mask(im, mask, rng):
    a = np.asarray(im, dtype=np.float32).copy()
    m = np.asarray(mask, dtype=np.uint8) > 127
    if not m.any() or m.all():
        return im
    color = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
    a[~m] = color
    return Image.fromarray(a.astype(np.uint8))


class Trash(Dataset):
    def __init__(self, rows, train=False, bg_aug=0.0, bg_frac=0.7, seg_aug=0.0):
        self.rows = rows
        self.train = train
        self.bg_aug = bg_aug
        self.bg_frac = bg_frac
        self.seg_aug = seg_aug

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        p = os.path.join(IMG, r["rel"].replace("/", os.sep))
        im = open_image(p)
        im = resize_short(im, 256)
        if self.train:
            rng = random.Random(hash((r["rel"], i, time.time_ns())) & 0xFFFFFFFF)
            if self.seg_aug > 0:
                mask = open_mask(r["rel"], im.size)
                im, mask = rand_crop_pair(im, mask, rng)
                if rng.random() < 0.5:
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
                    mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
                if rng.random() < self.seg_aug:
                    im = randomize_background_mask(im, mask, rng)
            else:
                if self.bg_aug > 0 and rng.random() < self.bg_aug:
                    im = randomize_background(im, rng, self.bg_frac)
                im = rand_crop(im, rng)
                if rng.random() < 0.5:
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            im = center_crop(im)
        return to_tensor(im), CLASSES.index(r["cls"])


def views_of(path, seed):
    rng = random.Random(seed)
    im = resize_short(open_image(path), 256)
    v0 = center_crop(im)
    v2 = rand_crop(im, rng, scale=(0.65, 1.0))
    return [v0, v0.transpose(Image.FLIP_LEFT_RIGHT),
            v2, v2.transpose(Image.FLIP_LEFT_RIGHT)]


@torch.no_grad()
def predict_tta(model, rows, n_views=4, batch=32):
    model.eval()
    logits = torch.zeros(len(rows), len(CLASSES))
    for v in range(n_views):
        buf, idxs = [], []
        for i, r in enumerate(rows):
            p = os.path.join(IMG, r["rel"].replace("/", os.sep))
            buf.append(to_tensor(views_of(p, 1000 + i)[v]))
            idxs.append(i)
            if len(buf) == batch:
                logits[idxs] += model(torch.stack(buf))
                buf, idxs = [], []
        if buf:
            logits[idxs] += model(torch.stack(buf))
    return (logits / n_views).numpy()


@torch.no_grad()
def predict_single(model, rows, batch=64):
    model.eval()
    outs = []
    ds = Trash(rows, train=False)
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    for x, _ in dl:
        outs.append(model(x))
    return torch.cat(outs).numpy()


def metrics(y, pred):
    n = len(y)
    acc = float((y == pred).mean())
    P, R, F = [], [], []
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    for k in range(len(CLASSES)):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        P.append(p); R.append(r); F.append(f)
    # top-2
    return {"accuracy": acc, "macro_p": float(np.mean(P)), "macro_r": float(np.mean(R)),
            "macro_f1": float(np.mean(F)),
            "per_class": {CLASSES[k]: {"precision": round(P[k], 4), "recall": round(R[k], 4),
                                       "f1": round(F[k], 4), "n": int(cm[k].sum())}
                          for k in range(len(CLASSES))},
            "confusion": cm.tolist(), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--lr_bb", type=float, default=3e-4)
    ap.add_argument("--freeze", type=int, default=8, help="freeze features[0:freeze]")
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--init", type=str, default="", help="initial checkpoint")
    ap.add_argument("--bg_aug", type=float, default=0.0)
    ap.add_argument("--bg_frac", type=float, default=0.7)
    ap.add_argument("--seg_aug", type=float, default=0.0)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    run_tag = f"_{args.tag}" if args.tag else ""

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(8)

    rows = read_index()
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == "test"]
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}", flush=True)

    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    if args.init:
        ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print("init from", args.init, flush=True)
    for i, blk in enumerate(model.features):
        if i < args.freeze:
            for p in blk.parameters():
                p.requires_grad = False

    head = list(model.classifier.parameters())
    bb = [p for p in model.features.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": bb, "lr": args.lr_bb},
                             {"params": head, "lr": args.lr_head}], weight_decay=1e-4)
    steps = max(1, len(tr) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    dl = DataLoader(Trash(tr, train=True, bg_aug=args.bg_aug, bg_frac=args.bg_frac,
                          seg_aug=args.seg_aug),
                    batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    y_va = np.array([CLASSES.index(r["cls"]) for r in va])
    best, best_state, hist = -1.0, None, []

    for ep in range(args.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, y in dl:
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
            nb += 1
        pv = predict_single(model, va).argmax(1)
        acc = float((pv == y_va).mean())
        hist.append({"epoch": ep + 1, "loss": round(tot / max(1, nb), 4),
                     "val_acc": round(acc, 4), "sec": round(time.time() - t0, 1)})
        print(f"epoch {ep+1}/{args.epochs} loss {tot/max(1,nb):.4f} "
              f"val {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if acc > best:
            best = acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "freeze": args.freeze,
                "epochs": args.epochs, "best_val": best},
               os.path.join(ROOT, "models", f"finetune{run_tag}{dsconf.DS}.pt"))

    y_te = np.array([CLASSES.index(r["cls"]) for r in te])
    out = {"epochs": args.epochs, "batch": args.batch, "freeze": args.freeze,
           "lr_head": args.lr_head, "lr_bb": args.lr_bb, "seed": args.seed,
           "init": args.init, "bg_aug": args.bg_aug, "bg_frac": args.bg_frac,
           "seg_aug": args.seg_aug,
           "tag": args.tag, "best_val_acc": round(best, 4), "history": hist}
    for tag, nv in (("single", 1), ("tta4", 4)):
        pr = predict_tta(model, te, n_views=nv).argmax(1)
        m = metrics(y_te, pr)
        out[tag] = m
        print(f"{tag}: acc {m['accuracy']:.4f} macroF1 {m['macro_f1']:.4f}", flush=True)
        np.save(dsconf.res(f"ft_pred{run_tag}_{tag}.npy"), pr)

    json.dump(out, open(dsconf.res(f"finetune{run_tag}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"wrote results/finetune{run_tag}.json", flush=True)


if __name__ == "__main__":
    main()
