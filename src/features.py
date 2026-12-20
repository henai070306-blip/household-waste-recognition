# -*- coding: utf-8 -*-
"""Step 2: extract handcrafted features and MobileNetV2 deep features for every view.

Views per image (deterministic, seeded by image id):
  v0 center-crop 224 | v1 hflip(v0) | v2 random-resized-crop 224 | v3 hflip(v2)
Cached to data/feat_hand.npy, data/feat_deep.npy with data/feat_meta.json.
"""
import os, json, csv, time, random
import numpy as np
from PIL import Image
from handcraft import handcrafted
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
import dsconf

IMG_ROOT = dsconf.IMG_ROOT
MEAN, STD = 0.5, 0.5
SIZE = 224


def load_index():
    with open(dsconf.INDEX, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def resize_short(im, short=256):
    w, h = im.size
    s = short / min(w, h)
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)


def center_crop(im, size=SIZE):
    w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2
    return im.crop((l, t, l + size, t + size))


def random_crop(im, rng, size=SIZE):
    w, h = im.size
    scale = rng.uniform(0.75, 0.95)
    ratio = rng.uniform(0.9, 1.1)
    cw = min(w, max(size, int(round(w * scale * ratio))))
    ch = min(h, max(size, int(round(h * scale / ratio))))
    l = rng.randint(0, w - cw)
    t = rng.randint(0, h - ch)
    return im.crop((l, t, l + cw, t + ch)).resize((size, size), Image.BICUBIC)


def make_views(path, seed):
    rng = random.Random(seed)
    im = Image.open(path).convert("RGB")
    im = resize_short(im, 256)
    v0 = center_crop(im, SIZE)
    v2 = random_crop(im, rng, SIZE)
    return [v0, v0.transpose(Image.FLIP_LEFT_RIGHT),
            v2, v2.transpose(Image.FLIP_LEFT_RIGHT)]


def to_input(im):
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - MEAN) / STD
    return np.transpose(a, (2, 0, 1))


def deep_features(sess, views_batch, batch=32):
    name = sess.get_inputs()[0].name
    outs = []
    for i in range(0, len(views_batch), batch):
        x = np.stack(views_batch[i:i + batch]).astype(np.float32)
        _, f = sess.run(None, {name: x})
        outs.append(f.reshape(len(x), -1))
    return np.concatenate(outs)


def main():
    rows = load_index()
    n = len(rows)
    print(f"images={n}", flush=True)

    t0 = time.time()
    hand_v = []
    for k, r in enumerate(rows):
        p = os.path.join(IMG_ROOT, r["rel"].replace("/", os.sep))
        views = make_views(p, seed=1000 + k)
        hand_v.append([handcrafted(v) for v in views])
        if (k + 1) % 500 == 0:
            print(f"  handcrafted {k+1}/{n}  {time.time()-t0:.0f}s", flush=True)
    H = np.stack([np.stack(v) for v in hand_v]).astype(np.float32)
    print("handcrafted dim:", H.shape, f"{time.time()-t0:.0f}s", flush=True)
    np.save(dsconf.FEAT_HAND, H)          # save before the memory-hungry step
    print(f"saved {dsconf.FEAT_HAND}", flush=True)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(os.path.join(ROOT, "models", "mobilenetv2_feat.onnx"), so,
                                providers=["CPUExecutionProvider"])
    t0 = time.time()
    # stream: build a few hundred views at a time instead of keeping all of them in RAM
    chunks, buf = [], []
    for k, r in enumerate(rows):
        p = os.path.join(IMG_ROOT, r["rel"].replace("/", os.sep))
        for v in make_views(p, seed=1000 + k):
            buf.append(to_input(v))
        if len(buf) >= 256:
            chunks.append(deep_features(sess, buf))
            buf = []
        if (k + 1) % 500 == 0:
            print(f"  deep {k+1}/{n}  {time.time()-t0:.0f}s", flush=True)
    if buf:
        chunks.append(deep_features(sess, buf))
    D = np.concatenate(chunks).reshape(n, 4, -1).astype(np.float32)
    print("deep dim:", D.shape, f"{time.time()-t0:.0f}s", flush=True)

    np.save(dsconf.FEAT_DEEP, D)
    json.dump({"n": n, "views": ["center", "hflip", "randcrop", "randcrop_hflip"],
               "hand_dim": int(H.shape[2]), "deep_dim": int(D.shape[2]),
               "order": [r["rel"] for r in rows]},
              open(dsconf.FEAT_META, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"saved {dsconf.FEAT_HAND} / {dsconf.FEAT_DEEP}")


if __name__ == "__main__":
    main()
