# -*- coding: utf-8 -*-
"""CPU resource and latency measurement for the waste-recognition pipelines.

Measures, under one protocol (i5-13420H, 8 CPU threads, batch size 1,
224x224 input, warm-up then repeated runs):
  * deep-feature forward for MobileNetV2 (ONNX, main pipeline), MobileNetV2
    (torchvision, same-weight control), ResNet18 and EfficientNet-B0;
  * the fine-tuned MobileNetV2 (6-class head);
  * the full four-view TTA pipeline (decode/preprocess + handcrafted features +
    deep features + softmax) for the frozen pipelines and the fine-tuned model.

The handcrafted features are deterministic (1 968-D), not learned; the frozen
pipelines use them, the fine-tuned model does not.

Output: results/resource_latency2.json
"""
import csv
import json
import os
import random
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision.models import efficientnet_b0, mobilenet_v2, resnet18

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("DSH_DS", "2")

import dsconf
import features
import finetune
from handcraft import handcrafted

import onnxruntime as ort

SEED = 1000
N_WARM = 5
N_REPEAT = 30
N_REPEAT_PIPE = 10
THREADS = 8
CLASSES = 6
SOFTMAX = {3248: 3248 * CLASSES + CLASSES, 2480: 2480 * CLASSES + CLASSES}


def bench(fn, n=N_REPEAT, warm=N_WARM):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {"mean": float(statistics.mean(ts)), "median": float(statistics.median(ts)),
            "std": float(statistics.stdev(ts)) if len(ts) > 1 else 0.0, "n": n}


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def main():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)

    rows = list(csv.DictReader(open(dsconf.INDEX, encoding="utf-8")))
    test_rows = [r for r in rows if r["split"] == "test"]
    r0 = test_rows[0]
    img_path = os.path.join(dsconf.IMG_ROOT, r0["rel"].replace("/", os.sep))
    print("image:", r0["rel"], flush=True)

    # ---------------- models
    onnx_path = os.path.join(ROOT, "models", "mobilenetv2_feat.onnx")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    print("onnx inputs/outputs:", in_name, out_names, flush=True)

    torch_models = {}
    for name, model, cut in (
        ("mobilenetv2_torch", mobilenet_v2(weights=None), "classifier"),
        ("resnet18", resnet18(weights=None), "fc"),
        ("efficientnet_b0", efficientnet_b0(weights=None), "classifier"),
    ):
        if cut == "classifier":
            model.classifier = nn.Identity()
        else:
            model.fc = nn.Identity()
        model.eval()
        torch_models[name] = model
        print(name, "params", sum(p.numel() for p in model.parameters()), flush=True)

    ft = mobilenet_v2(weights=None)
    ft.classifier[1] = nn.Linear(ft.classifier[1].in_features, CLASSES)
    ck = torch.load(os.path.join(ROOT, "models", "finetune2.pt"),
                    map_location="cpu", weights_only=False)
    ft.load_state_dict(ck["state_dict"])
    ft.eval()
    print("finetune params", sum(p.numel() for p in ft.parameters()), flush=True)

    # ---------------- shared inputs
    x1 = torch.randn(1, 3, 224, 224)
    x4 = torch.randn(4, 3, 224, 224)
    n1 = x1.numpy()
    n4 = x4.numpy()

    # ---------------- deep-only forward
    def onnx_forward(x):
        return sess.run(None, {in_name: x})[1].reshape(len(x), -1)

    out = {"protocol": {
        "cpu": "Intel Core i5-13420H", "threads": THREADS,
        "input": "224x224 RGB", "batch_size": 1, "warmup": N_WARM,
        "repeat_deep": N_REPEAT, "repeat_pipeline": N_REPEAT_PIPE,
        "image": r0["rel"], "seed": SEED,
        "note": "Latency in ms per image; median is the headline value.",
    }, "deep": {}, "components": {}, "pipelines": {}}

    out["deep"]["mobilenetv2_onnx_single"] = bench(lambda: onnx_forward(n1))
    out["deep"]["mobilenetv2_onnx_tta4"] = bench(lambda: onnx_forward(n4))
    for name, model in torch_models.items():
        with torch.no_grad():
            out["deep"][name + "_single"] = bench(lambda m=model: m(x1))
            out["deep"][name + "_tta4"] = bench(lambda m=model: m(x4))
    with torch.no_grad():
        out["deep"]["finetune_single"] = bench(lambda: ft(x1))
        out["deep"]["finetune_tta4"] = bench(lambda: ft(x4))

    # ---------------- components
    views = features.make_views(img_path, SEED)
    fviews = finetune.views_of(img_path, SEED)
    out["components"]["preprocess_frozen_4views"] = bench(
        lambda: features.make_views(img_path, SEED), n=20)
    out["components"]["preprocess_finetune_4views"] = bench(
        lambda: finetune.views_of(img_path, SEED), n=20)
    out["components"]["hand_single"] = bench(lambda: handcrafted(views[0]), n=20)
    out["components"]["hand_tta4"] = bench(lambda: [handcrafted(v) for v in views], n=10)

    # ---------------- full pipelines
    # main frozen pipeline: ONNX deep + handcrafted + softmax
    W = np.random.RandomState(0).randn(3248, CLASSES).astype(np.float32) * 0.01
    b = np.zeros(CLASSES, dtype=np.float32)

    def frozen_pipeline_tta4():
        vs = features.make_views(img_path, SEED)
        hs = np.stack([handcrafted(v) for v in vs]).astype(np.float32)
        xs = np.stack([features.to_input(v) for v in vs]).astype(np.float32)
        f = onnx_forward(xs)
        z = np.concatenate([hs, f], axis=1) @ W + b
        return softmax(z).mean(axis=0)

    def frozen_pipeline_single():
        vs = features.make_views(img_path, SEED)
        h = handcrafted(vs[0])
        x = features.to_input(vs[0])[None].astype(np.float32)
        f = onnx_forward(x)
        z = np.concatenate([h, f.reshape(-1)])[None] @ W + b
        return softmax(z)[0]

    out["pipelines"]["mobilenetv2_onnx"] = {
        "single": bench(frozen_pipeline_single, n=N_REPEAT_PIPE),
        "tta4": bench(frozen_pipeline_tta4, n=N_REPEAT_PIPE),
    }

    def torch_pipeline(model, W, b, single=False):
        if single:
            vs = features.make_views(img_path, SEED)
            h = handcrafted(vs[0])
            x = finetune.to_tensor(vs[0])[None]
            with torch.no_grad():
                f = model(x).numpy()
            z = np.concatenate([h, f.reshape(-1)])[None] @ W + b
            return softmax(z)[0]
        vs = features.make_views(img_path, SEED)
        hs = np.stack([handcrafted(v) for v in vs]).astype(np.float32)
        x = torch.stack([finetune.to_tensor(v) for v in vs])
        with torch.no_grad():
            f = model(x).numpy()
        z = np.concatenate([hs, f], axis=1) @ W + b
        return softmax(z).mean(axis=0)

    for name, model, dim in (("mobilenetv2_torch", torch_models["mobilenetv2_torch"], 3248),
                             ("resnet18", torch_models["resnet18"], 2480),
                             ("efficientnet_b0", torch_models["efficientnet_b0"], 3248)):
        Wm = np.random.RandomState(0).randn(dim, CLASSES).astype(np.float32) * 0.01
        bm = np.zeros(CLASSES, dtype=np.float32)
        out["pipelines"][name] = {
            "single": bench(lambda m=model, w=Wm, bb=bm: torch_pipeline(m, w, bb, single=True),
                            n=N_REPEAT_PIPE),
            "tta4": bench(lambda m=model, w=Wm, bb=bm: torch_pipeline(m, w, bb),
                          n=N_REPEAT_PIPE),
        }

    def finetune_pipeline(single=False):
        vs = finetune.views_of(img_path, SEED)
        x = torch.stack([finetune.to_tensor(v) for v in (vs[:1] if single else vs)])
        with torch.no_grad():
            logits = ft(x).numpy()
        return softmax(logits).mean(axis=0)

    out["pipelines"]["finetune"] = {
        "single": bench(lambda: finetune_pipeline(single=True), n=N_REPEAT_PIPE),
        "tta4": bench(lambda: finetune_pipeline(single=False), n=N_REPEAT_PIPE),
    }

    # ---------------- resource counts
    def count(model):
        return sum(p.numel() for p in model.parameters())

    out["resources"] = {
        "mobilenetv2_onnx": {
            "params": 3504872 + SOFTMAX[3248],
            "size_mb": round(os.path.getsize(onnx_path) / 1e6 + SOFTMAX[3248] * 4 / 1e6, 3),
            "note": "ONNX file includes the unused 1001-class head; 1280-D pooled feature is used.",
        },
        "mobilenetv2_torch": {
            "params": count(torch_models["mobilenetv2_torch"]) + SOFTMAX[3248],
            "size_mb": round((count(torch_models["mobilenetv2_torch"]) + SOFTMAX[3248]) * 4 / 1e6, 3),
            "note": "Feature extractor (classifier removed) + linear softmax head.",
        },
        "resnet18": {
            "params": count(torch_models["resnet18"]) + SOFTMAX[2480],
            "size_mb": round((count(torch_models["resnet18"]) + SOFTMAX[2480]) * 4 / 1e6, 3),
            "note": "Feature extractor (fc removed) + linear softmax head.",
        },
        "efficientnet_b0": {
            "params": count(torch_models["efficientnet_b0"]) + SOFTMAX[3248],
            "size_mb": round((count(torch_models["efficientnet_b0"]) + SOFTMAX[3248]) * 4 / 1e6, 3),
            "note": "Feature extractor (classifier removed) + linear softmax head.",
        },
        "finetune": {
            "params": count(ft),
            "size_mb": round(count(ft) * 4 / 1e6, 3),
            "note": "MobileNetV2 with a 6-class linear head.",
        },
    }

    out["softmax"] = {"fused_3248": SOFTMAX[3248], "fused_2480": SOFTMAX[2480]}
    out["handcrafted_dim"] = int(handcrafted(views[0]).shape[0])

    out_path = dsconf.res("resource_latency.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", out_path, flush=True)

    # compact console summary
    for k, v in out["deep"].items():
        print(f"deep {k:32s} median {v['median']:.2f} ms  mean {v['mean']:.2f}", flush=True)
    for k, v in out["components"].items():
        print(f"comp {k:32s} median {v['median']:.2f} ms  mean {v['mean']:.2f}", flush=True)
    for k, v in out["pipelines"].items():
        print(f"pipe {k:24s} single {v['single']['median']:.2f} ms  tta4 {v['tta4']['median']:.2f} ms",
              flush=True)
    for k, v in out["resources"].items():
        print(f"res  {k:24s} params {v['params']:,}  size {v['size_mb']:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
