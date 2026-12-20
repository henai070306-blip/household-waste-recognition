# -*- coding: utf-8 -*-
"""Per-domain results on the fixed 918-image test set, with focus on its 380
TrashNet images.

All models are trained on the merged dataset (TrashNet + RealWaste) and
evaluated on the fixed test set; the TrashNet subset is the 380 TrashNet
images inside that test set, not a TrashNet-only training run.

Output: results/trashnet_subset2.json
"""
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("DSH_DS", "2")

import classifiers as C
import dsconf
import experiments as E
import finetune


def metrics_dict(y, pred, classes):
    m = C.metrics(y, pred, E.K, classes)
    return {
        "n": int(len(y)),
        "accuracy": round(float(m["accuracy"]), 4),
        "macro_f1": round(float(m["macro_f1"]), 4),
        "per_class_recall": {classes[i]: round(float(m["per_class"][classes[i]]["recall"]), 4)
                             for i in range(E.K)},
    }


def main():
    H, D, y, sp, order = E.load()
    rows = list(csv.DictReader(open(dsconf.INDEX, encoding="utf-8")))
    dom = {r["rel"]: r["domain"] for r in rows}
    tr, va, te = sp == "train", sp == "val", sp == "test"
    rels = np.array(order)[te]
    doms = np.array([dom[r] for r in rels])
    yte = y[te]
    print("test", int(te.sum()), "trashnet", int((doms == "trashnet").sum()),
          "realwaste", int((doms == "realwaste").sum()), flush=True)

    def fit_eval(X, c_best):
        mdl = C.fit_softmax(E.stack(X[tr], np.arange(int(tr.sum())), E.VIEWS),
                            np.tile(y[tr], 4), E.K, C=c_best)
        p = np.mean([C.predict_proba_softmax(mdl, X[te, v]) for v in E.VIEWS], axis=0)
        pred = p.argmax(1)
        return {
            "trashnet": metrics_dict(yte[doms == "trashnet"], pred[doms == "trashnet"], E.CLASSES),
            "realwaste": metrics_dict(yte[doms == "realwaste"], pred[doms == "realwaste"], E.CLASSES),
            "overall": metrics_dict(yte, pred, E.CLASSES),
        }

    out = {}
    # main frozen fused features (ONNX MobileNetV2), same C as experiments2.json
    X = E.prep("fused", H, D)
    out["mobilenetv2_onnx"] = fit_eval(X, 0.001)
    # same-weight torchvision MobileNetV2 fused
    F = np.load(os.path.join(dsconf.DATA, "feat_mobilenet_v22.npy"))
    X = E._zscore(np.concatenate([H.astype(np.float64), F.astype(np.float64)], axis=2))
    out["mobilenetv2_torch"] = fit_eval(X, 0.001)
    # ResNet18 fused
    F = np.load(os.path.join(dsconf.DATA, "feat_resnet182.npy"))
    X = E._zscore(np.concatenate([H.astype(np.float64), F.astype(np.float64)], axis=2))
    out["resnet18"] = fit_eval(X, 0.01)
    # EfficientNet-B0 fused
    F = np.load(os.path.join(dsconf.DATA, "feat_efficientnet_b02.npy"))
    X = E._zscore(np.concatenate([H.astype(np.float64), F.astype(np.float64)], axis=2))
    out["efficientnet_b0"] = fit_eval(X, 0.1)

    # fine-tuned MobileNetV2 (4-view TTA), same checkpoint as the main result
    ft = mobilenet_v2(weights=None)
    ft.classifier[1] = nn.Linear(ft.classifier[1].in_features, 6)
    ck = torch.load(os.path.join(ROOT, "models", "finetune2.pt"),
                    map_location="cpu", weights_only=False)
    ft.load_state_dict(ck["state_dict"])
    ft.eval()
    test_rows = [r for r in rows if r["split"] == "test"]
    logits = finetune.predict_tta(ft, test_rows, n_views=4, batch=32)
    pred = logits.argmax(1)
    yte_ft = np.array([finetune.CLASSES.index(r["cls"]) for r in test_rows])
    doms_ft = np.array([r["domain"] for r in test_rows])
    out["finetune"] = {
        "trashnet": metrics_dict(yte_ft[doms_ft == "trashnet"],
                                 pred[doms_ft == "trashnet"], finetune.CLASSES),
        "realwaste": metrics_dict(yte_ft[doms_ft == "realwaste"],
                                  pred[doms_ft == "realwaste"], finetune.CLASSES),
        "overall": metrics_dict(yte_ft, pred, finetune.CLASSES),
    }

    out["protocol"] = {
        "test_set": "fixed 918-image test set (TrashNet 380 + RealWaste 538)",
        "training": "merged dataset (TrashNet + RealWaste); not TrashNet-only training",
        "note": "The TrashNet subset is evaluated with models trained on both sources; "
                "it is not comparable to TrashNet-only training results.",
    }
    path = dsconf.res("trashnet_subset.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", path, flush=True)
    for k in ("mobilenetv2_onnx", "mobilenetv2_torch", "resnet18", "efficientnet_b0", "finetune"):
        print(k, "trashnet", out[k]["trashnet"]["accuracy"], out[k]["trashnet"]["macro_f1"],
              "overall", out[k]["overall"]["accuracy"], flush=True)


if __name__ == "__main__":
    main()
