# -*- coding: utf-8 -*-
"""Dataset-version switch.

DSH_DS=""  -> v1: TrashNet only (the original course report)
DSH_DS="2" -> v2: TrashNet + RealWaste, six mapped classes
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
DS = os.environ.get("DSH_DS", "")

INDEX = os.path.join(DATA, f"index{DS}.csv")
SPLIT = os.path.join(DATA, f"split{DS}.json")
DUP = os.path.join(DATA, f"dup_groups{DS}.json")
QUALITY = os.path.join(DATA, f"quality{DS}.json")
FEAT_HAND = os.path.join(DATA, f"feat_hand{DS}.npy")
FEAT_DEEP = os.path.join(DATA, f"feat_deep{DS}.npy")
FEAT_META = os.path.join(DATA, f"feat_meta{DS}.json")
IMG_ROOT = os.path.join(DATA, "merged" if DS else "trashnet")


def res(name):
    """results/<stem><DS><ext>"""
    base, ext = os.path.splitext(name)
    return os.path.join(ROOT, "results", f"{base}{DS}{ext}")
