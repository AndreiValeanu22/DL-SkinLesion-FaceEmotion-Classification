# -*- coding: utf-8 -*-
"""Export Kaggle imbunatatit pentru Tema 2 IA.

- Foloseste TOATE modelele disponibile din models/: resnet18, mobilenet_v2, effnet_b0.
- NU modifica codul pentru predarea Moodle (notebook + raport raman intacte).
- TTA per-dataset: pe vai (skin lesions) full geometric, pe candid (fete) doar hflip.
- Ensemble cu ponderi exponentiale dupa F1-macro din validare.
- Output:
    submissions/kaggle_vai_de_pielea_mea_BEST.csv         (Id, Prediction int)
    submissions/kaggle_you_re_on_candid_camera_BEST.csv   (id, label string)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import models as tvm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tema2_torch import (  # noqa: E402
    DEVICE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ImageCsvDataset,
    MODEL_DIR,
    SUB_DIR,
    build_finetune,
    build_transform,
    candid_spec,
    load_labeled_df,
    load_state,
    stratified_split,
    vai_spec,
)

IMG_SIZE = 96
BATCH = 64

TTA_FLIPS = {
    "vai": [
        lambda x: x,
        lambda x: torch.flip(x, dims=[3]),
        lambda x: torch.flip(x, dims=[2]),
        lambda x: torch.flip(x, dims=[2, 3]),
    ],
    "candid": [
        lambda x: x,
        lambda x: torch.flip(x, dims=[3]),
    ],
}


def _build_effnet_b0(num_classes):
    m = tvm.efficientnet_b0(weights=None)
    in_features = m.classifier[-1].in_features
    m.classifier[-1] = nn.Linear(in_features, num_classes)
    return m


def _resolve_kaggle_df(spec):
    df = pd.read_csv(spec.kaggle_csv)
    df.columns = [c.strip().lower() for c in df.columns]
    img_col = next(
        (c for c in ("path", "id", "imagine", "image", "filename", "file") if c in df.columns),
        df.columns[0],
    )
    id_col = next(
        (c for c in ("id", "imagine", "image", "filename", "file") if c in df.columns),
        img_col,
    )
    by_name = {p.name: str(p) for p in spec.kaggle_img_root.rglob("*.jpg")}

    def _resolve(v):
        v = str(v).replace("\\", "/")
        for cand in (spec.kaggle_img_root / v, spec.kaggle_img_root / Path(v).name, Path(v)):
            if Path(cand).is_file():
                return str(cand)
        return by_name.get(Path(v).name, str(spec.kaggle_img_root / v))

    paths = df[img_col].astype(str).map(_resolve).tolist()
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Lipsesc {len(missing)} imagini Kaggle {spec.key}: {missing[:3]}")
    return pd.DataFrame({"id_raw": df[id_col].astype(str), "path": paths})


@torch.no_grad()
def _predict_tta(model, paths, mean, std, key):
    model.to(DEVICE).eval()
    tf = build_transform("eval", IMG_SIZE, mean=mean, std=std, train=False)
    ds = ImageCsvDataset(pd.DataFrame({"path": paths, "y": [0] * len(paths)}), transform=tf)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0)
    flips = TTA_FLIPS.get(key, TTA_FLIPS["candid"])
    chunks = []
    for images, _ in loader:
        images = images.to(DEVICE)
        p_batch = None
        for f in flips:
            p = F.softmax(model(f(images)), dim=1)
            p_batch = p if p_batch is None else p_batch + p
        chunks.append((p_batch / len(flips)).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _val_f1_per_model(spec, models_dict, df_va, mean, std):
    out = {}
    paths = df_va["path"].astype(str).tolist()
    y_true = df_va["y"].astype(int).tolist()
    for name, m in models_dict.items():
        probs = _predict_tta(m, paths, mean, std, spec.key)
        yhat = probs.argmax(axis=1)
        f1 = float(f1_score(y_true, yhat, average="macro"))
        out[name] = f1
        print(f"   [{name}] val F1-macro (TTA) = {f1:.4f}", flush=True)
    return out


def _ensemble(probs_list, weights):
    w = np.asarray(weights, dtype=np.float32)
    w = w / (w.sum() + 1e-9)
    accum = np.zeros_like(probs_list[0])
    for p, wi in zip(probs_list, w):
        accum += float(wi) * p
    return accum


def _load_models_for(spec):
    """Detecteaza automat modelele disponibile in models/."""
    spec_loaders = [
        ("resnet18", lambda: build_finetune("resnet18", spec.num_classes, freeze_backbone=False)),
        ("mobilenet_v2", lambda: build_finetune("mobilenet_v2", spec.num_classes, freeze_backbone=False)),
        ("effnet_b0", lambda: _build_effnet_b0(spec.num_classes)),
    ]
    loaded = {}
    for tag, ctor in spec_loaders:
        p = MODEL_DIR / f"{spec.key}_{tag}.pt"
        if not p.is_file():
            continue
        m = ctor()
        load_state(m, p)
        loaded[tag] = m
        print(f"   incarcat {p.name}", flush=True)
    return loaded


def _save_submission(spec, df_in, yhat, out_path):
    labels = [spec.classes[int(i)] for i in yhat]
    ids = df_in["id_raw"].astype(str).map(lambda v: Path(v).name).tolist()
    ids = [i if i.lower().endswith(".jpg") else f"{i}.jpg" for i in ids]
    if spec.submit_format == "vai":
        cls_to_idx = {c: i for i, c in enumerate(spec.classes)}
        sub = pd.DataFrame({"Id": ids, "Prediction": [cls_to_idx[lbl] for lbl in labels]})
    else:
        sub = pd.DataFrame({"id": ids, "label": labels})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    print(f"   scris {out_path.name}: shape={sub.shape}", flush=True)
    return out_path


def export_for(spec, out_name, mean=None, std=None):
    print(f"\n=== {spec.name} ===", flush=True)
    if mean is None:
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    models_dict = _load_models_for(spec)
    if not models_dict:
        print(f"   ! niciun model pentru {spec.key} - sar")
        return None
    df_full = load_labeled_df(spec)
    _, df_va = stratified_split(df_full, val_size=0.15)
    print(f"   validare = {len(df_va)} imagini | modele = {list(models_dict)}", flush=True)
    f1_per_model = _val_f1_per_model(spec, models_dict, df_va, mean, std)

    df_test = _resolve_kaggle_df(spec)
    print(f"   test Kaggle = {len(df_test)} imagini, predict TTA...", flush=True)
    probs_list, weights = [], []
    paths = df_test["path"].astype(str).tolist()
    for name, m in models_dict.items():
        probs = _predict_tta(m, paths, mean, std, spec.key)
        probs_list.append(probs)
        weights.append(np.exp(8.0 * max(f1_per_model.get(name, 0.0), 1e-3)))
    probs_final = _ensemble(probs_list, weights)
    yhat = probs_final.argmax(axis=1)
    out = SUB_DIR / out_name
    _save_submission(spec, df_test, yhat, out)
    return out


def main():
    t0 = time.time()
    SPEC_V = vai_spec()
    export_for(SPEC_V, "kaggle_vai_de_pielea_mea_BEST.csv")
    SPEC_C = candid_spec()
    if SPEC_C is None:
        print("Candid camera nu este disponibil - sar.")
    else:
        export_for(SPEC_C, "kaggle_you_re_on_candid_camera_BEST.csv")
    print(f"\nExport gata in {time.time()-t0:.1f}s. Fisiere de incarcat pe Kaggle:")
    print(f"  - {SUB_DIR / 'kaggle_vai_de_pielea_mea_BEST.csv'}")
    print(f"  - {SUB_DIR / 'kaggle_you_re_on_candid_camera_BEST.csv'}")


if __name__ == "__main__":
    main()
