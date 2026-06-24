# -*- coding: utf-8 -*-
"""Antrenare puternica EfficientNet-B0 pentru Kaggle, fara sa atinga partea Moodle.

- Adauga un model EfficientNet-B0 (preantrenat ImageNet) langa ResNet-18 si
  MobileNet-V2 deja antrenate.
- Foloseste WeightedRandomSampler (anti-imbalance) + weighted CE.
- Augmentari agresive: RandAugment + RandomErasing.
- AdamW + warmup liniar + cosine annealing, early-stop pe F1-macro.
- Salveaza models/{key}_effnet_b0.pt.

Foloseste IMG_SIZE = 96 (acelasi cu modelele existente, compatibil cu ensemble-ul).

Dupa rulare, ruleaza automat kaggle_export.py care va include si efnet in ensemble.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models as tvm
from torchvision import transforms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tema2_torch import (  # noqa: E402
    DEVICE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ImageCsvDataset,
    MODEL_DIR,
    candid_spec,
    class_weights_from,
    evaluate,
    load_labeled_df,
    set_seed,
    stratified_split,
    vai_spec,
)

# === Hiperparametri ===
IMG_SIZE = 96
BATCH = 32
SEED = 42
NUM_WORKERS = 0  # Windows: 0 evita probleme
WEIGHT_DECAY = 1e-4
LR_HEAD = 1e-3
LR_FT = 1e-4
EPOCHS_HEAD = 5
EPOCHS_FT = 15
WARMUP = 1


def build_effnet_b0(num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT)
    if freeze_backbone:
        for p in m.parameters():
            p.requires_grad = False
    in_features = m.classifier[-1].in_features
    m.classifier[-1] = nn.Linear(in_features, num_classes)
    return m


def unfreeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True


def build_train_transform(img_size: int, mean, std):
    """RandAugment + RandomErasing pe imagine PIL -> tensor normalizat."""
    return transforms.Compose([
        transforms.Resize((int(img_size * 1.14), int(img_size * 1.14))),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean=list(mean), std=list(std)),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0),
    ])


def build_eval_transform(img_size: int, mean, std):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=list(mean), std=list(std)),
    ])


def balanced_sampler(y_list, num_classes):
    counts = np.bincount(np.asarray(y_list), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    per_class_w = 1.0 / counts
    sample_w = np.array([per_class_w[y] for y in y_list], dtype=np.float64)
    return WeightedRandomSampler(weights=sample_w, num_samples=len(sample_w), replacement=True)


def make_loaders(spec, df_tr, df_va, img_size, batch_size):
    mean, std = IMAGENET_MEAN, IMAGENET_STD
    tf_tr = build_train_transform(img_size, mean, std)
    tf_va = build_eval_transform(img_size, mean, std)
    ds_tr = ImageCsvDataset(df_tr, transform=tf_tr)
    ds_va = ImageCsvDataset(df_va, transform=tf_va)
    sampler = balanced_sampler(df_tr["y"].astype(int).tolist(), spec.num_classes)
    loader_tr = DataLoader(
        ds_tr, batch_size=batch_size, sampler=sampler, num_workers=NUM_WORKERS,
        pin_memory=False, drop_last=True,
    )
    loader_va = DataLoader(
        ds_va, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=False,
    )
    return loader_tr, loader_va


def train_phase(model, loader_tr, loader_va, epochs, lr, weight_decay, class_weight, use_warmup, tag):
    model.to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return None, -1.0
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(weight=class_weight.to(DEVICE) if class_weight is not None else None)

    schedulers, milestones = [], []
    if use_warmup and WARMUP > 0:
        schedulers.append(torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda e: (e + 1) / max(WARMUP, 1)
        ))
        milestones.append(WARMUP)
    cosine_T = max(epochs - (WARMUP if use_warmup else 0), 1)
    schedulers.append(torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cosine_T))
    scheduler = (
        torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=schedulers, milestones=milestones)
        if len(schedulers) > 1 else schedulers[0]
    )

    best_f1 = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        tr_loss_sum, tr_n = 0.0, 0
        for images, labels in loader_tr:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.item() * images.size(0)
            tr_n += images.size(0)
        tr_loss = tr_loss_sum / max(tr_n, 1)
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for images, labels in loader_va:
                images = images.to(DEVICE)
                logits = model(images)
                y_pred.extend(logits.argmax(dim=1).cpu().tolist())
                y_true.extend(labels.tolist())
        f1m = f1_score(y_true, y_pred, average="macro")
        dt = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        print(
            f"  [{tag}] ep {ep+1:02d}/{epochs} | tr loss={tr_loss:.4f} | val F1m={f1m:.4f} | lr={cur_lr:.2e} | {dt:.1f}s",
            flush=True,
        )
        scheduler.step()
        if f1m > best_f1:
            best_f1 = f1m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_f1


def train_effnet_for(spec):
    print(f"\n=== EfficientNet-B0 pe {spec.name} ===", flush=True)
    set_seed(SEED)
    df_full = load_labeled_df(spec)
    df_tr, df_va = stratified_split(df_full, val_size=0.15, seed=SEED)
    print(f"   train = {len(df_tr)} | val = {len(df_va)} | classes = {spec.num_classes}", flush=True)
    cw = class_weights_from(df_tr["y"].astype(int).tolist(), spec.num_classes)
    print(f"   class_weights = {[round(x,3) for x in cw.tolist()]}", flush=True)
    loader_tr, loader_va = make_loaders(spec, df_tr, df_va, IMG_SIZE, BATCH)

    model = build_effnet_b0(spec.num_classes, freeze_backbone=True)
    print("   Faza 1: head + warmup", flush=True)
    model, f1_head = train_phase(model, loader_tr, loader_va, EPOCHS_HEAD, LR_HEAD,
                                 WEIGHT_DECAY, cw, use_warmup=True, tag="head")
    print(f"   best head F1m = {f1_head:.4f}", flush=True)

    print("   Faza 2: full unfreeze + cosine", flush=True)
    unfreeze_all(model)
    model, f1_ft = train_phase(model, loader_tr, loader_va, EPOCHS_FT, LR_FT,
                               WEIGHT_DECAY, cw, use_warmup=False, tag="ft")
    print(f"   best full F1m = {f1_ft:.4f}", flush=True)

    out = MODEL_DIR / f"{spec.key}_effnet_b0.pt"
    torch.save({"state_dict": model.state_dict(), "classes": spec.classes, "backbone": "effnet_b0"}, out)
    print(f"   salvat {out.name}", flush=True)
    return f1_ft


def main():
    t0 = time.time()
    print(f"DEVICE = {DEVICE} | IMG_SIZE = {IMG_SIZE} | BATCH = {BATCH}", flush=True)
    print(f"Pasul total: {EPOCHS_HEAD} head + {EPOCHS_FT} full = {EPOCHS_HEAD + EPOCHS_FT} epoci/dataset", flush=True)

    SPEC_V = vai_spec()
    f1_v = train_effnet_for(SPEC_V)

    SPEC_C = candid_spec()
    if SPEC_C is None:
        print("Candid camera nu este disponibil - sar.")
        f1_c = -1.0
    else:
        f1_c = train_effnet_for(SPEC_C)

    elapsed = time.time() - t0
    print(f"\n[KLAR] Antrenare gata in {elapsed/60:.1f} min.")
    print(f"   vai     val F1-macro = {f1_v:.4f}")
    print(f"   candid  val F1-macro = {f1_c:.4f}")
    print("\nRulez automat kaggle_export.py acum...")
    import kaggle_export
    kaggle_export.main()


if __name__ == "__main__":
    main()
