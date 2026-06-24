# -*- coding: utf-8 -*-
"""
Tema 2 IA - Valeanu Andrei (331CB)
Modul PyTorch pentru cele doua probleme de clasificare:
  - "Vai de pielea mea" (7 clase, imagini dermatoscopice ~130x100)
  - "You're on candid camera" (7 emotii, imagini 100x100)

Implementeaza tot ce cere PDF-ul:
  - augmentari (none / geom / color / all)
  - MLP (cu/fara dropout)
  - CNN cu max 4 conv + 2 FC (cu/fara BatchNorm)
  - finetuning ResNet-18 / MobileNet-V2 (cu/fara warmup)
  - tratarea dezechilibrului (weighted CE, WeightedRandomSampler)
  - inferenta cu TTA (horizontal flip) si ensemble
"""
from __future__ import annotations

import json
import math
import os
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

# -------------------- cai / config global --------------------

ROOT_CB = Path(__file__).resolve().parent
DATA_ROOT = ROOT_CB.parent
SUB_DIR = ROOT_CB / "submissions"
MODEL_DIR = ROOT_CB / "models"
SUB_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 0  # Windows: 0 evita probleme cu multiprocessing
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VAI_MEAN = (0.7646, 0.5464, 0.5712)
VAI_STD = (0.1410, 0.1532, 0.1706)

STUDENT = {"nume": "Valeanu", "prenume": "Andrei", "cod": "331CB"}
COD_BASENAME = f"Tema2-IA-{STUDENT['nume']}-{STUDENT['prenume']}-{STUDENT['cod']}"


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -------------------- DatasetSpec si descoperire date --------------------

@dataclass
class DatasetSpec:
    key: str
    name: str
    num_classes: int
    classes: list[str]
    train_csv: Path
    train_img_root: Path
    kaggle_csv: Path
    kaggle_img_root: Path
    submit_format: str  # "vai" sau "candid"
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


def _ensure_vai_csvs(root: Path) -> None:
    z = root / "vai-de-pielea-mea.zip"
    for name in ("train.csv", "kaggle_test.csv"):
        dst = root / name
        if dst.is_file():
            continue
        alt = root / "candid_camera" / name
        if alt.is_file():
            shutil.copy2(alt, dst)
            continue
        if z.is_file():
            with zipfile.ZipFile(z) as zf:
                if name in zf.namelist():
                    zf.extract(name, root)


def _ensure_candid(root: Path) -> Path | None:
    base = root / "candid_camera"
    base.mkdir(parents=True, exist_ok=True)
    if not (base / "DATASET" / "train").is_dir() and not (base / "train").is_dir():
        candidates = [base / "you-re-on-candid-camera.zip", root / "you-re-on-candid-camera.zip"]
        z = next((p for p in candidates if p.is_file()), None)
        if z is None:
            return None
        print(f"[tema2] Extrag {z.name} ...")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(base)
    return base


def vai_spec(root: Path = DATA_ROOT) -> DatasetSpec:
    _ensure_vai_csvs(root)
    if not (root / "train.csv").is_file():
        raise FileNotFoundError(f"Lipseste {root / 'train.csv'}")
    classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    return DatasetSpec(
        key="vai",
        name="Vai de pielea mea",
        num_classes=7,
        classes=classes,
        train_csv=root / "train.csv",
        train_img_root=root / "train",
        kaggle_csv=root / "kaggle_test.csv",
        kaggle_img_root=root / "kaggle_test",
        submit_format="vai",
        mean=VAI_MEAN,
        std=VAI_STD,
    )


def candid_spec(root: Path = DATA_ROOT) -> DatasetSpec | None:
    base = _ensure_candid(root)
    if base is None:
        return None
    train_csv = base / "splits" / "train.csv"
    if not train_csv.is_file():
        train_csv = base / "train.csv"
    remote_csv = base / "splits" / "remote_test.csv"
    if not train_csv.is_file() or not remote_csv.is_file():
        return None
    return DatasetSpec(
        key="candid",
        name="You're on candid camera",
        num_classes=7,
        classes=["1", "2", "3", "4", "5", "6", "7"],
        train_csv=train_csv,
        train_img_root=base,
        kaggle_csv=remote_csv,
        kaggle_img_root=base / "DATASET" / "test",
        submit_format="candid",
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )


# -------------------- Dataset PyTorch --------------------

def load_labeled_df(spec: DatasetSpec) -> pd.DataFrame:
    df = pd.read_csv(spec.train_csv)
    df.columns = [c.strip().lower() for c in df.columns]
    img_col = next((c for c in ("path", "imagine", "image", "filename", "file", "id") if c in df.columns), df.columns[0])
    lab_col = next((c for c in ("label", "diagnostic", "class", "target") if c in df.columns), df.columns[1])
    df = df.rename(columns={img_col: "imagine", lab_col: "label"})
    df["label"] = df["label"].astype(str)

    def _resolve(value: str) -> str:
        v = value.replace("\\", "/")
        for cand in (spec.train_img_root / v, spec.train_img_root / Path(v).name, Path(v)):
            if Path(cand).is_file():
                return str(cand)
        return str(spec.train_img_root / v)

    df["path"] = df["imagine"].astype(str).map(_resolve)
    df = df.loc[df["path"].map(lambda p: Path(p).is_file())].reset_index(drop=True)
    if len(df) == 0:
        raise RuntimeError(f"Nicio imagine gasita pentru {spec.name}")
    cls_to_idx = {c: i for i, c in enumerate(spec.classes)}
    if not set(df["label"]).issubset(cls_to_idx):
        new_classes = sorted(df["label"].unique())
        cls_to_idx = {c: i for i, c in enumerate(new_classes)}
        spec.classes = new_classes
        spec.num_classes = len(new_classes)
    df["y"] = df["label"].map(cls_to_idx).astype(int)
    return df


def stratified_split(df: pd.DataFrame, val_size: float = 0.15, seed: int = SEED):
    idx = np.arange(len(df))
    tr, va = train_test_split(idx, test_size=val_size, stratify=df["y"].values, random_state=seed)
    return df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True)


def subset_per_class(df: pd.DataFrame, per_class: int) -> pd.DataFrame:
    return df.groupby("y", group_keys=False).head(per_class).reset_index(drop=True)


class ImageCsvDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: Callable | None = None):
        self.paths = df["path"].astype(str).tolist()
        self.labels = df["y"].astype(int).tolist() if "y" in df.columns else [0] * len(df)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        img = Image.open(p).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


# -------------------- transformari / augmentari --------------------

def build_transform(kind: str, img_size: int, mean=IMAGENET_MEAN, std=IMAGENET_STD, train: bool = True):
    """kind: "eval" | "none" | "geom" | "color" | "all" """
    base = [transforms.Resize((img_size, img_size))]
    if not train or kind in ("eval", "none"):
        ops = base
    elif kind == "geom":
        ops = [
            transforms.Resize((int(img_size * 1.12), int(img_size * 1.12))),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
        ]
    elif kind == "color":
        ops = base + [
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            transforms.RandomApply([transforms.GaussianBlur(3)], p=0.25),
        ]
    elif kind == "all":
        ops = [
            transforms.Resize((int(img_size * 1.12), int(img_size * 1.12))),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            transforms.RandomApply([transforms.GaussianBlur(3)], p=0.25),
        ]
    else:
        ops = base
    ops += [transforms.ToTensor(), transforms.Normalize(mean=list(mean), std=list(std))]
    return transforms.Compose(ops)


# -------------------- modele --------------------

class MLPClassifier(nn.Module):
    """MLP cu flatten + 2 hidden + iesire. Optional dropout pentru ablatie."""

    def __init__(self, img_size: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        in_features = 3 * img_size * img_size
        layers: list[nn.Module] = [nn.Flatten()]
        layers += [nn.Linear(in_features, 512), nn.ReLU(inplace=True)]
        if dropout > 0:
            layers += [nn.Dropout(dropout)]
        layers += [nn.Linear(512, 128), nn.ReLU(inplace=True)]
        if dropout > 0:
            layers += [nn.Dropout(dropout)]
        layers += [nn.Linear(128, num_classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallCNN(nn.Module):
    """4 Conv -> GlobalAvgPool -> 2 FC (Linear). Restrictia PDF."""

    def __init__(self, num_classes: int, use_bn: bool = True, dropout: float = 0.3):
        super().__init__()
        norm = (lambda c: nn.BatchNorm2d(c)) if use_bn else (lambda c: nn.Identity())
        bias = not use_bn

        def block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=bias),
                norm(out_c),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(3, 32),
            nn.MaxPool2d(2),
            block(32, 64),
            nn.MaxPool2d(2),
            block(64, 128),
            nn.MaxPool2d(2),
            block(128, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_finetune(backbone: str, num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    """ResNet-18 sau MobileNet-V2 preantrenate; ultimul strat inlocuit cu num_classes."""
    backbone = backbone.lower()
    if backbone in ("resnet18", "resnet"):
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        if freeze_backbone:
            for p in m.parameters():
                p.requires_grad = False
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif backbone in ("mobilenet", "mobilenet_v2", "mobilenetv2"):
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        if freeze_backbone:
            for p in m.parameters():
                p.requires_grad = False
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"backbone necunoscut: {backbone}")
    return m


def unfreeze_backbone(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True


def unfreeze_last_blocks(model: nn.Module, backbone: str) -> None:
    """Pentru viteza pe CPU: dezgheata doar ultimul bloc + capul."""
    backbone = backbone.lower()
    for p in model.parameters():
        p.requires_grad = False
    if backbone in ("resnet18", "resnet"):
        for name, p in model.named_parameters():
            if name.startswith("layer4") or name.startswith("fc"):
                p.requires_grad = True
    elif backbone in ("mobilenet", "mobilenet_v2", "mobilenetv2"):
        for name, p in model.named_parameters():
            if name.startswith("features.18") or name.startswith("classifier"):
                p.requires_grad = True
    else:
        for p in model.parameters():
            p.requires_grad = True


# -------------------- antrenare / evaluare --------------------

@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    val_f1: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)


def class_weights_from(y: Iterable[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(np.asarray(list(y)), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (num_classes * counts)
    return torch.from_numpy(w).float()


def sampler_for_balance(y: Iterable[int]) -> WeightedRandomSampler:
    y_arr = np.asarray(list(y))
    counts = np.bincount(y_arr)
    inv = 1.0 / np.maximum(counts, 1)
    weights = inv[y_arr]
    return WeightedRandomSampler(torch.from_numpy(weights).double(), num_samples=len(weights), replacement=True)


def _run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    running_loss = 0.0
    correct = 0
    total = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        if train:
            loss.backward()
            optimizer.step()
        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        if not train:
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(preds.detach().cpu().tolist())
    avg_loss = running_loss / max(total, 1)
    acc = correct / max(total, 1)
    f1m = f1_score(y_true, y_pred, average="macro") if (not train and y_true) else 0.0
    return avg_loss, acc, f1m


def make_loaders(
    spec: DatasetSpec,
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    img_size: int,
    batch_size: int,
    augment: str,
    use_imagenet_norm: bool,
    use_sampler: bool = False,
):
    mean = IMAGENET_MEAN if use_imagenet_norm else spec.mean
    std = IMAGENET_STD if use_imagenet_norm else spec.std
    tf_tr = build_transform(augment, img_size, mean=mean, std=std, train=True)
    tf_va = build_transform("eval", img_size, mean=mean, std=std, train=False)
    ds_tr = ImageCsvDataset(df_tr, transform=tf_tr)
    ds_va = ImageCsvDataset(df_va, transform=tf_va)
    sampler = sampler_for_balance(df_tr["y"].tolist()) if use_sampler else None
    shuffle = sampler is None
    loader_tr = DataLoader(
        ds_tr,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        drop_last=True,
    )
    loader_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)
    return loader_tr, loader_va


def train_model(
    model: nn.Module,
    loader_tr: DataLoader,
    loader_va: DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float = 1e-4,
    class_weight: torch.Tensor | None = None,
    device: torch.device = DEVICE,
    use_warmup: bool = False,
    warmup_epochs: int = 1,
    verbose: bool = True,
) -> History:
    """AdamW + optional warmup liniar + cosine annealing. Pastreaza modelul cu cel mai bun F1 val."""
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(weight=class_weight.to(device) if class_weight is not None else None)

    schedulers = []
    milestones: list[int] = []
    if use_warmup and warmup_epochs > 0:
        warm = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda e: (e + 1) / max(warmup_epochs, 1))
        schedulers.append(warm)
        milestones.append(warmup_epochs)
    cosine_T = max(epochs - (warmup_epochs if use_warmup else 0), 1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cosine_T)
    schedulers.append(cosine)
    scheduler = (
        torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=schedulers, milestones=milestones)
        if len(schedulers) > 1
        else schedulers[0]
    )

    history = History()
    best_f1 = -1.0
    best_state: dict | None = None
    for ep in range(epochs):
        tr_loss, tr_acc, _ = _run_epoch(model, loader_tr, criterion, optimizer, device, train=True)
        with torch.no_grad():
            va_loss, va_acc, va_f1 = _run_epoch(model, loader_va, criterion, optimizer, device, train=False)
        history.train_loss.append(tr_loss)
        history.train_acc.append(tr_acc)
        history.val_loss.append(va_loss)
        history.val_acc.append(va_acc)
        history.val_f1.append(va_f1)
        history.lr.append(optimizer.param_groups[0]["lr"])
        if verbose:
            print(
                f"  ep {ep+1:02d}/{epochs} | train loss={tr_loss:.4f} acc={tr_acc:.3f}"
                f" | val loss={va_loss:.4f} acc={va_acc:.3f} F1={va_f1:.4f}"
                f" | lr={optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )
        scheduler.step()
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device = DEVICE) -> dict:
    model.to(device).eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        y_true.extend(labels.tolist())
    acc = float(np.mean(np.array(y_pred) == np.array(y_true))) if y_true else 0.0
    f1m = float(f1_score(y_true, y_pred, average="macro")) if y_true else 0.0
    f1u = float(f1_score(y_true, y_pred, average="micro")) if y_true else 0.0
    cm = confusion_matrix(y_true, y_pred).tolist() if y_true else []
    return {"acc": acc, "f1_macro": f1m, "f1_micro": f1u, "confusion_matrix": cm}


# -------------------- predictie pe Kaggle --------------------

def _resolve_kaggle_df(spec: DatasetSpec) -> pd.DataFrame:
    df = pd.read_csv(spec.kaggle_csv)
    df.columns = [c.strip().lower() for c in df.columns]
    img_col = next((c for c in ("path", "id", "imagine", "image", "filename", "file") if c in df.columns), df.columns[0])
    id_col = next((c for c in ("id", "imagine", "image", "filename", "file") if c in df.columns), img_col)

    by_name: dict[str, str] | None = None

    def _resolve(value: str) -> str:
        nonlocal by_name
        v = str(value).replace("\\", "/")
        for cand in (spec.kaggle_img_root / v, spec.kaggle_img_root / Path(v).name, Path(v)):
            if Path(cand).is_file():
                return str(cand)
        if by_name is None:
            by_name = {p.name: str(p) for p in spec.kaggle_img_root.rglob("*.jpg")}
        name = Path(v).name
        return by_name.get(name, str(spec.kaggle_img_root / v))

    paths = df[img_col].astype(str).map(_resolve).tolist()
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Lipsesc {len(missing)} imagini Kaggle. Ex: {missing[:3]}")
    return pd.DataFrame({"id_raw": df[id_col].astype(str), "path": paths})


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    spec: DatasetSpec,
    img_size: int,
    batch_size: int,
    use_imagenet_norm: bool,
    tta: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    df_in = _resolve_kaggle_df(spec)
    mean = IMAGENET_MEAN if use_imagenet_norm else spec.mean
    std = IMAGENET_STD if use_imagenet_norm else spec.std
    tf = build_transform("eval", img_size, mean=mean, std=std, train=False)
    ds = ImageCsvDataset(pd.DataFrame({"path": df_in["path"], "y": 0}), transform=tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    model.to(DEVICE).eval()
    chunks: list[np.ndarray] = []
    for images, _ in loader:
        images = images.to(DEVICE)
        p1 = F.softmax(model(images), dim=1)
        if tta:
            p2 = F.softmax(model(torch.flip(images, dims=[3])), dim=1)
            p = (p1 + p2) / 2.0
        else:
            p = p1
        chunks.append(p.cpu().numpy())
    return df_in, np.concatenate(chunks, axis=0)


def predict_ensemble(
    models_list: list[nn.Module],
    spec: DatasetSpec,
    img_size: int,
    batch_size: int,
    use_imagenet_norm: bool,
    weights: list[float] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    if not models_list:
        raise ValueError("Lista de modele goala")
    if weights is None:
        weights = [1.0] * len(models_list)
    w = np.asarray(weights, dtype=np.float32)
    w = w / w.sum()
    accum: np.ndarray | None = None
    df_in: pd.DataFrame | None = None
    for m, wi in zip(models_list, w):
        df_cur, probs = predict_proba(m, spec, img_size, batch_size, use_imagenet_norm, tta=True)
        accum = probs * float(wi) if accum is None else accum + probs * float(wi)
        df_in = df_cur if df_in is None else df_in
    return df_in, accum


def save_submission(df_in: pd.DataFrame, probs: np.ndarray, spec: DatasetSpec, out_path: Path) -> Path:
    yhat = probs.argmax(axis=1)
    labels = [spec.classes[int(i)] for i in yhat]
    ids = df_in["id_raw"].astype(str).map(lambda v: Path(v).name).tolist()
    ids = [i if i.lower().endswith(".jpg") else f"{i}.jpg" for i in ids]
    if spec.submit_format == "vai":
        cls_to_idx = {c: i for i, c in enumerate(spec.classes)}
        sub = pd.DataFrame({"Id": ids, "Prediction": [cls_to_idx[l] for l in labels]})
    else:
        sub = pd.DataFrame({"id": ids, "label": labels})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    return out_path


# -------------------- utilitare salvare --------------------

def save_model(model: nn.Module, spec: DatasetSpec, tag: str) -> Path:
    p = MODEL_DIR / f"{spec.key}_{tag}.pt"
    torch.save({"state_dict": model.state_dict(), "classes": spec.classes}, p)
    return p


def load_state(model: nn.Module, path: Path) -> nn.Module:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(obj["state_dict"])
    return model
