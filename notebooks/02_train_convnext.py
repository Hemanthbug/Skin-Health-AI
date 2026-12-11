"""
ConvNeXt-Tiny Skin Disease Classifier — Training Script
========================================================

Usage (from project root):
    python notebooks/02_train_convnext.py

All outputs are saved to models/:
    convnext_skin_best.pth       — best checkpoint (by val macro-F1)
    class_mapping.json           — {index: class_name}
    training_history.json        — per-epoch metrics
    confusion_matrix.png         — on test set
    classification_report.txt    — per-class precision/recall/F1

Dataset expected at:
    data/raw_images/train/<class_folder>/...
    data/raw_images/test/<class_folder>/...
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# ── Ensure project root is on sys.path ────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import matplotlib
matplotlib.use("Agg")   # headless — no display needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder

from app.ml.image_model import (
    ConvNeXtSkinClassifier,
    build_weighted_loss,
    save_checkpoint,
)
from app.ml.transforms import get_transforms

# ── Config ────────────────────────────────────────────────────────────────────

CFG = {
    # Paths (relative to project root)
    "train_dir":        "data/raw_images/train",
    "test_dir":         "data/raw_images/test",
    "output_dir":       "models/candidates/convnext-retrain",

    # Training
    "epochs":           30,
    "batch_size":       32,
    "num_workers":      4,
    "val_split":        0.2,        # fraction of train set used for validation
    "random_seed":      42,

    # Optimiser
    "lr":               1e-4,
    "weight_decay":     1e-2,

    # Scheduler (CosineAnnealingLR)
    "min_lr":           1e-6,

    # Early stopping
    "patience":         5,          # stop if val macro-F1 doesn't improve

    # Model
    "num_classes":      20,
    "pretrained":       True,
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] CUDA: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[Device] Apple MPS (M-series)")
    else:
        device = torch.device("cpu")
        print("[Device] CPU")
    return device


# ── Dataset preparation ───────────────────────────────────────────────────────

def build_datasets(cfg: dict) -> tuple:
    """
    Returns (train_dataset, val_dataset, test_dataset, class_to_idx).
    Stratified train/val split using sklearn.
    """
    from sklearn.model_selection import train_test_split

    full_train = ImageFolder(cfg["train_dir"], transform=get_transforms("train"))
    test_ds    = ImageFolder(cfg["test_dir"],  transform=get_transforms("test"))

    # ImageFolder assigns indices independently: a missing class shifts labels.
    unknown = set(test_ds.classes) - set(full_train.classes)
    if unknown:
        raise ValueError(f"Test classes missing training data: {sorted(unknown)}. Add training data before retraining all classes.")
    remap = {i: full_train.class_to_idx[name] for i, name in enumerate(test_ds.classes)}
    test_ds.samples = [(path, remap[label]) for path, label in test_ds.samples]
    test_ds.targets = [label for _, label in test_ds.samples]
    test_ds.imgs = test_ds.samples
    test_ds.class_to_idx = dict(full_train.class_to_idx)
    test_ds.classes = list(full_train.classes)

    # Collect all (path, label) pairs for stratified split
    targets = [s[1] for s in full_train.samples]
    indices = list(range(len(full_train)))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=cfg["val_split"],
        stratify=targets,
        random_state=cfg["random_seed"],
    )

    # Subset datasets — val uses val_transforms
    from torch.utils.data import Subset
    train_sub = Subset(full_train, train_idx)

    # Val subset with val transforms
    val_full = ImageFolder(cfg["train_dir"], transform=get_transforms("val"))
    val_sub  = Subset(val_full, val_idx)

    class_to_idx = full_train.class_to_idx
    return train_sub, val_sub, test_ds, class_to_idx, targets, train_idx


def build_weighted_sampler(targets: list[int], train_idx: list[int]) -> WeightedRandomSampler:
    """WeightedRandomSampler — over-samples minority classes during training."""
    train_targets = [targets[i] for i in train_idx]
    class_counts  = np.bincount(train_targets)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = [class_weights[t] for t in train_targets]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float32),
        num_samples=len(sample_weights),
        replacement=True,
    )


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(
    all_preds: list[int],
    all_labels: list[int],
    num_classes: int,
) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        precision_recall_fscore_support,
    )

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds,
        average="macro",
        zero_division=0,
        labels=list(range(num_classes)),
    )
    return {
        "accuracy":  round(float(acc), 4),
        "precision": round(float(precision), 4),
        "recall":    round(float(recall), 4),
        "macro_f1":  round(float(f1), 4),
    }


# ── One epoch ────────────────────────────────────────────────────────────────

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    phase: str,
) -> tuple[float, dict]:
    """Run one train or val epoch. Returns (avg_loss, metrics_dict)."""
    is_train = phase == "train"
    model.train() if is_train else model.eval()

    running_loss = 0.0
    all_preds:  list[int] = []
    all_labels: list[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, (images, labels) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            logits, _ = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().tolist())

            if is_train and (batch_idx + 1) % 20 == 0:
                print(
                    f"  [{phase}] batch {batch_idx+1}/{len(loader)} "
                    f"loss={loss.item():.4f}",
                    flush=True,
                )

    avg_loss = running_loss / len(loader.dataset)
    metrics  = compute_metrics(all_preds, all_labels, num_classes=model.num_classes)
    return avg_loss, metrics


# ── Confusion matrix ──────────────────────────────────────────────────────────

def save_confusion_matrix(
    model: nn.Module,
    loader: DataLoader,
    class_names: list[str],
    device: torch.device,
    save_path: str,
) -> None:
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits, _ = model(images)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.tolist())

    cm = confusion_matrix(all_labels, all_preds)

    # Short class names for readability
    short = [c[:22] for c in class_names]

    fig, ax = plt.subplots(figsize=(18, 16))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=short, yticklabels=short,
        ax=ax, linewidths=0.3,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix — Test Set", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Saved] Confusion matrix → {save_path}")


def save_classification_report(
    model: nn.Module,
    loader: DataLoader,
    class_names: list[str],
    device: torch.device,
    save_path: str,
) -> None:
    from sklearn.metrics import classification_report

    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits, _ = model(images)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.tolist())

    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    with open(save_path, "w") as f:
        f.write(report)
    print(f"[Saved] Classification report → {save_path}")
    print("\nClassification Report:\n")
    print(report)


# ── Training curve plot ───────────────────────────────────────────────────────

def plot_training_curves(history: list[dict], save_path: str) -> None:
    epochs = list(range(1, len(history) + 1))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("ConvNeXt Training Curves", fontsize=14)

    metrics = [
        ("loss",      "Loss",       "train_loss",   "val_loss"),
        ("accuracy",  "Accuracy",   "train_acc",    "val_acc"),
        ("macro_f1",  "Macro-F1",   "train_f1",     "val_f1"),
        ("precision", "Precision",  "train_prec",   "val_prec"),
    ]

    for ax, (key, title, tk, vk) in zip(axes.flat, metrics):
        t_vals = [h[tk] for h in history]
        v_vals = [h[vk] for h in history]
        ax.plot(epochs, t_vals, label="Train", marker="o", markersize=3)
        ax.plot(epochs, v_vals, label="Val",   marker="s", markersize=3)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Saved] Training curves → {save_path}")


# ── Main training loop ────────────────────────────────────────────────────────

def train(cfg: dict) -> None:
    set_seed(cfg["random_seed"])
    device = get_device()
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Datasets ──────────────────────────────────────────────────────────────
    print("\n[1/6] Loading datasets...")
    train_ds, val_ds, test_ds, class_to_idx, targets, train_idx = build_datasets(cfg)

    # class_to_idx: {folder_name: index}
    idx_to_class: dict[int, str] = {v: k for k, v in class_to_idx.items()}
    class_names  = [idx_to_class[i] for i in range(len(idx_to_class))]

    print(f"  Train: {len(train_ds):,}  Val: {len(val_ds):,}  Test: {len(test_ds):,}")
    print(f"  Classes: {len(class_names)}")

    cfg["num_classes"] = len(class_names)

    # ── Class counts for weighted loss ────────────────────────────────────────
    train_labels = [targets[i] for i in train_idx]
    class_counts = np.bincount(train_labels, minlength=cfg["num_classes"]).tolist()

    # ── Samplers & loaders ────────────────────────────────────────────────────
    sampler = build_weighted_sampler(targets, train_idx)

    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"],
        sampler=sampler,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )

    # ── Model, loss, optimiser ────────────────────────────────────────────────
    print("\n[2/6] Building model...")
    model     = ConvNeXtSkinClassifier(num_classes=cfg["num_classes"], pretrained=cfg["pretrained"])
    model     = model.to(device)
    # The sampler already balances classes; do not weight the loss a second time.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["epochs"],
        eta_min=cfg["min_lr"],
    )

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Total parameters: {total_params:.1f}M")

    # ── Save class mapping ────────────────────────────────────────────────────
    class_mapping_path = output_dir / "class_mapping.json"
    with open(class_mapping_path, "w") as f:
        json.dump(idx_to_class, f, indent=2)
    print(f"[Saved] class_mapping.json ({len(idx_to_class)} classes)")

    # ── Training loop ─────────────────────────────────────────────────────────
    print("\n[3/6] Training...\n")

    best_val_f1   = 0.0
    patience_left = cfg["patience"]
    history: list[dict] = []

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        print(f"── Epoch {epoch}/{cfg['epochs']} ──────────────────────────")

        train_loss, train_m = run_epoch(model, train_loader, criterion, optimizer, device, "train")
        val_loss,   val_m   = run_epoch(model, val_loader,   criterion, None,      device, "val")

        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]
        elapsed = time.time() - t0

        print(
            f"  Train  loss={train_loss:.4f}  acc={train_m['accuracy']:.4f}  "
            f"prec={train_m['precision']:.4f}  rec={train_m['recall']:.4f}  "
            f"F1={train_m['macro_f1']:.4f}"
        )
        print(
            f"  Val    loss={val_loss:.4f}    acc={val_m['accuracy']:.4f}  "
            f"prec={val_m['precision']:.4f}  rec={val_m['recall']:.4f}  "
            f"F1={val_m['macro_f1']:.4f}"
        )
        print(f"  LR={lr_now:.2e}  time={elapsed:.0f}s")

        history.append({
            "epoch":      epoch,
            "train_loss": train_loss,
            "val_loss":   val_loss,
            "train_acc":  train_m["accuracy"],
            "val_acc":    val_m["accuracy"],
            "train_prec": train_m["precision"],
            "val_prec":   val_m["precision"],
            "train_rec":  train_m["recall"],
            "val_rec":    val_m["recall"],
            "train_f1":   train_m["macro_f1"],
            "val_f1":     val_m["macro_f1"],
            "lr":         lr_now,
        })

        # Save best model
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            patience_left = cfg["patience"]
            save_checkpoint(
                model,
                output_dir / "convnext_skin_best.pth",
                metadata={
                    "epoch": epoch,
                    "val_macro_f1": best_val_f1,
                    "val_accuracy": val_m["accuracy"],
                    "num_classes": cfg["num_classes"],
                    "class_mapping_path": str(class_mapping_path),
                    "class_mapping": idx_to_class,
                    "preprocessing": "resize256-centercrop224-imagenet",
                },
            )
            print(f"  ★ New best val macro-F1: {best_val_f1:.4f} — checkpoint saved")
        else:
            patience_left -= 1
            print(f"  No improvement. Patience: {patience_left}/{cfg['patience']}")
            if patience_left == 0:
                print(f"\n[Early stopping] No improvement for {cfg['patience']} epochs.")
                break

    # ── Save training history ──────────────────────────────────────────────────
    print("\n[4/6] Saving training artefacts...")
    history_path = output_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[Saved] training_history.json ({len(history)} epochs)")

    plot_training_curves(history, str(output_dir / "training_curves.png"))

    # ── Test evaluation ───────────────────────────────────────────────────────
    print("\n[5/6] Evaluating on test set...")
    # Reload best checkpoint for test eval
    from app.ml.image_model import load_checkpoint
    best_model = load_checkpoint(output_dir / "convnext_skin_best.pth", device)

    test_loss, test_m = run_epoch(best_model, test_loader, criterion, None, device, "val")
    print(
        f"\n  Test  loss={test_loss:.4f}  acc={test_m['accuracy']:.4f}  "
        f"prec={test_m['precision']:.4f}  rec={test_m['recall']:.4f}  "
        f"F1={test_m['macro_f1']:.4f}"
    )

    # Confusion matrix (needs seaborn — install if absent)
    try:
        save_confusion_matrix(
            best_model, test_loader, class_names, device,
            str(output_dir / "confusion_matrix.png"),
        )
    except ImportError:
        print("[Skip] seaborn not installed — skipping confusion matrix. Run: pip install seaborn")

    save_classification_report(
        best_model, test_loader, class_names, device,
        str(output_dir / "classification_report.txt"),
    )

    # ── Final summary ──────────────────────────────────────────────────────────
    print("\n[6/6] Training complete.")
    print("=" * 60)
    print(f"  Best val macro-F1 : {best_val_f1:.4f}")
    print(f"  Test macro-F1     : {test_m['macro_f1']:.4f}")
    print(f"  Test accuracy     : {test_m['accuracy']:.4f}")
    print("=" * 60)
    print(f"\nAll outputs in: {output_dir.resolve()}/")
    print("  convnext_skin_best.pth")
    print("  class_mapping.json")
    print("  training_history.json")
    print("  training_curves.png")
    print("  confusion_matrix.png")
    print("  classification_report.txt")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train ConvNeXt skin disease classifier")
    parser.add_argument("--epochs",     type=int,   default=CFG["epochs"])
    parser.add_argument("--batch_size", type=int,   default=CFG["batch_size"])
    parser.add_argument("--lr",         type=float, default=CFG["lr"])
    parser.add_argument("--train_dir",  type=str,   default=CFG["train_dir"])
    parser.add_argument("--test_dir",   type=str,   default=CFG["test_dir"])
    parser.add_argument("--output_dir", type=str,   default=CFG["output_dir"])
    parser.add_argument("--no_pretrained", action="store_true")
    args = parser.parse_args()

    CFG.update({
        "epochs":     args.epochs,
        "batch_size": args.batch_size,
        "lr":         args.lr,
        "train_dir":  args.train_dir,
        "test_dir":   args.test_dir,
        "output_dir": args.output_dir,
        "pretrained": not args.no_pretrained,
    })

    # Validate dataset paths
    for key in ("train_dir", "test_dir"):
        p = Path(CFG[key])
        if not p.exists():
            print(f"[ERROR] {key} not found: {p.resolve()}")
            print("  Make sure your dataset is at data/raw_images/train/ and data/raw_images/test/")
            sys.exit(1)

    train(CFG)
