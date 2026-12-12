"""
ConvNeXt-Tiny skin disease classifier.

Architecture:
  timm convnext_tiny (ImageNet pretrained)
  → Replace classifier head with Linear(768 → num_classes)
  → Output: logits  +  768-d feature embedding for fusion

Training uses class-weighted CrossEntropyLoss to handle the severe
imbalance across the 20 skin disease categories.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from app.utils.logger import get_logger

logger = get_logger(__name__)

NUM_CLASSES = 20
EMBEDDING_DIM = 768   # ConvNeXt-Tiny final feature width


# ── Model definition ──────────────────────────────────────────────────────────

class ConvNeXtSkinClassifier(nn.Module):
    """
    ConvNeXt-Tiny with a custom classification head.

    Forward returns:
        logits    : (B, num_classes)  — for loss + softmax
        embedding : (B, EMBEDDING_DIM) — for multimodal fusion
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        import timm

        # Load backbone — drop the default head
        self.backbone = timm.create_model(
            "convnext_tiny",
            pretrained=pretrained,
            num_classes=0,          # remove classifier
            global_pool="avg",      # global average pool → flat vector
        )

        # New head
        self.classifier = nn.Sequential(
            nn.LayerNorm(EMBEDDING_DIM),
            nn.Dropout(p=0.3),
            nn.Linear(EMBEDDING_DIM, num_classes),
        )

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.backbone(x)          # (B, 768)
        logits    = self.classifier(embedding) # (B, num_classes)
        return logits, embedding


# ── Loss with class weights ───────────────────────────────────────────────────

def build_weighted_loss(
    class_counts: list[int],
    device: torch.device,
) -> nn.CrossEntropyLoss:
    """
    Inverse-frequency class weights so rare classes are penalised more.

    Args:
        class_counts: number of training samples per class (index-aligned)
        device: where to put the weight tensor
    """
    counts = torch.tensor(class_counts, dtype=torch.float32)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * len(counts)   # normalise
    logger.info("Class weights range: %.4f – %.4f", weights.min().item(), weights.max().item())
    return nn.CrossEntropyLoss(weight=weights.to(device))


# ── Inference helper ──────────────────────────────────────────────────────────

def predict_image(
    model: ConvNeXtSkinClassifier,
    image_tensor: torch.Tensor,
    class_mapping: dict[int, str],
    device: torch.device,
    top_k: int = 3,
) -> dict[str, Any]:
    """
    Run inference on a single pre-processed image tensor.

    Args:
        model         : loaded ConvNeXtSkinClassifier in eval mode
        image_tensor  : (1, 3, 224, 224) float32 tensor
        class_mapping : {0: "Acne and Rosacea Photos", ...}
        device        : cpu or cuda
        top_k         : number of top predictions to return

    Returns dict with:
        predicted_class  : str
        confidence       : float (0–1)
        top_k_predictions: list[{"class_name": str, "confidence": float}]
        embedding        : list[float]  (768-d, for fusion)
    """
    model.eval()
    with torch.no_grad():
        tensor = image_tensor.to(device)
        logits, embedding = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]          # (num_classes,)

    top_probs, top_indices = torch.topk(probs, k=min(top_k, len(class_mapping)))

    top_k_predictions = [
        {
            "class_name": class_mapping[idx.item()],
            "confidence": round(prob.item(), 4),
        }
        for prob, idx in zip(top_probs, top_indices)
    ]

    class_scores = [
        {"class_name": class_mapping[i], "confidence": round(float(probs[i].item()), 4)}
        for i in range(len(class_mapping))
    ]

    return {
        "predicted_class": top_k_predictions[0]["class_name"],
        "class_scores": class_scores,
        "confidence": top_k_predictions[0]["confidence"],
        "top_k_predictions": top_k_predictions,
        "embedding": embedding[0].cpu().tolist(),
    }


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def save_checkpoint(
    model: ConvNeXtSkinClassifier,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    state = {
        "model_state_dict": model.state_dict(),
        "num_classes": model.num_classes,
        "metadata": metadata or {},
    }
    torch.save(state, path)
    logger.info("Checkpoint saved → %s", path)


def load_checkpoint(
    path: str | Path,
    device: torch.device | None = None,
) -> ConvNeXtSkinClassifier:
    if device is None:
        device = torch.device("cpu")
    state = torch.load(path, map_location=device)
    num_classes = state.get("num_classes", NUM_CLASSES)
    model = ConvNeXtSkinClassifier(num_classes=num_classes, pretrained=False)
    model.load_state_dict(state["model_state_dict"])
    model.checkpoint_metadata = state.get("metadata", {})
    model.to(device)
    model.eval()
    logger.info("Loaded checkpoint from %s (num_classes=%d)", path, num_classes)
    return model


def load_class_mapping(path: str | Path) -> dict[int, str]:
    with open(path) as f:
        raw = json.load(f)
    # Support both {0: "name"} and {"0": "name"}
    return {int(k): v for k, v in raw.items()}
