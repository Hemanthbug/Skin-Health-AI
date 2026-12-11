"""
Model Loader — Singleton
========================
Loads ConvNeXt once at startup and keeps it in memory.
Phase 4 (prediction API) imports get_image_model() to run inference.
"""

from __future__ import annotations

import torch

from app.utils.logger import get_logger

logger = get_logger(__name__)

# ── Module-level singletons ───────────────────────────────────────────────────
_model = None
_class_mapping: dict[int, str] = {}
_device: torch.device | None = None
_model_info: dict = {}


def get_device() -> torch.device:
    global _device
    if _device is None:
        if torch.cuda.is_available():
            _device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            _device = torch.device("mps")
        else:
            _device = torch.device("cpu")
        logger.info("Inference device: %s", _device)
    return _device


def load_image_model(model_path: str, class_mapping_path: str) -> bool:
    """
    Load ConvNeXt checkpoint and class mapping into module singletons.

    Returns True if successful, False if files are missing (model not yet trained).
    """
    global _model, _class_mapping, _model_info
    from pathlib import Path

    mp = Path(model_path)
    cp = Path(class_mapping_path)

    if not mp.exists():
        logger.warning(
            "ConvNeXt checkpoint not found at %s. "
            "Train the model first: python notebooks/02_train_convnext.py",
            mp,
        )
        return False

    if not cp.exists():
        logger.warning("class_mapping.json not found at %s.", cp)
        return False

    try:
        from app.ml.image_model import load_checkpoint, load_class_mapping

        device = get_device()
        candidate = load_checkpoint(mp, device)
        mapping = load_class_mapping(cp)
        if set(mapping) != set(range(candidate.num_classes)) or len(set(mapping.values())) != len(mapping):
            raise ValueError("Class mapping must uniquely label every checkpoint output")
        embedded = getattr(candidate, "checkpoint_metadata", {}).get("class_mapping")
        if embedded and {int(k):v for k,v in embedded.items()} != mapping:
            raise ValueError("Class mapping order differs from the checkpoint metadata")
        import hashlib
        _model, _class_mapping = candidate, mapping
        _model_info = {
            "name": "ConvNeXt-Tiny", "classes": len(mapping), "calibrated": False,
            "version": hashlib.sha256(mp.read_bytes()).hexdigest()[:16],
        }
        logger.info(
            "ConvNeXt loaded: %d classes, device=%s", len(_class_mapping), device
        )
        return True
    except Exception as exc:
        _model, _class_mapping, _model_info = None, {}, {}
        logger.error("Failed to load ConvNeXt: %s", exc)
        return False


def get_image_model():
    """Return the loaded model. Raises if not loaded."""
    if _model is None:
        from app.utils.exceptions import ModelNotReadyException
        raise ModelNotReadyException()
    return _model


def get_class_mapping() -> dict[int, str]:
    return _class_mapping


def is_model_loaded() -> bool:
    return _model is not None


def get_model_info() -> dict:
    return dict(_model_info)
