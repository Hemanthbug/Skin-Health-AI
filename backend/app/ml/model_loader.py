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
_preprocessing: str = "center-crop-224"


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

    if mp.exists():
        from app.ml.research_classifier import is_candidate_checkpoint, is_ensemble_manifest
        if is_ensemble_manifest(mp):
            return _load_research_ensemble(mp)
        if is_candidate_checkpoint(mp):
            return _load_research_candidate(mp)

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
        global _preprocessing
        _model, _class_mapping, _preprocessing = candidate, mapping, "center-crop-224"
        _model_info = {
            "name": "ConvNeXt-Tiny", "classes": len(mapping), "calibrated": False,
            "version": hashlib.sha256(mp.read_bytes()).hexdigest()[:16],
            "preprocessing": _preprocessing,
        }
        _attach_policy(mp)
        logger.info(
            "ConvNeXt loaded: %d classes, device=%s", len(_class_mapping), device
        )
        return True
    except Exception as exc:
        _model, _class_mapping, _model_info = None, {}, {}
        logger.error("Failed to load ConvNeXt: %s", exc)
        return False


def _load_research_candidate(mp) -> bool:
    """Load a research-classifier checkpoint. Its class list is embedded, so
    CLASS_MAPPING_PATH is not used for it."""
    global _model, _class_mapping, _model_info, _preprocessing
    try:
        import hashlib
        from app.ml.research_classifier import AppModelAdapter, describe, load_candidate
        device = get_device()
        inner, classes = load_candidate(mp)
        if len(set(classes)) != len(classes):
            raise ValueError("Candidate class list has duplicates")
        _model = AppModelAdapter(inner, classes).to(device).eval()
        _class_mapping = dict(enumerate(classes))
        _preprocessing = "full-image-pad-224"
        _model_info = {
            "name": f"{describe(inner)} (fine-tuned)", "classes": len(classes),
            "calibrated": False, "version": hashlib.sha256(mp.read_bytes()).hexdigest()[:16],
            "preprocessing": _preprocessing,
        }
        _attach_policy(mp)
        logger.info("Research candidate loaded: %d classes, device=%s, preprocessing=%s",
                    len(classes), device, _preprocessing)
        return True
    except Exception as exc:
        _model, _class_mapping, _model_info = None, {}, {}
        logger.error("Failed to load research candidate: %s", exc)
        return False


def _load_research_ensemble(mp) -> bool:
    """Load a JSON manifest of research-classifier checkpoints and average them."""
    global _model, _class_mapping, _model_info, _preprocessing
    try:
        import hashlib
        from app.ml.research_classifier import EnsembleAdapter, describe, load_ensemble
        device = get_device()
        members, classes, files = load_ensemble(mp)
        if len(set(classes)) != len(classes):
            raise ValueError("Ensemble class list has duplicates")
        digest = hashlib.sha256(mp.read_bytes())
        for f in files:
            digest.update(f.read_bytes())
        _model = EnsembleAdapter(members, classes).to(device).eval()
        _class_mapping = dict(enumerate(classes))
        _preprocessing = "full-image-pad-224"
        _model_info = {
            "name": "Ensemble: " + " + ".join(describe(m) for m in members), "classes": len(classes),
            "calibrated": False, "version": digest.hexdigest()[:16],
            "preprocessing": _preprocessing,
        }
        _attach_policy(mp)
        logger.info("Research ensemble loaded: %d members, %d classes, device=%s",
                    len(members), len(classes), device)
        return True
    except Exception as exc:
        _model, _class_mapping, _model_info = None, {}, {}
        logger.error("Failed to load research ensemble: %s", exc)
        return False


def _attach_policy(mp) -> None:
    from app.ml.confidence_policy import load_policy
    policy = load_policy(mp, _model_info["version"])
    _model_info["confidence_policy"] = policy
    _model_info["calibrated"] = policy is not None


def get_confidence_policy() -> dict | None:
    return _model_info.get("confidence_policy")


def get_inference_transform():
    """Preprocessing that matches the loaded model."""
    if _preprocessing == "full-image-pad-224":
        from app.ml.research_classifier import research_transform
        return research_transform()
    from app.ml.transforms import get_transforms
    return get_transforms("inference")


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
