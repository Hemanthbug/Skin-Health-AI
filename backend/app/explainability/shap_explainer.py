"""Environmental feature utilities. No synthetic attributions are served."""
from __future__ import annotations

import uuid
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

warnings.filterwarnings("ignore", category=FutureWarning)


# ── Feature names (fixed order, must match build_feature_vector) ──────────────

ENV_FEATURE_NAMES = [
    "Temperature",
    "Humidity",
    "UV Index",
    "AQI",
    "PM2.5",
    "PM10",
]

STRUCT_FEATURE_NAMES = [
    "Epidermal involvement",
    "Dermal involvement",
    "Subcutaneous involvement",
    "Skin depth",
    "Risk level",
    "Disease group",
]

ALL_FEATURE_NAMES = ENV_FEATURE_NAMES + STRUCT_FEATURE_NAMES  # 12 total

# ── Risk / group encodings ────────────────────────────────────────────────────

_RISK_MAP   = {"low": 0.0, "medium": 0.5, "high": 1.0}
_GROUP_MAP  = {
    "Inflammatory skin disease":          0.1,
    "Malignant skin lesion":              0.9,
    "Malignant melanocytic lesion":       0.95,
    "Bacterial skin infection":           0.6,
    "Fungal skin infection":              0.4,
    "Viral skin infection":               0.3,
    "Allergic skin reaction":             0.35,
    "Autoimmune connective tissue disease": 0.7,
    "Immune-mediated skin disease":       0.55,
    "Contact dermatitis":                 0.25,
    "Blistering skin disease":            0.65,
    "Vascular skin lesion":               0.45,
    "Vascular inflammation":              0.7,
    "Benign skin tumor":                  0.05,
    "Pigmentation disorder":              0.1,
    "Drug reaction / viral exanthem":     0.5,
    "Sexually transmitted infection":     0.6,
    "Systemic disease manifestation":     0.8,
}


def build_feature_vector(
    env: dict[str, Any] | None,
    kb_record: dict[str, Any] | None,
) -> np.ndarray:
    """
    Build the 12-d normalised feature vector from env + KB record.
    Always returns a valid array even when inputs are None.
    """
    env      = env      or {}
    kb_record = kb_record or {}

    # Environmental (normalised to ~[0, 1])
    env_vec = [
        (env.get("temperature") or 22.0) / 50.0,
        (env.get("humidity")    or 50.0) / 100.0,
        (env.get("uv_index")    or 0.0)  / 12.0,
        (env.get("aqi")         or 1.0)  / 5.0,
        (env.get("pm25")        or 0.0)  / 100.0,
        (env.get("pm10")        or 0.0)  / 150.0,
    ]

    # Structured from KB
    group   = kb_record.get("group", "")
    risk    = kb_record.get("risk", "medium")
    struct_vec = [
        float(kb_record.get("epi",   1)),
        float(kb_record.get("der",   0)),
        float(kb_record.get("sub",   0)),
        float(kb_record.get("depth", 1)) / 3.0,
        _RISK_MAP.get(risk, 0.5),
        _GROUP_MAP.get(group, 0.5),
    ]

    return np.array(env_vec + struct_vec, dtype=np.float32)


def generate_shap_explanation(env=None, kb_record=None, predicted_class_idx=0,
                              n_classes=20, output_dir=None, top_k=6):
    """The image-only classifier has no environmental inputs to attribute.

    The previous synthetic-label surrogate did not query the image classifier.
    Its attributions cannot explain that classifier and must not be displayed.
    """
    return {
        "success": False, "status": "unavailable", "top_shap_factors": [],
        "shap_values": [], "base_value": None, "feature_names": [],
        "bar_chart_path": None, "bar_chart_url": None,
        "waterfall_path": None, "waterfall_url": None,
        "error": "Environmental SHAP is unavailable: the classifier uses images only.",
    }
