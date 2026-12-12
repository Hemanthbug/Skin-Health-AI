"""When is a model score high enough to present a result as "likely"?

Each checkpoint can have a ``confidence.json`` next to it, written by
``scripts/calibrate_confidence.py``. The threshold is chosen on the validation
split only (lowest score at which validation accuracy reaches the target). The
test split is then scored once and its accuracy is what we show to users, because
it is the less optimistic number.

The policy records the checkpoint hash, so a stale file for different weights is
ignored. Without a valid policy every result is "uncalibrated": shown, but never
called likely.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.utils.logger import get_logger

logger = get_logger(__name__)
POLICY_FILE = "confidence.json"


def load_policy(checkpoint: Path, version: str) -> dict | None:
    path = Path(checkpoint).parent / POLICY_FILE
    if not path.exists():
        return None
    try:
        policy = json.loads(path.read_text())
        if policy.get("checkpoint_sha16") != version:
            logger.warning("Ignoring %s: written for different weights", path)
            return None
        threshold = float(policy["threshold"])
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        return {
            "threshold": threshold,
            "target_accuracy": float(policy["target_accuracy"]),
            "tested_accuracy": float(policy["test"]["accuracy"]),
            "tested_coverage": float(policy["test"]["coverage"]),
            "validation_accuracy": float(policy["validation"]["accuracy"]),
        }
    except Exception as exc:  # malformed file must not take the app down
        logger.warning("Ignoring invalid %s: %s", path, exc)
        return None


def assess(confidence: float, policy: dict | None, input_type: str = "image") -> dict:
    """Return the certainty block shown with a prediction."""
    if policy is None or input_type != "image":
        # Video scores are averages over frames; the threshold was set on single photos.
        return {
            "status": "uncalibrated",
            "title": "Unconfirmed result",
            "message": "This result has not been checked against a tested confidence level. Treat every condition below as unconfirmed.",
            "threshold": None, "tested_accuracy": None,
        }
    if confidence >= policy["threshold"]:
        acc = policy["tested_accuracy"]
        return {
            "status": "confident",
            "title": "Likely match",
            "message": (f"In testing on photos the model had not seen, results this sure were right about "
                        f"{acc:.0%} of the time. That still means some are wrong, and this is not a diagnosis."),
            "threshold": policy["threshold"], "tested_accuracy": acc,
        }
    return {
        "status": "not_sure",
        "title": "Not sure",
        "message": ("The model is not sure about this photo, and its guesses are often wrong at this level. "
                    "Try a clearer photo (close up, in focus, in daylight), or ask a clinician to look at it."),
        "threshold": policy["threshold"], "tested_accuracy": None,
    }
