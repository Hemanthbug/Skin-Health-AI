import json

import pytest

from app.ml.confidence_policy import assess, load_policy
from app.prediction.schemas import CertaintyOut, PredictionOut


def write(tmp_path, **over):
    policy = {"checkpoint_sha16": "abc", "threshold": 0.55, "target_accuracy": 0.9,
              "validation": {"accuracy": 0.9, "coverage": 0.53}, "test": {"accuracy": 0.882, "coverage": 0.45}}
    policy.update(over)
    (tmp_path / "confidence.json").write_text(json.dumps(policy))
    return tmp_path / "best.pt"


def test_loads_policy_for_matching_weights(tmp_path):
    p = load_policy(write(tmp_path), "abc")
    assert p["threshold"] == 0.55 and p["tested_accuracy"] == 0.882


@pytest.mark.parametrize("over", [{"checkpoint_sha16": "other"}, {"threshold": 1.5}, {"test": {}}])
def test_ignores_stale_or_invalid_policy(tmp_path, over):
    assert load_policy(write(tmp_path, **over), "abc") is None


def test_missing_policy_is_none(tmp_path):
    assert load_policy(tmp_path / "best.pt", "abc") is None


def test_assess_statuses(tmp_path):
    p = load_policy(write(tmp_path), "abc")
    assert assess(0.70, p)["status"] == "confident"
    assert "88%" in assess(0.70, p)["message"]
    assert assess(0.40, p)["status"] == "not_sure"
    assert assess(0.99, None)["status"] == "uncalibrated"
    assert assess(0.99, p, "video")["status"] == "uncalibrated"
    for c in (0.7, 0.4):
        CertaintyOut(**assess(c, p))


def test_prediction_defaults_to_uncalibrated():
    out = PredictionOut(predicted_class="x", confidence=0.9, top_3_predictions=[])
    assert out.certainty.status == "uncalibrated"
