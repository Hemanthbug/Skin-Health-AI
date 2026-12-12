from app.recommendation.safety import MELANOMA_CLASS, melanoma_safety_alert
from tests.test_ml_units import mock_convnext  # noqa: F401  (pytest fixture)
from app.prediction.schemas import SafetyAlertOut


def scores(**named):
    return [{"class_name": k, "confidence": v} for k, v in named.items()]


def test_triggers_when_melanoma_ranked_in_top_three():
    s = [{"class_name": "A", "confidence": 0.6}, {"class_name": "B", "confidence": 0.3},
         {"class_name": MELANOMA_CLASS, "confidence": 0.05}, {"class_name": "C", "confidence": 0.05}]
    alert = melanoma_safety_alert(s)
    assert alert["triggered"] and "#3" in alert["reasons"][0]
    SafetyAlertOut(**alert)


def test_triggers_on_score_even_outside_top_three():
    s = [{"class_name": c, "confidence": 0.2} for c in "ABCD"] + [{"class_name": MELANOMA_CLASS, "confidence": 0.12}]
    alert = melanoma_safety_alert(s)
    assert alert["triggered"] and alert["melanoma_score"] == 0.12 and len(alert["reasons"]) == 1


def test_low_rank_and_low_score_does_not_trigger_but_keeps_checklist():
    s = [{"class_name": c, "confidence": 0.23} for c in "ABCD"] + [{"class_name": MELANOMA_CLASS, "confidence": 0.08}]
    alert = melanoma_safety_alert(s)
    assert not alert["triggered"]
    assert len(alert["warning_signs"]) >= 7
    assert "No alert does not mean" in alert["model_limit"]


def test_missing_scores_never_trigger_and_never_reassure():
    alert = melanoma_safety_alert(None)
    assert not alert["triggered"] and alert["melanoma_score"] is None
    assert "misses" in alert["message"]


def test_predict_image_returns_every_class_score(mock_convnext):
    import torch
    from app.ml.image_model import predict_image
    mapping = {i: f"class_{i}" for i in range(20)}
    out = predict_image(mock_convnext, torch.randn(1, 3, 224, 224), mapping, torch.device("cpu"))
    assert len(out["class_scores"]) == 20
    assert abs(sum(s["confidence"] for s in out["class_scores"]) - 1) < 0.01
