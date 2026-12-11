"""
Unit tests for ML components, SHAP, Grad-CAM, and recommendation engine.
These run without a trained model — all use lightweight mocks.
"""

import io
import os
import tempfile

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_image_path():
    arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    f   = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    Image.fromarray(arr).save(f.name)
    yield f.name
    os.unlink(f.name)


@pytest.fixture
def mock_convnext():
    from unittest.mock import MagicMock
    import sys, warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, ".")

    class _MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_classes = 20
            lb = MagicMock(); lb.norm = nn.LayerNorm(768)
            ls = MagicMock(); ls.blocks = [lb]
            self.backbone = MagicMock(); self.backbone.stages = [ls]
        def forward(self, x):
            B = x.shape[0]
            return torch.randn(B, self.num_classes), torch.randn(B, 768)

    return _MockModel()


class TestTransforms:
    def test_train_transform_output_shape(self):
        from app.ml.transforms import get_transforms
        arr = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
        img = Image.fromarray(arr)
        t   = get_transforms("train")(img)
        assert t.shape == (3, 224, 224)
        assert t.dtype == torch.float32

    def test_val_transform_output_shape(self):
        from app.ml.transforms import get_transforms
        arr = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
        t   = get_transforms("val")(Image.fromarray(arr))
        assert t.shape == (3, 224, 224)

    def test_invalid_split_raises(self):
        from app.ml.transforms import get_transforms
        with pytest.raises(ValueError):
            get_transforms("unknown_split")

    def test_normalisation_in_range(self):
        from app.ml.transforms import get_transforms
        arr = np.full((300, 300, 3), 128, dtype=np.uint8)
        t   = get_transforms("val")(Image.fromarray(arr))
        # After ImageNet normalisation values should be roughly in [-3, 3]
        assert t.min().item() > -4.0
        assert t.max().item() <  4.0


class TestPredictImage:
    def test_predict_image_returns_correct_keys(self, mock_convnext):
        from app.ml.image_model import predict_image
        class_mapping = {i: f"Class_{i}" for i in range(20)}
        tensor = torch.randn(1, 3, 224, 224)
        result = predict_image(mock_convnext, tensor, class_mapping, torch.device("cpu"))
        assert "predicted_class"   in result
        assert "confidence"        in result
        assert "top_k_predictions" in result
        assert "embedding"         in result
        assert len(result["top_k_predictions"]) == 3
        assert len(result["embedding"]) == 768
        assert 0 < result["confidence"] <= 1.0

    def test_top_k_sorted_descending(self, mock_convnext):
        from app.ml.image_model import predict_image
        class_mapping = {i: f"Class_{i}" for i in range(20)}
        tensor = torch.randn(1, 3, 224, 224)
        result = predict_image(mock_convnext, tensor, class_mapping, torch.device("cpu"), top_k=5)
        confs  = [p["confidence"] for p in result["top_k_predictions"]]
        assert confs == sorted(confs, reverse=True)


class TestRecommendationEngine:
    def test_safe_language(self):
        from app.recommendation.engine import build_recommendation
        rec = build_recommendation("Eczema Photos", 0.85)
        assert "You have"    not in rec["summary"]
        assert "diagnosed"   not in rec["summary"].lower()
        assert "uncertain" in rec["summary"]
        assert "Eczema" not in rec["summary"]

    def test_risk_levels_valid(self):
        from app.recommendation.engine import build_recommendation
        for cls in ["Eczema Photos", "Melanoma Skin Cancer Nevi and Moles",
                    "Tinea Ringworm Candidiasis and other Fungal Infections"]:
            rec = build_recommendation(cls, 0.7)
            assert rec["risk"] == "uncertain"

    def test_class_lookup_never_establishes_urgency(self):
        from app.recommendation.engine import build_recommendation
        rec = build_recommendation("Melanoma Skin Cancer Nevi and Moles", 0.9)
        assert rec["risk"] == "uncertain"
        assert any("dermatologist" in s.lower() for s in rec["care_steps"])

    def test_low_confidence_adds_urgent_step(self):
        from app.recommendation.engine import build_recommendation
        rec = build_recommendation("Acne and Rosacea Photos", 0.30)
        assert any("dermatologist" in s.lower() for s in rec["care_steps"])

    def test_disclaimer_always_present(self):
        from app.recommendation.engine import build_recommendation, DISCLAIMER
        rec = build_recommendation("Eczema Photos", 0.7)
        assert rec["disclaimer"] == DISCLAIMER

    def test_care_steps_list(self):
        from app.recommendation.engine import build_recommendation
        rec = build_recommendation("Psoriasis pictures Lichen Planus and related diseases", 0.75)
        assert isinstance(rec["care_steps"], list)
        assert len(rec["care_steps"]) > 0

    def test_urgent_warnings_present(self):
        from app.recommendation.engine import build_recommendation
        rec = build_recommendation("Eczema Photos", 0.7)
        assert len(rec["urgent_warning"]) > 0


class TestEnvironmentRiskLogic:
    def test_high_uv_gives_high_risk(self):
        from app.environment.service import analyse_environment
        d = analyse_environment({"uv_index": 10, "aqi": 1, "humidity": 55,
                                  "temperature": 22, "pm25": 5, "pm10": 10})
        assert d["environment_risk"] == "high"
        assert d["most_influential_factor"] == "UV Index"

    def test_low_humidity_gives_high_risk(self):
        from app.environment.service import analyse_environment
        d = analyse_environment({"uv_index": 1, "aqi": 1, "humidity": 20,
                                  "temperature": 18, "pm25": 5, "pm10": 10})
        assert d["environment_risk"] == "high"

    def test_safe_conditions_low_risk(self):
        from app.environment.service import analyse_environment
        d = analyse_environment({"uv_index": 1, "aqi": 1, "humidity": 55,
                                  "temperature": 22, "pm25": 5, "pm10": 10})
        assert d["environment_risk"] == "low"

    def test_normalise_returns_6_features(self):
        from app.environment.service import normalise_env_features
        vec = normalise_env_features({"temperature": 30, "humidity": 60,
                                       "uv_index": 5, "aqi": 2, "pm25": 15, "pm10": 30})
        assert len(vec) == 6
        assert all(0.0 <= v <= 2.0 for v in vec)


class TestSHAP:
    def test_feature_vector_shape(self):
        from app.explainability.shap_explainer import build_feature_vector
        vec = build_feature_vector(
            {"temperature": 30, "humidity": 60, "uv_index": 5,
             "aqi": 2, "pm25": 15, "pm10": 30},
            {"epi": 1, "der": 1, "sub": 0, "depth": 2,
             "risk": "medium", "group": "Inflammatory skin disease"},
        )
        assert vec.shape == (12,)
        assert not np.any(np.isnan(vec))

    def test_none_inputs_safe(self):
        from app.explainability.shap_explainer import build_feature_vector
        vec = build_feature_vector(None, None)
        assert vec.shape == (12,)
        assert not np.any(np.isnan(vec))

    def test_image_only_model_does_not_fabricate_environment_attributions(self):
        from app.explainability.shap_explainer import generate_shap_explanation
        result = generate_shap_explanation(env={"humidity": 80}, predicted_class_idx=5)
        assert result["success"] is False
        assert result["top_shap_factors"] == []
        assert result["bar_chart_path"] is None


class TestGradCAM:
    def test_hook_register_remove(self, mock_convnext):
        from app.explainability.gradcam import _GradCAMHooks, _get_target_layer
        layer = _get_target_layer(mock_convnext)
        hooks = _GradCAMHooks()
        hooks.register(layer)
        assert len(hooks._handles) == 2
        hooks.remove()
        assert len(hooks._handles) == 0

    def test_gradcam_generates_valid_image(self, synthetic_image_path):
        """Use a real (untrained) ConvNeXt so autograd graph exists."""
        from app.explainability.gradcam import generate_gradcam
        from app.ml.image_model import ConvNeXtSkinClassifier

        model  = ConvNeXtSkinClassifier(num_classes=20, pretrained=False)
        tensor = torch.zeros(1, 3, 224, 224)
        tmpdir = tempfile.mkdtemp()
        result = generate_gradcam(
            model=model,
            image_tensor=tensor,
            class_idx=0,
            device=torch.device("cpu"),
            original_image_path=synthetic_image_path,
            output_dir=tmpdir,
        )
        assert result["success"], result.get("error")
        assert os.path.exists(result["overlay_path"])
        img = Image.open(result["overlay_path"])
        assert img.size == (224, 224)
        assert img.mode == "RGB"
        # A zero normalized tensor reconstructs ImageNet mean, regardless of the
        # unrelated original file. This catches whole-image overlay misalignment.
        input_path = result["overlay_path"].replace("_overlay.jpg", "_input.jpg")
        actual = np.array(Image.open(input_path)).astype(float)
        expected = np.array([0.485, 0.456, 0.406]) * 255
        assert np.abs(actual - expected).max() < 3
        assert result["version"] == "aligned-input-v2"


class TestVideoProcessor:
    def test_aggregation_majority_vote(self):
        from app.video.processor import aggregate_frame_results, FrameResult
        mapping = {i: f"D_{i}" for i in range(20)}
        frames  = [
            FrameResult(0, 0.0, "D_3", 0.90, {"D_3": .9, "D_7": .1}, [], "/f1.jpg", 100.0),
            FrameResult(1, 1.0, "D_3", 0.85, {"D_3": .85, "D_7": .15}, [], "/f2.jpg", 110.0),
            FrameResult(2, 2.0, "D_7", 0.50, {"D_3": .5, "D_7": .5}, [], "/f3.jpg", 90.0),
        ]
        agg = aggregate_frame_results(frames, mapping)
        assert agg["predicted_class"] == "D_3"
        assert 0.0 < agg["confidence"] <= 1.0
        assert len(agg["top_3_predictions"]) == 3


    def test_repeated_uncertain_frames_do_not_become_certain(self):
        from app.video.processor import aggregate_frame_results, FrameResult
        frames = [FrameResult(i, float(i), "A", .52, {"A": .52, "B": .48}, [], "/frame.jpg", 100.) for i in range(5)]
        result = aggregate_frame_results(frames, {0: "A", 1: "B"})
        assert result["confidence"] == .52
        assert result["top_3_predictions"][1]["confidence"] == .48
