"""
Tests for prediction and history endpoints.
Image prediction tests use a mocked model since no .pth file exists in CI.
"""

import io
import pytest
import numpy as np


def _fake_jpeg() -> bytes:
    """Return a minimal valid JPEG as bytes."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.asyncio
class TestPredictionEndpoint:

    async def test_predict_image_no_model_returns_503(self, client, auth_headers):
        """Without a trained model the endpoint should return 503."""
        r = await client.post(
            "/api/predict/image",
            headers=auth_headers,
            files={"file": ("skin.jpg", _fake_jpeg(), "image/jpeg")},
        )
        assert r.status_code == 503

    async def test_predict_requires_auth(self, client):
        r = await client.post(
            "/api/predict/image",
            files={"file": ("skin.jpg", _fake_jpeg(), "image/jpeg")},
        )
        assert r.status_code == 401

    async def test_predict_invalid_file_type(self, client, auth_headers):
        r = await client.post(
            "/api/predict/image",
            headers=auth_headers,
            files={"file": ("malware.exe", b"MZ binary content", "application/octet-stream")},
        )
        assert r.status_code in {415, 503}

    async def test_predict_video_no_model_returns_503(self, client, auth_headers):
        fake_mp4 = b"\x00\x00\x00\x1cftypisom" + b"\x00" * 100
        r = await client.post(
            "/api/predict/video",
            headers=auth_headers,
            files={"file": ("test.mp4", fake_mp4, "video/mp4")},
        )
        assert r.status_code == 503


@pytest.mark.asyncio
class TestHistoryEndpoint:

    async def test_history_empty_for_new_user(self, client, auth_headers):
        r = await client.get("/api/history", headers=auth_headers)
        assert r.status_code == 200
        data = r.json()
        assert "total" in data
        assert "items" in data
        assert isinstance(data["items"], list)

    async def test_history_pagination(self, client, auth_headers):
        r = await client.get("/api/history?page=1&per_page=5", headers=auth_headers)
        assert r.status_code == 200

    async def test_history_invalid_analysis_id(self, client, auth_headers):
        r = await client.get("/api/history/99999", headers=auth_headers)
        assert r.status_code == 404

    async def test_history_requires_auth(self, client):
        r = await client.get("/api/history")
        assert r.status_code == 401


@pytest.mark.asyncio
class TestPredictionWithMockedModel:
    """Run prediction with a mocked in-memory model to test full pipeline."""

    async def test_full_image_prediction_pipeline(self, client, auth_headers):
        """
        Inject a mock ConvNeXt model and run the full prediction pipeline.
        Verifies DB persistence, response schema, and safe language.
        """
        import torch
        import torch.nn as nn
        from unittest.mock import patch, MagicMock

        # Build a tiny mock model
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.num_classes = 20
                self.backbone = nn.Identity()
                # Give it a hookable stage structure
                last_block = MagicMock()
                last_block.norm = nn.LayerNorm(768)
                last_stage = MagicMock()
                last_stage.blocks = [last_block]
                self.stages = [last_stage]
            def forward(self, x):
                B = x.shape[0]
                logits    = torch.randn(B, self.num_classes)
                embedding = torch.randn(B, 768)
                return logits, embedding

        mock_model = MockModel()
        mock_mapping = {i: f"Disease_{i}" for i in range(20)}

        with patch("app.ml.model_loader._model",         mock_model), \
             patch("app.ml.model_loader._class_mapping", mock_mapping), \
             patch("app.ml.model_loader._device",        torch.device("cpu")):

            r = await client.post(
                "/api/predict/image",
                headers=auth_headers,
                files={"file": ("skin.jpg", _fake_jpeg(), "image/jpeg")},
            )

        assert r.status_code == 200, r.text
        data = r.json()

        # Schema checks
        assert "analysis_id"    in data
        assert "prediction"     in data
        assert "skin_layer"     in data
        assert "disease_context" in data
        assert "explainability" in data
        assert "recommendation" in data

        pred = data["prediction"]
        assert 0 < pred["confidence"] <= 1.0
        assert len(pred["top_3_predictions"]) == 3
        assert pred["predicted_class"].startswith("Disease_")

        rec = data["recommendation"]
        assert rec["risk"] == "uncertain"
        assert len(rec["care_steps"]) > 0
        assert len(rec["urgent_warning"]) > 0
        assert "disclaimer" in rec
        # Safe language — must NOT contain diagnosis claims
        assert "You have " not in rec["summary"]
        assert "diagnosed" not in rec["summary"].lower()
        assert ("consistent with" in rec["summary"]) or ("uncertain" in rec["summary"])
        assert "Disease_19" not in rec["summary"]

        # History should now have 1 entry
        rh = await client.get("/api/history", headers=auth_headers)
        assert rh.status_code == 200
        assert rh.json()["total"] >= 1

        # Fetch by ID
        rid = data["analysis_id"]
        r2 = await client.get(f"/api/history/{rid}", headers=auth_headers)
        assert r2.status_code == 200
        assert r2.json()["analysis_id"] == rid

        # Journal survives reload and appears in history; unrelated users cannot edit it.
        update = await client.put(f"/api/history/{rid}/journal", headers=auth_headers,
                                  json={"tracking_label": "lower lip", "notes": "First observation"})
        assert update.status_code == 200
        detail = (await client.get(f"/api/history/{rid}", headers=auth_headers)).json()
        assert detail["journal"]["notes"] == "First observation"
        assert detail["explainability"]["top_shap_factors"] == []
        assert detail["explainability"]["shap_plot_url"] is None
        history = (await client.get("/api/history", headers=auth_headers)).json()
        assert next(x for x in history["items"] if x["analysis_id"] == rid)["journal"]["tracking_label"] == "lower lip"
        import uuid
        other = await client.post("/api/auth/signup", json={"name": "Other", "email": f"other{uuid.uuid4().hex}@example.com", "password": "OtherTest123!"})
        other_headers = {"Authorization": "Bearer " + other.json()["access_token"]}
        denied = await client.put(f"/api/history/{rid}/journal", headers=other_headers,
                                 json={"tracking_label": "overwrite", "notes": "unauthorized"})
        assert denied.status_code == 404
        too_long = await client.put(f"/api/history/{rid}/journal", headers=auth_headers,
                                   json={"notes": "x" * 2001})
        assert too_long.status_code == 422

        # Legacy stored recommendations may contain low-risk labels and drugs.
        # Reading them applies today's presentation policy without rewriting history.
        from app.database import AsyncSessionLocal
        from app.prediction.models import PredictionResult, RecommendationRecord
        from sqlalchemy import select
        async with AsyncSessionLocal() as session:
            old_pred = (await session.execute(select(PredictionResult).where(PredictionResult.analysis_id == rid))).scalar_one()
            old_rec = (await session.execute(select(RecommendationRecord).where(RecommendationRecord.analysis_id == rid))).scalar_one()
            old_pred.risk_level = 'low'
            old_pred.confidence = .9999
            old_rec.summary = 'LEGACY_DIAGNOSIS'
            old_rec.care_steps = ['LEGACY_DRUG']
            await session.commit()
        reloaded = (await client.get(f'/api/history/{rid}', headers=auth_headers)).json()
        assert reloaded['triage']['status'] == 'review_required'
        assert reloaded['triage']['model_validated'] is False
        assert reloaded['recommendation']['risk'] == 'uncertain'
        assert 'LEGACY' not in str(reloaded['recommendation'])
        listing = (await client.get('/api/history', headers=auth_headers)).json()
        item = next(x for x in listing['items'] if x['analysis_id'] == rid)
        assert item['risk_level'] == 'uncertain'
        async with AsyncSessionLocal() as session:
            persisted = (await session.execute(select(RecommendationRecord).where(RecommendationRecord.analysis_id == rid))).scalar_one()
            assert persisted.summary == 'LEGACY_DIAGNOSIS'
