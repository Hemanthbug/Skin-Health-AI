"""Tests for disease knowledge base endpoints."""

import pytest


@pytest.mark.asyncio
class TestKnowledgeBase:

    async def test_kb_status(self, client, auth_headers):
        r = await client.get("/api/knowledge/status", headers=auth_headers)
        assert r.status_code == 200
        data = r.json()
        assert data["total_classes"] == 20
        assert data["source"] in {"excel", "fallback"}
        assert len(data["all_classes"]) == 20

    async def test_list_all_diseases(self, client, auth_headers):
        r = await client.get("/api/knowledge/diseases", headers=auth_headers)
        assert r.status_code == 200
        diseases = r.json()
        assert len(diseases) == 20
        for d in diseases:
            assert "class_name"          in d
            assert "primary_layer"       in d
            assert "risk"                in d
            assert d["risk"]             in {"low", "medium", "high"}
            assert isinstance(d["epi"],  int)
            assert isinstance(d["der"],  int)
            assert isinstance(d["sub"],  int)
            assert isinstance(d["ml_visual_features"], list)

    async def test_filter_by_risk_high(self, client, auth_headers):
        r = await client.get("/api/knowledge/diseases?risk=high", headers=auth_headers)
        assert r.status_code == 200
        diseases = r.json()
        assert len(diseases) > 0
        assert all(d["risk"] == "high" for d in diseases)

    async def test_filter_by_risk_low(self, client, auth_headers):
        r = await client.get("/api/knowledge/diseases?risk=low", headers=auth_headers)
        assert r.status_code == 200
        assert all(d["risk"] == "low" for d in r.json())

    async def test_get_specific_disease(self, client, auth_headers):
        r = await client.get("/api/knowledge/disease/Eczema Photos",
                             headers=auth_headers)
        assert r.status_code == 200
        d = r.json()
        assert d["class_name"] == "Eczema Photos"
        assert d["epi"] == 1
        assert len(d["environment_features"]) > 0
        assert len(d["treatment_category"]) > 0

    async def test_get_melanoma(self, client, auth_headers):
        r = await client.get(
            "/api/knowledge/disease/Melanoma Skin Cancer Nevi and Moles",
            headers=auth_headers)
        assert r.status_code == 200
        assert r.json()["risk"] == "high"

    async def test_unknown_disease_404(self, client, auth_headers):
        r = await client.get("/api/knowledge/disease/NonExistentXYZ",
                             headers=auth_headers)
        assert r.status_code == 404

    async def test_requires_auth(self, client):
        r = await client.get("/api/knowledge/status")
        assert r.status_code == 401
