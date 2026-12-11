"""Tests for environmental data endpoints."""

import pytest
from unittest.mock import patch, AsyncMock

# Mock data returned by all env service calls
_MOCK_ENV = {
    "temperature": 28.5, "humidity": 62.0, "uv_index": 6.2,
    "aqi": 2.0, "pm25": 14.0, "pm10": 28.0,
    "weather_condition": "Partly Cloudy", "city": "Test City",
    "latitude": 40.71, "longitude": -74.01,
    "environment_risk": "medium", "most_influential_factor": "Temperature",
    "factor_scores": [
        {"factor": "UV Index",    "value": 6.2,  "risk": "medium", "note": "test"},
        {"factor": "AQI",         "value": 2.0,  "risk": "low",    "note": "test"},
        {"factor": "Humidity",    "value": 62.0, "risk": "low",    "note": "test"},
        {"factor": "Temperature", "value": 28.5, "risk": "medium", "note": "test"},
        {"factor": "PM2.5/PM10",  "value": 14.0, "risk": "low",    "note": "test"},
    ],
    "skin_advice": ["Use SPF 30+"],
    "fetched_at": "2026-01-01T00:00:00+00:00",
    "_mock": True,
}

from app.environment.schemas import EnvironmentOut
_MOCK_ENV_OUT = EnvironmentOut(**{k: v for k, v in _MOCK_ENV.items() if k != "_mock"})


@pytest.mark.asyncio
class TestEnvironment:

    async def test_by_location(self, client, auth_headers):
        with patch("app.environment.routes.get_env_by_latlon",
                   new=AsyncMock(return_value=_MOCK_ENV_OUT)):
            r = await client.post("/api/environment/by-location",
                headers=auth_headers,
                json={"latitude": 40.7128, "longitude": -74.0060})
        assert r.status_code == 200
        d = r.json()
        assert d["environment_risk"] in {"low", "medium", "high"}
        assert d["most_influential_factor"] is not None
        assert isinstance(d["factor_scores"], list)
        assert len(d["factor_scores"]) == 5
        for fs in d["factor_scores"]:
            assert "factor" in fs
            assert "risk"   in fs
            assert "value"  in fs

    async def test_by_city(self, client, auth_headers):
        with patch("app.environment.routes.get_env_by_city",
                   new=AsyncMock(return_value=_MOCK_ENV_OUT)):
            r = await client.post("/api/environment/by-city",
                headers=auth_headers, json={"city": "London"})
        assert r.status_code == 200
        assert r.json()["environment_risk"] in {"low", "medium", "high"}

    async def test_by_zip(self, client, auth_headers):
        with patch("app.environment.routes.get_env_by_zip",
                   new=AsyncMock(return_value=_MOCK_ENV_OUT)):
            r = await client.post("/api/environment/by-zip",
                headers=auth_headers,
                json={"zip_code": "10001", "country_code": "US"})
        assert r.status_code == 200

    async def test_current_returns_200(self, client, auth_headers):
        r = await client.get("/api/environment/current", headers=auth_headers)
        assert r.status_code == 200

    async def test_invalid_coordinates(self, client, auth_headers):
        r = await client.post("/api/environment/by-location",
            headers=auth_headers,
            json={"latitude": 999, "longitude": 999})
        assert r.status_code == 422

    async def test_skin_advice_present(self, client, auth_headers):
        with patch("app.environment.routes.get_env_by_latlon",
                   new=AsyncMock(return_value=_MOCK_ENV_OUT)):
            r = await client.post("/api/environment/by-location",
                headers=auth_headers,
                json={"latitude": 40.7128, "longitude": -74.0060})
        assert r.status_code == 200
        assert "skin_advice" in r.json()
        assert isinstance(r.json()["skin_advice"], list)

    async def test_requires_auth(self, client):
        r = await client.post("/api/environment/by-city",
            json={"city": "Paris"})
        assert r.status_code == 401

    async def test_api_key_not_exposed(self, client, auth_headers):
        with patch("app.environment.routes.get_env_by_city",
                   new=AsyncMock(return_value=_MOCK_ENV_OUT)):
            r = await client.post("/api/environment/by-city",
                headers=auth_headers, json={"city": "Paris"})
        assert "OPENWEATHER_API_KEY" not in r.text
        assert "openweather" not in r.text.lower()
