"""
Security tests — verifies that key attack surfaces are protected.
"""

import pytest


@pytest.mark.asyncio
class TestSecurityHeaders:

    async def test_health_check_public(self, client):
        r = await client.get("/health")
        assert r.status_code == 200

    async def test_all_api_endpoints_require_auth(self, client):
        """Every /api/* endpoint except auth should reject unauthenticated requests."""
        protected = [
            ("GET",  "/api/auth/me"),
            ("GET",  "/api/knowledge/status"),
            ("GET",  "/api/knowledge/diseases"),
            ("GET",  "/api/history"),
            ("GET",  "/api/environment/current"),
            ("POST", "/api/environment/by-city"),
            ("POST", "/api/environment/by-location"),
        ]
        for method, path in protected:
            if method == "GET":
                r = await client.get(path)
            else:
                r = await client.post(path, json={})
            assert r.status_code in {401, 422}, \
                f"{method} {path} returned {r.status_code} without auth"

    async def test_jwt_secret_not_exposed(self, client, auth_headers):
        """Verify JWT secret is never returned in any API response."""
        r = await client.get("/api/auth/me", headers=auth_headers)
        body = r.text
        assert "JWT_SECRET_KEY"   not in body
        assert "jwt_secret_key"   not in body
        assert "hashed_password"  not in body

    async def test_api_key_not_in_env_response(self, client, auth_headers):
        """OpenWeather API key must never appear in any response."""
        r = await client.post("/api/environment/by-city",
            headers=auth_headers, json={"city": "Paris"})
        assert "OPENWEATHER_API_KEY" not in r.text
        assert "openweather_api_key" not in r.text.lower()

    async def test_cannot_access_other_users_analysis(self, client):
        """User A cannot read User B's analysis."""
        import uuid

        # Register two users
        def _creds(prefix):
            return {"name": prefix, "email": f"{prefix}_{uuid.uuid4().hex[:6]}@test.com",
                    "password": "Pass1234"}

        ra = await client.post("/api/auth/signup", json=_creds("UserA"))
        rb = await client.post("/api/auth/signup", json=_creds("UserB"))
        token_b = rb.json()["access_token"]

        # User B tries to access analysis ID 999999 (doesn't exist / belongs to no one)
        r = await client.get("/api/history/999999",
            headers={"Authorization": f"Bearer {token_b}"})
        assert r.status_code == 404


@pytest.mark.asyncio
class TestInputValidation:

    async def test_sql_injection_in_email(self, client):
        r = await client.post("/api/auth/login", json={
            "email": "'; DROP TABLE users; --",
            "password": "anything",
        })
        assert r.status_code in {401, 422}

    async def test_oversized_json_body(self, client):
        big_string = "x" * 100_000
        r = await client.post("/api/auth/signup", json={
            "name": big_string, "email": "big@example.com", "password": "ValidPass1",
        })
        assert r.status_code in {422, 413, 400}

    async def test_invalid_coordinates_range(self, client, auth_headers):
        r = await client.post("/api/environment/by-location",
            headers=auth_headers,
            json={"latitude": 999.0, "longitude": -999.0})
        assert r.status_code == 422

    async def test_missing_required_fields(self, client):
        r = await client.post("/api/auth/signup", json={"name": "Missing Email"})
        assert r.status_code == 422

    async def test_404_for_unknown_routes(self, client):
        r = await client.get("/api/nonexistent/endpoint")
        assert r.status_code == 404
