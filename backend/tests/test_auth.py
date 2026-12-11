"""Tests for authentication endpoints: signup, login, /me."""

import pytest
import pytest_asyncio


@pytest.mark.asyncio
class TestSignup:

    async def test_signup_success(self, client):
        r = await client.post("/api/auth/signup", json={
            "name": "Dr. Jane Smith",
            "email": "jane_signup@example.com",
            "password": "SecurePass123",
        })
        assert r.status_code == 201
        data = r.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert data["user"]["email"] == "jane_signup@example.com"
        assert data["user"]["name"]  == "Dr. Jane Smith"
        assert "hashed_password" not in data["user"]

    async def test_signup_duplicate_email(self, client):
        payload = {"name": "Dupe", "email": "dupe@example.com", "password": "Pass1234"}
        await client.post("/api/auth/signup", json=payload)
        r = await client.post("/api/auth/signup", json=payload)
        assert r.status_code == 409

    async def test_signup_short_password(self, client):
        r = await client.post("/api/auth/signup", json={
            "name": "Short", "email": "short@example.com", "password": "abc",
        })
        assert r.status_code == 422   # Pydantic validation

    async def test_signup_invalid_email(self, client):
        r = await client.post("/api/auth/signup", json={
            "name": "Bad", "email": "not-an-email", "password": "ValidPass1",
        })
        assert r.status_code == 422

    async def test_signup_blank_name(self, client):
        r = await client.post("/api/auth/signup", json={
            "name": "   ", "email": "blank@example.com", "password": "ValidPass1",
        })
        assert r.status_code == 422


@pytest.mark.asyncio
class TestLogin:

    async def test_login_success(self, client):
        await client.post("/api/auth/signup", json={
            "name": "Login Test", "email": "logintest@example.com", "password": "MyPass123",
        })
        r = await client.post("/api/auth/login", json={
            "email": "logintest@example.com", "password": "MyPass123",
        })
        assert r.status_code == 200
        assert "access_token" in r.json()

    async def test_login_wrong_password(self, client):
        await client.post("/api/auth/signup", json={
            "name": "WP", "email": "wrongpw@example.com", "password": "Correct123",
        })
        r = await client.post("/api/auth/login", json={
            "email": "wrongpw@example.com", "password": "wrongpassword",
        })
        assert r.status_code == 401

    async def test_login_unknown_email(self, client):
        r = await client.post("/api/auth/login", json={
            "email": "nobody@nowhere.com", "password": "anything123",
        })
        assert r.status_code == 401

    async def test_login_case_insensitive_email(self, client):
        await client.post("/api/auth/signup", json={
            "name": "Case", "email": "case@example.com", "password": "Pass1234",
        })
        r = await client.post("/api/auth/login", json={
            "email": "CASE@EXAMPLE.COM", "password": "Pass1234",
        })
        assert r.status_code == 200


@pytest.mark.asyncio
class TestMe:

    async def test_me_authenticated(self, client, auth_headers):
        r = await client.get("/api/auth/me", headers=auth_headers)
        assert r.status_code == 200
        assert "email" in r.json()
        assert "id"    in r.json()

    async def test_me_no_token(self, client):
        r = await client.get("/api/auth/me")
        assert r.status_code == 401

    async def test_me_invalid_token(self, client):
        r = await client.get("/api/auth/me",
            headers={"Authorization": "Bearer thisisnotvalid"})
        assert r.status_code == 401

    async def test_me_malformed_header(self, client):
        r = await client.get("/api/auth/me",
            headers={"Authorization": "notbearer token"})
        assert r.status_code == 401
