"""
Shared pytest fixtures for the SkinHealth AI backend test suite.
Uses an in-memory SQLite database so tests are fully isolated.
"""

import asyncio
import os
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

# ── Force test environment before any app imports ────────────────────────────
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-for-pytest-only")
os.environ.setdefault("DATABASE_URL",   "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("APP_ENV",        "testing")
os.environ.setdefault("DEBUG",          "false")
os.environ.setdefault("UPLOAD_DIR",     "/tmp/skinai_test_uploads")
os.environ.setdefault("OUTPUT_DIR",     "/tmp/skinai_test_outputs")
os.environ.setdefault("MODEL_PATH",     "/tmp/nonexistent_model.pth")
os.environ.setdefault("CLASS_MAPPING_PATH", "/tmp/nonexistent_mapping.json")
os.environ.setdefault("OPENWEATHER_API_KEY", "test_key")


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="session")
async def app():
    """Create a clean FastAPI app with all tables initialised."""
    from app.main import app as fastapi_app
    from app.database import init_db
    await init_db()
    return fastapi_app


@pytest_asyncio.fixture(scope="session")
async def client(app):
    """Async HTTP client bound to the test app."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        yield ac


@pytest_asyncio.fixture
async def auth_headers(client):
    """
    Register a fresh test user and return Authorization headers.
    Uses a unique email per test to avoid 409 conflicts.
    """
    import uuid
    email = f"test_{uuid.uuid4().hex[:8]}@example.com"
    r = await client.post("/api/auth/signup", json={
        "name": "Test User",
        "email": email,
        "password": "TestPass123",
    })
    assert r.status_code == 201, r.text
    token = r.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
