from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings

settings = get_settings()

# ── Engine ────────────────────────────────────────────────────────────────────
# connect_args only needed for SQLite (disables same-thread check in async mode)
_connect_args = (
    {"check_same_thread": False}
    if settings.database_url.startswith("sqlite")
    else {}
)

engine = create_async_engine(
    settings.database_url,
    echo=settings.debug,
    connect_args=_connect_args,
)

# ── Session factory ──────────────────────────────────────────────────────────
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


# ── Base model ───────────────────────────────────────────────────────────────
class Base(DeclarativeBase):
    pass


# ── Dependency for FastAPI routes ────────────────────────────────────────────
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ── Create all tables on startup ─────────────────────────────────────────────
async def init_db() -> None:
    """Create all tables that don't yet exist. Safe to call on every startup."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_add_missing_user_columns)


# create_all never alters existing tables, so databases created before roles
# existed get the new columns here. Existing accounts become patients.
_USER_COLUMNS = {
    "role": "VARCHAR(20) NOT NULL DEFAULT 'patient'",
    "clinician_status": "VARCHAR(20)",
}


def _add_missing_user_columns(sync_conn) -> None:
    from sqlalchemy import inspect, text

    existing = {c["name"] for c in inspect(sync_conn).get_columns("users")}
    for name, ddl in _USER_COLUMNS.items():
        if name not in existing:
            sync_conn.execute(text(f"ALTER TABLE users ADD COLUMN {name} {ddl}"))
