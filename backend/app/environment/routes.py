from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.service import get_current_user
from app.database import get_db
from app.environment.models import EnvironmentRecord
from app.environment.schemas import (
    CityRequest,
    EnvironmentOut,
    LocationRequest,
    ZipRequest,
)
from app.environment.service import (
    get_env_by_city,
    get_env_by_latlon,
    get_env_by_zip,
)
from app.users.models import User
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/environment", tags=["Environmental Data"])


async def _persist(env: EnvironmentOut, db: AsyncSession, analysis_id: int | None = None) -> None:
    """Save EnvironmentRecord to DB (fire-and-forget, non-fatal on error)."""
    try:
        record = EnvironmentRecord(
            analysis_id           = analysis_id,
            temperature           = env.temperature,
            humidity              = env.humidity,
            uv_index              = env.uv_index,
            aqi                   = env.aqi,
            pm25                  = env.pm25,
            pm10                  = env.pm10,
            weather_condition     = env.weather_condition,
            latitude              = env.latitude,
            longitude             = env.longitude,
            city                  = env.city,
            zip_code              = env.zip_code,
            environment_risk      = env.environment_risk,
            most_influential_factor = env.most_influential_factor,
        )
        db.add(record)
        await db.flush()
    except Exception as exc:
        logger.warning("Failed to persist environment record: %s", exc)


@router.post(
    "/by-location",
    response_model=EnvironmentOut,
    summary="Fetch environmental data by GPS coordinates",
)
async def env_by_location(
    payload: LocationRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> EnvironmentOut:
    env = await get_env_by_latlon(payload.latitude, payload.longitude)
    await _persist(env, db)
    return env


@router.post(
    "/by-city",
    response_model=EnvironmentOut,
    summary="Fetch environmental data by city name",
)
async def env_by_city(
    payload: CityRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> EnvironmentOut:
    env = await get_env_by_city(payload.city)
    await _persist(env, db)
    return env


@router.post(
    "/by-zip",
    response_model=EnvironmentOut,
    summary="Fetch environmental data by ZIP code",
)
async def env_by_zip(
    payload: ZipRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> EnvironmentOut:
    env = await get_env_by_zip(payload.zip_code, payload.country_code)
    await _persist(env, db)
    return env


@router.get(
    "/current",
    response_model=EnvironmentOut,
    summary="Get last stored environment record for current user",
)
async def env_current(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> EnvironmentOut:
    from sqlalchemy import select
    q = (
        select(EnvironmentRecord)
        .order_by(EnvironmentRecord.created_at.desc())
        .limit(1)
    )
    result = (await db.execute(q)).scalar_one_or_none()
    if not result:
        # Return a safe default when no record exists yet
        return EnvironmentOut(
            environment_risk="low",
            skin_advice=["No environmental data fetched yet — use /by-location or /by-city"],
        )
    return EnvironmentOut(
        temperature           = result.temperature,
        humidity              = result.humidity,
        uv_index              = result.uv_index,
        aqi                   = result.aqi,
        pm25                  = result.pm25,
        pm10                  = result.pm10,
        weather_condition     = result.weather_condition,
        latitude              = result.latitude,
        longitude             = result.longitude,
        city                  = result.city,
        zip_code              = result.zip_code,
        environment_risk      = result.environment_risk or "low",
        most_influential_factor = result.most_influential_factor,
        fetched_at            = result.created_at,
    )
