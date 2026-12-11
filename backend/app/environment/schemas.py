from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


# ── Request bodies ────────────────────────────────────────────────────────────

class LocationRequest(BaseModel):
    latitude:  float = Field(..., ge=-90,  le=90)
    longitude: float = Field(..., ge=-180, le=180)


class CityRequest(BaseModel):
    city: str = Field(..., min_length=1, max_length=128)


class ZipRequest(BaseModel):
    zip_code:    str = Field(..., min_length=3, max_length=20)
    country_code: str = Field(default="US", max_length=4)


# ── Factor score (for SHAP / explanation) ────────────────────────────────────

class FactorScore(BaseModel):
    factor: str
    value:  float
    risk:   str       # low | medium | high
    note:   str


# ── Main environment response ─────────────────────────────────────────────────

class EnvironmentOut(BaseModel):
    temperature:            float | None = None
    humidity:               float | None = None
    uv_index:               float | None = None
    aqi:                    float | None = None
    pm25:                   float | None = None
    pm10:                   float | None = None
    weather_condition:      str   | None = None
    latitude:               float | None = None
    longitude:              float | None = None
    city:                   str   | None = None
    zip_code:               str   | None = None
    environment_risk:       str          = "low"
    most_influential_factor: str | None  = None
    factor_scores:          list[FactorScore] = []
    skin_advice:            list[str]    = []
    fetched_at:             datetime | None = None

    model_config = {"from_attributes": True}
