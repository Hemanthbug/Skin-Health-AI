"""
Environment Service — Fixed
============================
Uses OpenWeather APIs correctly:
  - Current Weather API  → temp, humidity, wind, condition
  - One Call API 3.0     → UV index (replaces deprecated /uvi)
  - Air Pollution API    → AQI, PM2.5, PM10
  - Fallback: tries /uvi if One Call fails (free tier)

Risk thresholds based on WHO/EPA guidelines for skin health.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import httpx

from app.config import get_settings
from app.environment.schemas import EnvironmentOut, FactorScore
from app.utils.exceptions import ExternalAPIException
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

_OW_CURRENT   = "https://api.openweathermap.org/data/2.5/weather"
_OW_ONECALL   = "https://api.openweathermap.org/data/3.0/onecall"
_OW_UV        = "https://api.openweathermap.org/data/2.5/uvi"        # free tier fallback
_OW_POLLUTION = "http://api.openweathermap.org/data/2.5/air_pollution"
_OW_GEO_CITY  = "http://api.openweathermap.org/geo/1.0/direct"
_OW_GEO_ZIP   = "http://api.openweathermap.org/geo/1.0/zip"
_TIMEOUT      = httpx.Timeout(10.0)


# ── Risk thresholds (WHO / EPA / dermatology guidelines) ──────────────────────

def _uv_risk(uv: float) -> tuple[str, str]:
    # WHO UV Index categories
    if uv >= 11:
        return "high",   f"UV {uv:.1f} — Extreme. Skin damage in under 10 min. Stay indoors 10am–4pm."
    if uv >= 8:
        return "high",   f"UV {uv:.1f} — Very High. Use SPF 50+, hat and shade."
    if uv >= 6:
        return "medium", f"UV {uv:.1f} — High. Use SPF 30+, reapply every 2 hours."
    if uv >= 3:
        return "medium", f"UV {uv:.1f} — Moderate. SPF 15+ recommended."
    return "low",        f"UV {uv:.1f} — Low. Minimal protection needed."


def _aqi_risk(aqi: float) -> tuple[str, str]:
    # OpenWeather AQI scale: 1=Good, 2=Fair, 3=Moderate, 4=Poor, 5=Very Poor
    labels = {1: "Good", 2: "Fair", 3: "Moderate", 4: "Poor", 5: "Very Poor"}
    label  = labels.get(int(aqi), "Unknown")
    if aqi >= 4:
        return "high",   f"AQI {label} — Heavy pollution irritates skin, worsens acne & eczema."
    if aqi >= 3:
        return "medium", f"AQI {label} — Moderate pollution; cleanse skin after outdoors."
    return "low",        f"AQI {label} — Clean air, low skin pollution risk."


def _pm25_risk(pm25: float) -> tuple[str, str]:
    # EPA PM2.5 breakpoints (µg/m³)
    if pm25 >= 35.5:
        return "high",   f"PM2.5 {pm25:.1f} µg/m³ — Unhealthy. Particles penetrate pores and cause inflammation."
    if pm25 >= 12.1:
        return "medium", f"PM2.5 {pm25:.1f} µg/m³ — Moderate. Antioxidant skincare recommended."
    return "low",        f"PM2.5 {pm25:.1f} µg/m³ — Good. Low particulate risk."


def _humidity_risk(h: float) -> tuple[str, str]:
    if h < 25:
        return "high",   f"Humidity {h:.0f}% — Very dry. Skin barrier breakdown, cracking and eczema flare risk."
    if h > 85:
        return "high",   f"Humidity {h:.0f}% — Very humid. Fungal/bacterial overgrowth risk."
    if h < 40:
        return "medium", f"Humidity {h:.0f}% — Dry. Use a rich moisturiser after bathing."
    if h > 70:
        return "medium", f"Humidity {h:.0f}% — High. Keep skin folds dry."
    return "low",        f"Humidity {h:.0f}% — Ideal range (40–70%). Good for skin barrier."


def _temp_risk(t: float) -> tuple[str, str]:
    if t >= 35:
        return "high",   f"Temperature {t:.1f}°C — Very hot. Heat rash, excessive sweating, acne flare risk."
    if t <= 0:
        return "high",   f"Temperature {t:.1f}°C — Freezing. Severe barrier damage, chilblain risk."
    if t >= 28:
        return "medium", f"Temperature {t:.1f}°C — Warm. Monitor sweat-related conditions."
    if t <= 10:
        return "medium", f"Temperature {t:.1f}°C — Cold. Use occlusive moisturiser."
    return "low",        f"Temperature {t:.1f}°C — Comfortable range for skin."


_RISK_ORDER = {"high": 3, "medium": 2, "low": 1}


def analyse_environment(data: dict[str, Any]) -> dict[str, Any]:
    """Apply skin risk logic to raw weather values."""
    uv   = float(data.get("uv_index")   or 0)
    aqi  = float(data.get("aqi")        or 1)
    hum  = float(data.get("humidity")   or 50)
    temp = float(data.get("temperature") or 22)
    pm25 = float(data.get("pm25")       or 0)
    pm10 = float(data.get("pm10")       or 0)

    factors: list[FactorScore] = []
    advice:  list[str]         = []

    def _add(name, value, risk, note):
        factors.append(FactorScore(factor=name, value=round(value, 2), risk=risk, note=note))

    uv_r,  uv_n  = _uv_risk(uv)
    aqi_r, aqi_n = _aqi_risk(aqi)
    hum_r, hum_n = _humidity_risk(hum)
    tmp_r, tmp_n = _temp_risk(temp)
    pm_r,  pm_n  = _pm25_risk(pm25)

    _add("UV Index",     uv,   uv_r,  uv_n)
    _add("AQI",          aqi,  aqi_r, aqi_n)
    _add("Humidity",     hum,  hum_r, hum_n)
    _add("Temperature",  temp, tmp_r, tmp_n)
    _add("PM2.5",        pm25, pm_r,  pm_n)

    # Overall = worst single factor
    overall   = max(factors, key=lambda f: _RISK_ORDER[f.risk])
    env_risk  = overall.risk
    # Most influential = highest-risk, then highest value
    high_facs = [f for f in factors if f.risk == env_risk]
    most_inf  = max(high_facs, key=lambda f: f.value)

    # Actionable skin advice
    for f in factors:
        if f.risk in {"medium", "high"}:
            advice.append(f.note)

    if uv >= 6:
        advice.append("Apply SPF 30–50+ broad-spectrum sunscreen. Reapply every 2 hours outdoors.")
    if pm25 >= 12:
        advice.append("Cleanse face gently after being outdoors to remove fine particles.")
    if hum < 40:
        advice.append("Apply fragrance-free moisturiser immediately after bathing.")
    if hum > 70:
        advice.append("Keep skin folds dry; wear breathable cotton fabrics.")
    if temp >= 28:
        advice.append("Stay cool; change out of sweaty clothing promptly.")
    if aqi >= 3:
        advice.append("Consider a gentle antioxidant serum (vitamin C) to counter pollution oxidative stress.")

    data["factor_scores"]           = [f.model_dump() for f in factors]
    data["environment_risk"]        = env_risk
    data["most_influential_factor"] = most_inf.factor
    data["skin_advice"]             = list(dict.fromkeys(advice))
    return data


def normalise_env_features(data: dict[str, Any]) -> list[float]:
    return [
        (data.get("temperature") or 22.0) / 50.0,
        (data.get("humidity")    or 50.0) / 100.0,
        (data.get("uv_index")    or 0.0)  / 12.0,
        (data.get("aqi")         or 1.0)  / 5.0,
        (data.get("pm25")        or 0.0)  / 100.0,
        (data.get("pm10")        or 0.0)  / 150.0,
    ]


# ── HTTP helper ───────────────────────────────────────────────────────────────

async def _fetch(client: httpx.AsyncClient, url: str, params: dict) -> dict | None:
    try:
        r = await client.get(url, params=params, timeout=_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        logger.warning("OpenWeather %s → HTTP %d", url, e.response.status_code)
        return None
    except Exception as e:
        logger.warning("OpenWeather fetch failed (%s): %s", url, e)
        return None


# ── Main fetch function ───────────────────────────────────────────────────────

async def _fetch_all(lat: float, lon: float) -> dict[str, Any]:
    key = settings.openweather_api_key
    if not key or key == "your_openweather_api_key_here":
        logger.warning("No OpenWeather API key — returning mock data")
        return _mock_data(lat, lon)

    async with httpx.AsyncClient() as client:
        weather_task   = _fetch(client, _OW_CURRENT,
                                {"lat": lat, "lon": lon, "appid": key, "units": "metric"})
        pollution_task = _fetch(client, _OW_POLLUTION,
                                {"lat": lat, "lon": lon, "appid": key})
        # Try One Call 3.0 first for UV, fall back to legacy /uvi
        onecall_task   = _fetch(client, _OW_ONECALL,
                                {"lat": lat, "lon": lon, "appid": key,
                                 "exclude": "minutely,hourly,daily,alerts", "units": "metric"})

        weather, pollution, onecall = await asyncio.gather(
            weather_task, pollution_task, onecall_task
        )

        # UV fallback to legacy endpoint if One Call failed
        uv_val = None
        if onecall and "current" in onecall:
            uv_val = onecall["current"].get("uvi")
        if uv_val is None:
            uv_resp = await _fetch(client, _OW_UV, {"lat": lat, "lon": lon, "appid": key})
            if uv_resp:
                uv_val = uv_resp.get("value")

    data: dict[str, Any] = {
        "latitude":  lat,
        "longitude": lon,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }

    if weather:
        data["temperature"]       = round(weather.get("main", {}).get("temp", 0), 1)
        data["humidity"]          = weather.get("main", {}).get("humidity")
        data["weather_condition"] = weather.get("weather", [{}])[0].get("description", "").title()
        data["city"]              = weather.get("name")
        data["wind_speed"]        = weather.get("wind", {}).get("speed")

    if uv_val is not None:
        data["uv_index"] = round(float(uv_val), 1)

    if pollution:
        entry = pollution.get("list", [{}])[0]
        data["aqi"]  = entry.get("main", {}).get("aqi")
        comp         = entry.get("components", {})
        data["pm25"] = round(comp.get("pm2_5", 0), 1)
        data["pm10"] = round(comp.get("pm10",  0), 1)
        data["no2"]  = round(comp.get("no2",   0), 1)
        data["o3"]   = round(comp.get("o3",    0), 1)

    return analyse_environment(data)


def _mock_data(lat: float, lon: float) -> dict[str, Any]:
    """Used only when no API key is set."""
    import math
    # Vary by location so different cities get different values
    seed = abs(math.sin(lat) * math.cos(lon)) * 100
    data = {
        "latitude": lat, "longitude": lon,
        "temperature":  round(15 + seed % 25, 1),
        "humidity":     round(40 + seed % 45, 0),
        "uv_index":     round(1  + seed % 10, 1),
        "aqi":          int(1 + seed % 4),
        "pm25":         round(5  + seed % 30, 1),
        "pm10":         round(10 + seed % 50, 1),
        "weather_condition": "Clear Sky",
        "city":         "Demo Location",
        "fetched_at":   datetime.now(timezone.utc).isoformat(),
        "_mock":        True,
    }
    return analyse_environment(data)


# ── Geocoding ─────────────────────────────────────────────────────────────────

async def _city_to_latlon(city: str) -> tuple[float, float, str] | None:
    key = settings.openweather_api_key
    if not key or key == "your_openweather_api_key_here":
        return 40.7128, -74.0060, city
    async with httpx.AsyncClient() as client:
        results = await _fetch(client, _OW_GEO_CITY,
                               {"q": city, "limit": 1, "appid": key})
    if results and isinstance(results, list) and len(results) > 0:
        r = results[0]
        return r["lat"], r["lon"], r.get("name", city)
    return None


async def _zip_to_latlon(zip_code: str, country: str = "US") -> tuple[float, float, str] | None:
    key = settings.openweather_api_key
    if not key or key == "your_openweather_api_key_here":
        return 40.7128, -74.0060, zip_code
    async with httpx.AsyncClient() as client:
        result = await _fetch(client, _OW_GEO_ZIP,
                              {"zip": f"{zip_code},{country}", "appid": key})
    if result and "lat" in result:
        return result["lat"], result["lon"], result.get("name", zip_code)
    return None


# ── Public API ────────────────────────────────────────────────────────────────

async def get_env_by_latlon(lat: float, lon: float) -> EnvironmentOut:
    data = await _fetch_all(lat, lon)
    data["fetched_at"] = datetime.now(timezone.utc)
    return EnvironmentOut(**_to_schema_dict(data))


async def get_env_by_city(city: str) -> EnvironmentOut:
    geo = await _city_to_latlon(city)
    if not geo:
        raise ExternalAPIException(f"City '{city}' not found")
    lat, lon, resolved = geo
    data = await _fetch_all(lat, lon)
    data["city"]       = resolved
    data["fetched_at"] = datetime.now(timezone.utc)
    return EnvironmentOut(**_to_schema_dict(data))


async def get_env_by_zip(zip_code: str, country: str = "US") -> EnvironmentOut:
    geo = await _zip_to_latlon(zip_code, country)
    if not geo:
        raise ExternalAPIException(f"ZIP '{zip_code}' not found")
    lat, lon, city = geo
    data = await _fetch_all(lat, lon)
    data["city"]       = city
    data["zip_code"]   = zip_code
    data["fetched_at"] = datetime.now(timezone.utc)
    return EnvironmentOut(**_to_schema_dict(data))


def _to_schema_dict(data: dict) -> dict:
    return {
        "temperature":             data.get("temperature"),
        "humidity":                data.get("humidity"),
        "uv_index":                data.get("uv_index"),
        "aqi":                     data.get("aqi"),
        "pm25":                    data.get("pm25"),
        "pm10":                    data.get("pm10"),
        "weather_condition":       data.get("weather_condition"),
        "latitude":                data.get("latitude"),
        "longitude":               data.get("longitude"),
        "city":                    data.get("city"),
        "zip_code":                data.get("zip_code"),
        "environment_risk":        data.get("environment_risk", "low"),
        "most_influential_factor": data.get("most_influential_factor"),
        "factor_scores":           data.get("factor_scores", []),
        "skin_advice":             data.get("skin_advice", []),
        "fetched_at":              data.get("fetched_at"),
    }
