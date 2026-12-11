from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class EnvironmentRecord(Base):
    __tablename__ = "environment_records"

    id:                    Mapped[int]        = mapped_column(Integer, primary_key=True, index=True)
    analysis_id:           Mapped[int | None] = mapped_column(
        Integer, ForeignKey("analysis_records.id", ondelete="SET NULL"),
        nullable=True, index=True,
    )

    # Raw weather values
    temperature:           Mapped[float | None] = mapped_column(Float, nullable=True)   # °C
    humidity:              Mapped[float | None] = mapped_column(Float, nullable=True)   # %
    uv_index:              Mapped[float | None] = mapped_column(Float, nullable=True)
    aqi:                   Mapped[float | None] = mapped_column(Float, nullable=True)
    pm25:                  Mapped[float | None] = mapped_column(Float, nullable=True)   # µg/m³
    pm10:                  Mapped[float | None] = mapped_column(Float, nullable=True)
    weather_condition:     Mapped[str | None]   = mapped_column(String(128), nullable=True)

    # Location
    latitude:              Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude:             Mapped[float | None] = mapped_column(Float, nullable=True)
    city:                  Mapped[str | None]   = mapped_column(String(128), nullable=True)
    zip_code:              Mapped[str | None]   = mapped_column(String(32), nullable=True)

    # Derived risk
    environment_risk:      Mapped[str | None]   = mapped_column(String(16), nullable=True)  # low|medium|high
    most_influential_factor: Mapped[str | None] = mapped_column(String(64), nullable=True)

    created_at:            Mapped[datetime]     = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    def __repr__(self) -> str:
        return f"<EnvironmentRecord id={self.id} city={self.city!r} risk={self.environment_risk!r}>"
