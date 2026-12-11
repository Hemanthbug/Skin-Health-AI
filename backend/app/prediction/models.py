"""
Database ORM models for the prediction pipeline.

Tables created here:
  uploaded_files       — every uploaded image or video
  analysis_records     — one record per analysis run
  prediction_results   — ConvNeXt output + disease context
  recommendation_records — medical rec engine output (populated Phase 8)

EnvironmentRecord is added in Phase 6 (environment module).
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


# ── Uploaded files ────────────────────────────────────────────────────────────

class UploadedFile(Base):
    __tablename__ = "uploaded_files"

    id:                Mapped[int]           = mapped_column(Integer, primary_key=True, index=True)
    user_id:           Mapped[int]           = mapped_column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    file_type:         Mapped[str]           = mapped_column(String(16), nullable=False)
    original_filename: Mapped[str]           = mapped_column(String(255), nullable=False)
    stored_filename:   Mapped[str]           = mapped_column(String(255), nullable=False, unique=True)
    file_path:         Mapped[str]           = mapped_column(String(512), nullable=False)
    mime_type:         Mapped[str | None]    = mapped_column(String(128), nullable=True)
    file_size:         Mapped[int | None]    = mapped_column(Integer, nullable=True)
    created_at:        Mapped[datetime]      = mapped_column(DateTime(timezone=True), server_default=func.now())

    analyses: Mapped[list["AnalysisRecord"]] = relationship("AnalysisRecord", back_populates="uploaded_file")

    def __repr__(self) -> str:
        return f"<UploadedFile id={self.id} type={self.file_type!r} name={self.original_filename!r}>"


class AnalysisRecord(Base):
    __tablename__ = "analysis_records"

    id:               Mapped[int]      = mapped_column(Integer, primary_key=True, index=True)
    user_id:          Mapped[int]      = mapped_column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    uploaded_file_id: Mapped[int]      = mapped_column(Integer, ForeignKey("uploaded_files.id", ondelete="CASCADE"), nullable=False)
    input_type:       Mapped[str]      = mapped_column(String(16), nullable=False)
    status:           Mapped[str]      = mapped_column(String(32), default="completed")
    created_at:       Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at:       Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    uploaded_file:  Mapped["UploadedFile"]         = relationship("UploadedFile", back_populates="analyses")
    prediction:     Mapped["PredictionResult"]     = relationship("PredictionResult", back_populates="analysis", uselist=False)
    recommendation: Mapped["RecommendationRecord"] = relationship("RecommendationRecord", back_populates="analysis", uselist=False)

    def __repr__(self) -> str:
        return f"<AnalysisRecord id={self.id} type={self.input_type!r} status={self.status!r}>"


class PredictionResult(Base):
    __tablename__ = "prediction_results"

    id:                   Mapped[int]        = mapped_column(Integer, primary_key=True, index=True)
    analysis_id:          Mapped[int]        = mapped_column(Integer, ForeignKey("analysis_records.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)

    prediction_class:     Mapped[str]        = mapped_column(String(255), nullable=False)
    confidence:           Mapped[float]      = mapped_column(Float, nullable=False)
    top_3_predictions:    Mapped[dict]       = mapped_column(JSON, nullable=False)

    primary_layer:        Mapped[str | None] = mapped_column(String(128), nullable=True)
    epi:                  Mapped[bool | None]= mapped_column(Boolean, nullable=True)
    der:                  Mapped[bool | None]= mapped_column(Boolean, nullable=True)
    sub:                  Mapped[bool | None]= mapped_column(Boolean, nullable=True)
    depth:                Mapped[int | None] = mapped_column(Integer, nullable=True)
    disease_group:        Mapped[str | None] = mapped_column(String(128), nullable=True)
    risk_level:           Mapped[str | None] = mapped_column(String(16), nullable=True)
    ml_visual_features:   Mapped[dict | None]= mapped_column(JSON, nullable=True)
    cause_features:       Mapped[dict | None]= mapped_column(JSON, nullable=True)
    environment_features: Mapped[dict | None]= mapped_column(JSON, nullable=True)
    treatment_category:   Mapped[dict | None]= mapped_column(JSON, nullable=True)

    gradcam_path:         Mapped[str | None] = mapped_column(String(512), nullable=True)
    shap_path:            Mapped[str | None] = mapped_column(String(512), nullable=True)

    created_at:           Mapped[datetime]   = mapped_column(DateTime(timezone=True), server_default=func.now())

    analysis: Mapped["AnalysisRecord"] = relationship("AnalysisRecord", back_populates="prediction")

    def __repr__(self) -> str:
        return f"<PredictionResult id={self.id} class={self.prediction_class!r} conf={self.confidence:.2f}>"


class RecommendationRecord(Base):
    __tablename__ = "recommendation_records"

    id:                  Mapped[int]        = mapped_column(Integer, primary_key=True, index=True)
    analysis_id:         Mapped[int]        = mapped_column(Integer, ForeignKey("analysis_records.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)

    summary:             Mapped[str | None] = mapped_column(Text, nullable=True)
    possible_triggers:   Mapped[dict | None]= mapped_column(JSON, nullable=True)
    care_steps:          Mapped[dict | None]= mapped_column(JSON, nullable=True)
    urgent_warning:      Mapped[dict | None]= mapped_column(JSON, nullable=True)
    disclaimer:          Mapped[str | None] = mapped_column(Text, nullable=True)
    recommendation_json: Mapped[dict | None]= mapped_column(JSON, nullable=True)

    created_at:          Mapped[datetime]   = mapped_column(DateTime(timezone=True), server_default=func.now())

    analysis: Mapped["AnalysisRecord"] = relationship("AnalysisRecord", back_populates="recommendation")


class AnalysisJournal(Base):
    """User-entered observations; never interpreted as a model diagnosis."""
    __tablename__ = "analysis_journals"
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analysis_records.id", ondelete="CASCADE"), primary_key=True)
    tracking_label: Mapped[str] = mapped_column(String(100), default="")
    notes: Mapped[str] = mapped_column(Text, default="")
