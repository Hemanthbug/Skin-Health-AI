"""Sharing an analysis with a clinician, and the clinician's review notes."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class ReportShare(Base):
    """A patient gave one clinician access to one of their analyses."""
    __tablename__ = "report_shares"
    __table_args__ = (UniqueConstraint("analysis_id", "clinician_id", name="uq_share_analysis_clinician"),)

    id:           Mapped[int]      = mapped_column(Integer, primary_key=True, index=True)
    analysis_id:  Mapped[int]      = mapped_column(ForeignKey("analysis_records.id", ondelete="CASCADE"), nullable=False, index=True)
    patient_id:   Mapped[int]      = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    clinician_id: Mapped[int]      = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    created_at:   Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ClinicianReview(Base):
    """A clinician's note on a shared analysis. Visible to the patient."""
    __tablename__ = "clinician_reviews"

    id:           Mapped[int]      = mapped_column(Integer, primary_key=True, index=True)
    analysis_id:  Mapped[int]      = mapped_column(ForeignKey("analysis_records.id", ondelete="CASCADE"), nullable=False, index=True)
    clinician_id: Mapped[int]      = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    note:         Mapped[str]      = mapped_column(Text, nullable=False)
    created_at:   Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
