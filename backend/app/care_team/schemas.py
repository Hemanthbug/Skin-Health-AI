from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ClinicianOut(BaseModel):
    id: int
    name: str


class ShareCreate(BaseModel):
    clinician_id: int


class ReviewCreate(BaseModel):
    note: str = Field(..., min_length=1, max_length=4000)

    @field_validator("note")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Note must not be blank")
        return v.strip()


class ReviewOut(BaseModel):
    id: int
    clinician_id: int
    clinician_name: str
    note: str
    created_at: datetime


class ShareOut(BaseModel):
    clinician_id: int
    clinician_name: str
    shared_at: datetime


class SharingStatus(BaseModel):
    """What the patient sees for one analysis: who has access and what they wrote."""
    shares: list[ShareOut]
    reviews: list[ReviewOut]


class CaseItem(BaseModel):
    analysis_id: int
    patient_name: str
    input_type: str
    predicted_class: str | None
    confidence: float | None
    melanoma_alert: bool
    shared_at: datetime
    review_count: int


class CaseList(BaseModel):
    items: list[CaseItem]


class AdminUserOut(BaseModel):
    id: int
    name: str
    email: str
    role: str
    clinician_status: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class RoleUpdate(BaseModel):
    role: Literal["patient", "clinician", "admin"]


class ClinicianDecision(BaseModel):
    approve: bool
