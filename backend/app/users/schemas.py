from datetime import datetime

from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator

Role = Literal["patient", "clinician", "admin"]


class UserCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=120, examples=["Jane Doe"])
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)
    # Asks an admin for clinician access. The account starts as a patient either way.
    request_clinician: bool = False

    @field_validator("name")
    @classmethod
    def name_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Name must not be blank")
        return v.strip()


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: int
    name: str
    email: EmailStr
    role: Role = "patient"
    clinician_status: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut
