"""Three-role access: patients share results, clinicians review, admins manage roles.

Access rules
- Patient (every account): analyses own photos, shares an analysis with an
  approved clinician, removes that access, reads the clinician's notes.
- Clinician: everything a patient can do, plus read and add notes to analyses
  that were shared with them, and nothing else.
- Admin: approves clinician requests and changes roles. Admins do not get
  access to patients' photos or results through this role.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.service import get_current_user, require_roles
from app.care_team.models import ClinicianReview, ReportShare
from app.care_team.schemas import (
    AdminUserOut, CaseItem, CaseList, ClinicianDecision, ClinicianOut,
    ReviewCreate, ReviewOut, RoleUpdate, ShareCreate, ShareOut, SharingStatus,
)
from app.database import get_db
from app.prediction.models import AnalysisRecord, PredictionResult
from app.prediction.schemas import ImagePredictionResponse
from app.users.models import User
from app.users.schemas import UserOut
from app.utils.exceptions import AppException, NotFoundException
from app.utils.logger import get_logger

logger = get_logger(__name__)

account_router   = APIRouter(prefix="/api/account",   tags=["Account"])
sharing_router   = APIRouter(prefix="/api/history",   tags=["Sharing"])
clinician_router = APIRouter(prefix="/api/clinician", tags=["Clinician"])
admin_router     = APIRouter(prefix="/api/admin",     tags=["Admin"])

clinician_only = require_roles("clinician")
admin_only     = require_roles("admin")


# ── Shared helpers ────────────────────────────────────────────────────────────

async def _own_analysis(analysis_id: int, user: User, db: AsyncSession) -> AnalysisRecord:
    analysis = await db.get(AnalysisRecord, analysis_id)
    if not analysis or analysis.user_id != user.id:
        raise NotFoundException("Analysis")
    return analysis


async def _reviews(analysis_id: int, db: AsyncSession) -> list[ReviewOut]:
    rows = (await db.execute(
        select(ClinicianReview, User.name)
        .join(User, User.id == ClinicianReview.clinician_id)
        .where(ClinicianReview.analysis_id == analysis_id)
        .order_by(ClinicianReview.created_at, ClinicianReview.id)
    )).all()
    return [
        ReviewOut(id=r.id, clinician_id=r.clinician_id, clinician_name=name,
                  note=r.note, created_at=r.created_at)
        for r, name in rows
    ]


async def _require_share(analysis_id: int, clinician: User, db: AsyncSession) -> None:
    share = (await db.execute(
        select(ReportShare.id).where(
            ReportShare.analysis_id == analysis_id,
            ReportShare.clinician_id == clinician.id,
        )
    )).scalar_one_or_none()
    if share is None:
        # Same answer as a missing analysis, so clinicians can't probe for ids.
        raise NotFoundException("Analysis")


# ── Account: ask for clinician access ─────────────────────────────────────────

@account_router.post("/clinician-request", response_model=UserOut,
                     summary="Ask an admin for clinician access")
async def request_clinician_access(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserOut:
    if current_user.role != "patient":
        raise AppException("Only patient accounts can request clinician access.",
                           status_code=status.HTTP_409_CONFLICT)
    if current_user.clinician_status != "pending":
        current_user.clinician_status = "pending"
        await db.flush()
        await db.refresh(current_user)
    return UserOut.model_validate(current_user)


# ── Patient: share an analysis ────────────────────────────────────────────────

@sharing_router.get("/clinicians/available", response_model=list[ClinicianOut],
                    summary="List approved clinicians a result can be shared with")
async def list_clinicians(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[ClinicianOut]:
    rows = (await db.execute(
        select(User.id, User.name).where(User.role == "clinician", User.id != current_user.id)
        .order_by(User.name)
    )).all()
    return [ClinicianOut(id=i, name=n) for i, n in rows]


@sharing_router.get("/{analysis_id}/sharing", response_model=SharingStatus,
                    summary="Who can see this analysis, and their notes")
async def get_sharing(
    analysis_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> SharingStatus:
    await _own_analysis(analysis_id, current_user, db)
    rows = (await db.execute(
        select(ReportShare, User.name)
        .join(User, User.id == ReportShare.clinician_id)
        .where(ReportShare.analysis_id == analysis_id)
        .order_by(ReportShare.created_at)
    )).all()
    return SharingStatus(
        shares=[ShareOut(clinician_id=s.clinician_id, clinician_name=n, shared_at=s.created_at)
                for s, n in rows],
        reviews=await _reviews(analysis_id, db),
    )


@sharing_router.post("/{analysis_id}/sharing", response_model=SharingStatus, status_code=201,
                     summary="Share this analysis with an approved clinician")
async def share_analysis(
    analysis_id: int,
    payload: ShareCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> SharingStatus:
    await _own_analysis(analysis_id, current_user, db)
    clinician = await db.get(User, payload.clinician_id)
    if not clinician or clinician.role != "clinician" or clinician.id == current_user.id:
        raise NotFoundException("Clinician")
    exists = (await db.execute(
        select(ReportShare.id).where(ReportShare.analysis_id == analysis_id,
                                     ReportShare.clinician_id == clinician.id)
    )).scalar_one_or_none()
    if exists is None:
        db.add(ReportShare(analysis_id=analysis_id, patient_id=current_user.id,
                           clinician_id=clinician.id))
        await db.flush()
        logger.info("Analysis %d shared with clinician %d", analysis_id, clinician.id)
    return await get_sharing(analysis_id, current_user, db)


@sharing_router.delete("/{analysis_id}/sharing/{clinician_id}", response_model=SharingStatus,
                       summary="Stop sharing this analysis with a clinician")
async def unshare_analysis(
    analysis_id: int,
    clinician_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> SharingStatus:
    await _own_analysis(analysis_id, current_user, db)
    await db.execute(delete(ReportShare).where(ReportShare.analysis_id == analysis_id,
                                               ReportShare.clinician_id == clinician_id))
    await db.flush()
    return await get_sharing(analysis_id, current_user, db)


# ── Clinician: review shared cases ────────────────────────────────────────────

@clinician_router.get("/cases", response_model=CaseList,
                      summary="Analyses patients have shared with me")
async def list_cases(
    clinician: User = Depends(clinician_only),
    db: AsyncSession = Depends(get_db),
) -> CaseList:
    from app.recommendation.safety import melanoma_safety_alert

    review_count = (
        select(func.count(ClinicianReview.id))
        .where(ClinicianReview.analysis_id == ReportShare.analysis_id,
               ClinicianReview.clinician_id == clinician.id)
        .scalar_subquery()
    )
    rows = (await db.execute(
        select(ReportShare, AnalysisRecord, PredictionResult, User.name, review_count)
        .join(AnalysisRecord, AnalysisRecord.id == ReportShare.analysis_id)
        .outerjoin(PredictionResult, PredictionResult.analysis_id == AnalysisRecord.id)
        .join(User, User.id == ReportShare.patient_id)
        .where(ReportShare.clinician_id == clinician.id)
        .order_by(ReportShare.created_at.desc())
    )).all()
    return CaseList(items=[
        CaseItem(
            analysis_id=a.id, patient_name=name, input_type=a.input_type,
            predicted_class=p.prediction_class if p else None,
            confidence=p.confidence if p else None,
            melanoma_alert=melanoma_safety_alert(p.top_3_predictions if p else [])["triggered"],
            shared_at=s.created_at, review_count=n or 0,
        )
        for s, a, p, name, n in rows
    ])


@clinician_router.get("/cases/{analysis_id}", response_model=ImagePredictionResponse,
                      summary="Full result for a shared analysis")
async def get_case(
    analysis_id: int,
    clinician: User = Depends(clinician_only),
    db: AsyncSession = Depends(get_db),
) -> ImagePredictionResponse:
    await _require_share(analysis_id, clinician, db)
    from app.prediction.routes import load_analysis_detail
    from app.utils.signed_files import sign_response
    return sign_response(await load_analysis_detail(analysis_id, db))


@clinician_router.get("/cases/{analysis_id}/reviews", response_model=list[ReviewOut])
async def get_case_reviews(
    analysis_id: int,
    clinician: User = Depends(clinician_only),
    db: AsyncSession = Depends(get_db),
) -> list[ReviewOut]:
    await _require_share(analysis_id, clinician, db)
    return await _reviews(analysis_id, db)


@clinician_router.post("/cases/{analysis_id}/reviews", response_model=list[ReviewOut],
                       status_code=201, summary="Add a review note to a shared analysis")
async def add_case_review(
    analysis_id: int,
    payload: ReviewCreate,
    clinician: User = Depends(clinician_only),
    db: AsyncSession = Depends(get_db),
) -> list[ReviewOut]:
    await _require_share(analysis_id, clinician, db)
    db.add(ClinicianReview(analysis_id=analysis_id, clinician_id=clinician.id, note=payload.note))
    await db.flush()
    return await _reviews(analysis_id, db)


# ── Admin: manage roles ───────────────────────────────────────────────────────

@admin_router.get("/users", response_model=list[AdminUserOut], summary="List accounts")
async def list_users(
    pending_only: bool = False,
    admin: User = Depends(admin_only),
    db: AsyncSession = Depends(get_db),
) -> list[AdminUserOut]:
    q = select(User).order_by(User.created_at.desc(), User.id.desc())
    if pending_only:
        q = q.where(User.clinician_status == "pending")
    return [AdminUserOut.model_validate(u) for u in (await db.execute(q)).scalars()]


async def _other_user(user_id: int, admin: User, db: AsyncSession) -> User:
    if user_id == admin.id:
        # Stops an admin from removing their own access and leaving no admin.
        raise AppException("You can't change your own role.", status_code=status.HTTP_409_CONFLICT)
    user = await db.get(User, user_id)
    if not user:
        raise NotFoundException("User")
    return user


@admin_router.post("/users/{user_id}/clinician-decision", response_model=AdminUserOut,
                   summary="Approve or reject a clinician access request")
async def decide_clinician(
    user_id: int,
    payload: ClinicianDecision,
    admin: User = Depends(admin_only),
    db: AsyncSession = Depends(get_db),
) -> AdminUserOut:
    user = await _other_user(user_id, admin, db)
    if user.clinician_status != "pending":
        raise AppException("This account has no pending clinician request.",
                           status_code=status.HTTP_409_CONFLICT)
    if payload.approve:
        user.role, user.clinician_status = "clinician", "approved"
    else:
        user.clinician_status = "rejected"
    await db.flush()
    await db.refresh(user)
    logger.info("Admin %d %s clinician request of user %d",
                admin.id, "approved" if payload.approve else "rejected", user.id)
    return AdminUserOut.model_validate(user)


@admin_router.put("/users/{user_id}/role", response_model=AdminUserOut,
                  summary="Change an account's role")
async def set_role(
    user_id: int,
    payload: RoleUpdate,
    admin: User = Depends(admin_only),
    db: AsyncSession = Depends(get_db),
) -> AdminUserOut:
    user = await _other_user(user_id, admin, db)
    user.role = payload.role
    if payload.role == "clinician":
        user.clinician_status = "approved"
    elif user.clinician_status in ("approved", "pending"):
        user.clinician_status = None
    await db.flush()
    await db.refresh(user)
    logger.info("Admin %d set role of user %d to %s", admin.id, user.id, user.role)
    return AdminUserOut.model_validate(user)
