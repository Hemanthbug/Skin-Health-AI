from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, UploadFile, Query
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.service import get_current_user
from app.database import get_db
from app.prediction.models import AnalysisRecord, PredictionResult, AnalysisJournal
from app.prediction.schemas import (
    AnalysisHistoryItem,
    AnalysisHistoryResponse,
    ImagePredictionResponse,
    VideoPredictionResponse,
)
from app.prediction.service import run_image_prediction
from app.video.service import run_video_prediction
from app.users.models import User
from app.utils.exceptions import NotFoundException
from app.utils.signed_files import sign_response
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/predict", tags=["Prediction"])
history_router = APIRouter(prefix="/api/history", tags=["Analysis History"])


# ── POST /api/predict/image ───────────────────────────────────────────────────

@router.post(
    "/image",
    response_model=ImagePredictionResponse,
    status_code=200,
    summary="Upload a skin image and run AI analysis",
)
async def predict_image_endpoint(
    file: UploadFile = File(..., description="Skin image (JPEG/PNG/WEBP, max 10 MB)"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ImagePredictionResponse:
    return sign_response(await run_image_prediction(file, current_user.id, db))


@router.post(
    "/video",
    response_model=VideoPredictionResponse,
    status_code=200,
    summary="Upload a skin video and run AI analysis across extracted frames",
)
async def predict_video_endpoint(
    file: UploadFile = File(..., description="Skin video (MP4/MOV/AVI, max 500 MB)"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> VideoPredictionResponse:
    """
    Full video pipeline:
    - Extracts frames every 2 seconds (max 30 frames)
    - Filters blurry frames via sharpness gate
    - Runs ConvNeXt on each sharp frame
    - Aggregates predictions with confidence-weighted voting
    - Generates Grad-CAM for top-3 highest-confidence frames
    - Returns video-level result with frame heatmaps
    """
    return sign_response(await run_video_prediction(file, current_user.id, db))


# ── GET /api/history ──────────────────────────────────────────────────────────

@history_router.get(
    "",
    response_model=AnalysisHistoryResponse,
    summary="List all past analyses for the current user",
)
async def get_history(
    page:     int = Query(1,  ge=1,  description="Page number"),
    per_page: int = Query(10, ge=1, le=50, description="Items per page"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> AnalysisHistoryResponse:
    offset = (page - 1) * per_page

    # Total count
    count_q = select(func.count()).where(AnalysisRecord.user_id == current_user.id)
    total   = (await db.execute(count_q)).scalar_one()

    # Paginated rows with joined prediction
    q = (
        select(AnalysisRecord, PredictionResult, AnalysisJournal)
        .outerjoin(PredictionResult, PredictionResult.analysis_id == AnalysisRecord.id)
        .outerjoin(AnalysisJournal, AnalysisJournal.analysis_id == AnalysisRecord.id)
        .where(AnalysisRecord.user_id == current_user.id)
        .order_by(AnalysisRecord.created_at.desc())
        .offset(offset)
        .limit(per_page)
    )
    rows = (await db.execute(q)).all()

    from app.recommendation.safety import melanoma_safety_alert
    items = [
        AnalysisHistoryItem(
            analysis_id     = analysis.id,
            input_type      = analysis.input_type,
            status          = analysis.status,
            predicted_class = pred.prediction_class if pred else None,
            confidence      = pred.confidence       if pred else None,
            risk_level      = "uncertain",
            safety_alert    = melanoma_safety_alert(pred.top_3_predictions if pred else []),
            created_at      = analysis.created_at,
            journal = {"tracking_label": journal.tracking_label, "notes": journal.notes} if journal else {},
        )
        for analysis, pred, journal in rows
    ]

    return AnalysisHistoryResponse(total=total, items=items)


# ── GET /api/history/{analysis_id} ───────────────────────────────────────────

@history_router.get(
    "/{analysis_id}",
    response_model=ImagePredictionResponse,
    summary="Get full result for a single past analysis",
)
async def get_analysis(
    analysis_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ImagePredictionResponse:
    return sign_response(await load_analysis_detail(analysis_id, db, owner_id=current_user.id))


async def load_analysis_detail(
    analysis_id: int, db: AsyncSession, owner_id: int | None = None,
) -> ImagePredictionResponse:
    """Build the full stored result for one analysis.

    With `owner_id`, only that user's analysis is returned. Callers that pass
    None (the clinician view) must check access themselves first.
    """
    from sqlalchemy.orm import selectinload

    q = (
        select(AnalysisRecord)
        .options(
            selectinload(AnalysisRecord.prediction),
            selectinload(AnalysisRecord.recommendation),
            selectinload(AnalysisRecord.uploaded_file),
        )
        .where(AnalysisRecord.id == analysis_id)
    )
    if owner_id is not None:
        q = q.where(AnalysisRecord.user_id == owner_id)
    result  = await db.execute(q)
    analysis = result.scalar_one_or_none()

    if not analysis:
        raise NotFoundException("Analysis")

    pred = analysis.prediction
    rec  = analysis.recommendation

    if not pred:
        raise NotFoundException("Prediction result for this analysis")

    from app.prediction.schemas import (
        DiseaseContextOut, ExplainabilityOut, PredictionOut,
        RecommendationOut, SkinLayerInfo, TopPrediction,
    )
    def _url(path: str | None, subfolder: str) -> str | None:
        if not path:
            return None
        # Handle both absolute paths and relative paths like "outputs/shap/xxx.png"
        fname = Path(path).name
        return f"/outputs/{subfolder}/{fname}"

    # Replay stored explanation metadata; never recalculate a different explanation
    # while displaying an old plot. Legacy overlays must be regenerated explicitly.
    metadata = (rec.recommendation_json or {}).get("analysis_metadata", {}) if rec else {}
    stored_explanation = metadata.get("explainability", {})
    from app.prediction.models import AnalysisJournal
    journal = await db.get(AnalysisJournal, analysis.id)

    # Apply the current display policy to legacy records without overwriting
    # historical predictions, recommendations, or explanation provenance.
    from app.recommendation.engine import build_recommendation
    rec_out = RecommendationOut(**build_recommendation(pred.prediction_class, pred.confidence))

    from app.recommendation.safety import melanoma_safety_alert
    # New records store the alert computed from every class score; legacy records
    # only kept the top 3, which still covers the rank part of the rule.
    safety_alert = metadata.get("safety_alert") or melanoma_safety_alert(pred.top_3_predictions)

    return ImagePredictionResponse(
        analysis_id     = analysis.id,
        safety_alert    = safety_alert,
        input_type      = analysis.input_type,
        status          = analysis.status,
        prediction      = PredictionOut(
            predicted_class   = pred.prediction_class,
            confidence        = pred.confidence,
            top_3_predictions = [TopPrediction(**p) for p in (pred.top_3_predictions or [])],
            # Replay the certainty shown at analysis time; older records were never assessed.
            **({"certainty": metadata["certainty"]} if metadata.get("certainty") else {}),
        ),
        skin_layer      = SkinLayerInfo(
            primary_layer = pred.primary_layer or "Epidermis",
            epi   = int(pred.epi   or 0),
            der   = int(pred.der   or 0),
            sub   = int(pred.sub   or 0),
            depth = pred.depth or 1,
        ),
        disease_context = DiseaseContextOut(
            group                = pred.disease_group        or "Skin condition",
            ml_visual_features   = pred.ml_visual_features   or [],
            cause_features       = pred.cause_features        or [],
            environment_features = pred.environment_features  or [],
            treatment_category   = pred.treatment_category    or [],
            risk                 = "uncertain",
        ),
        explainability  = ExplainabilityOut(
            gradcam_image_url = _url(pred.gradcam_path, "gradcam"),
            model_input_url = stored_explanation.get("model_input_url"),
            gradcam_version = stored_explanation.get("gradcam_version"),
        ),
        recommendation  = rec_out,
        journal = {"tracking_label": journal.tracking_label, "notes": journal.notes} if journal else {},
        model_info = metadata.get("model", {}),
        n_frames_total = metadata.get("video", {}).get("n_frames_total"),
        n_frames_analysed = metadata.get("video", {}).get("n_frames_analysed"),
        gradcam_frames = metadata.get("video", {}).get("gradcam_frames", []),
        created_at      = analysis.created_at,
    )


from pydantic import BaseModel, Field

class JournalUpdate(BaseModel):
    tracking_label: str = Field(default="", max_length=100)
    notes: str = Field(default="", max_length=2000)


@history_router.put("/{analysis_id}/journal")
async def update_journal(analysis_id: int, payload: JournalUpdate,
                         current_user: User = Depends(get_current_user),
                         db: AsyncSession = Depends(get_db)):
    from app.prediction.models import AnalysisJournal
    analysis = await db.get(AnalysisRecord, analysis_id)
    if not analysis or analysis.user_id != current_user.id:
        raise NotFoundException("Analysis")
    journal = await db.get(AnalysisJournal, analysis_id)
    if journal is None:
        journal = AnalysisJournal(analysis_id=analysis_id)
        db.add(journal)
    journal.tracking_label = payload.tracking_label.strip()
    journal.notes = payload.notes.strip()
    await db.flush()
    return {"tracking_label": journal.tracking_label, "notes": journal.notes}
