"""
Explainability file-serving routes.

GET /api/files/gradcam/{filename}   — serve a Grad-CAM overlay image
GET /api/files/shap/{filename}      — serve a SHAP plot image  (Phase 7)
GET /api/files/uploads/{filename}   — serve an uploaded image
GET /api/files/frames/{filename}    — serve a video frame      (Phase 9)

Also exposes a POST /api/explain/gradcam endpoint for on-demand
Grad-CAM generation against a specific analysis_id (useful for
the frontend "re-explain" button).
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.service import get_current_user
from app.config import get_settings
from app.database import get_db
from app.users.models import User

router = APIRouter(prefix="/api/files", tags=["File Serving"])
explain_router = APIRouter(prefix="/api/explain", tags=["Explainability"])

settings = get_settings()


# ── Generic file helper ───────────────────────────────────────────────────────

def _serve(file_path: Path, media_type: str = "image/jpeg") -> FileResponse:
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path.name}")
    return FileResponse(str(file_path), media_type=media_type)


# ── Grad-CAM output ───────────────────────────────────────────────────────────

@router.get("/gradcam/{filename}", summary="Serve a Grad-CAM overlay or heatmap image")
async def serve_gradcam(
    filename: str,
    _: User = Depends(get_current_user),
):
    return _serve(Path(settings.output_dir) / "gradcam" / filename)


# ── SHAP plot ─────────────────────────────────────────────────────────────────

@router.get("/shap/{filename}", summary="Serve a SHAP explanation plot")
async def serve_shap(
    filename: str,
    _: User = Depends(get_current_user),
):
    return _serve(Path(settings.output_dir) / "shap" / filename, media_type="image/png")


# ── Uploaded file ─────────────────────────────────────────────────────────────

@router.get("/uploads/{filename}", summary="Serve an uploaded skin image")
async def serve_upload(
    filename: str,
    _: User = Depends(get_current_user),
):
    # Check both image and video upload dirs
    for subdir in ("images", "videos"):
        p = Path(settings.upload_dir) / subdir / filename
        if p.exists():
            mt = "video/mp4" if subdir == "videos" else "image/jpeg"
            return FileResponse(str(p), media_type=mt)
    raise HTTPException(status_code=404, detail=f"Uploaded file not found: {filename}")


# ── Video frames ──────────────────────────────────────────────────────────────

@router.get("/frames/{filename}", summary="Serve an extracted video frame")
async def serve_frame(
    filename: str,
    _: User = Depends(get_current_user),
):
    return _serve(Path(settings.output_dir) / "frames" / filename)


# ── On-demand Grad-CAM for an existing analysis ───────────────────────────────

@explain_router.post(
    "/gradcam/{analysis_id}",
    summary="Re-generate Grad-CAM for an existing analysis",
)
async def regenerate_gradcam(
    analysis_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload
    from app.prediction.models import AnalysisRecord
    from app.ml.model_loader import get_image_model, get_class_mapping, get_device, is_model_loaded, get_model_info
    from app.explainability.gradcam import generate_gradcam
    from app.prediction.service import preprocess_image

    if not is_model_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    q = (
        select(AnalysisRecord)
        .options(
            selectinload(AnalysisRecord.prediction),
            selectinload(AnalysisRecord.uploaded_file),
            selectinload(AnalysisRecord.recommendation),
        )
        .where(
            AnalysisRecord.id == analysis_id,
            AnalysisRecord.user_id == current_user.id,
        )
    )
    analysis = (await db.execute(q)).scalar_one_or_none()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")

    if analysis.input_type != "image":
        raise HTTPException(status_code=422, detail="Re-analysis of video heatmaps requires a new upload")

    recorded = ((analysis.recommendation.recommendation_json or {}).get("analysis_metadata", {}).get("model", {})
                if analysis.recommendation else {})
    if recorded.get("version") != get_model_info().get("version"):
        raise HTTPException(status_code=409, detail="This analysis used a different or unrecorded model. Upload the photo again for a new analysis; its historical output is preserved.")

    pred      = analysis.prediction
    file_path = analysis.uploaded_file.file_path

    tensor        = preprocess_image(file_path)
    model         = get_image_model()
    class_mapping = get_class_mapping()
    device        = get_device()

    pred_class_idx = next(
        (k for k, v in class_mapping.items() if v == pred.prediction_class), 0
    )

    gc_result = generate_gradcam(
        model=model,
        image_tensor=tensor,
        class_idx=pred_class_idx,
        device=device,
        original_image_path=file_path,
    )

    if gc_result["success"]:
        pred.gradcam_path = gc_result["overlay_path"]
        if analysis.recommendation:
            saved = dict(analysis.recommendation.recommendation_json or {})
            metadata = dict(saved.get("analysis_metadata", {}))
            metadata["model"] = get_model_info()
            metadata["explainability"] = {
                "model_input_url": gc_result.get("model_input_url"),
                "gradcam_version": gc_result.get("version"),
            }
            saved["analysis_metadata"] = metadata
            analysis.recommendation.recommendation_json = saved
        await db.flush()

    return {
        "analysis_id":      analysis_id,
        "success":          gc_result["success"],
        "gradcam_image_url": gc_result.get("overlay_url"),
        "heatmap_url":      gc_result.get("heatmap_url"),
        "model_input_url": gc_result.get("model_input_url"),
        "gradcam_version": gc_result.get("version"),
        "error":            gc_result.get("error"),
    }
