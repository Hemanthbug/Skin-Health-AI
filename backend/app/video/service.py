"""
Video Prediction Service
========================
Orchestrates the full video analysis pipeline:

  1.  Validate and save uploaded video
  2.  Extract and filter frames (processor.py)
  3.  Run ConvNeXt on each frame
  4.  Aggregate to video-level prediction
  5.  Grad-CAM on top-3 frames
  6.  Disease KB enrichment
  7.  Medical recommendation
  8.  SHAP explanation
  9.  Persist all records to DB
  10. Return VideoPredictionResponse
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.ml.model_loader import get_class_mapping, get_device, get_image_model, get_model_info
from app.prediction.models import (
    AnalysisRecord, PredictionResult, RecommendationRecord, UploadedFile,
)
from app.prediction.schemas import (
    DiseaseContextOut, ExplainabilityOut, PredictionOut,
    RecommendationOut, SkinLayerInfo, TopPrediction,
    VideoFrameGradCam, VideoPredictionResponse,
)
from app.recommendation.disease_knowledge import get_disease_context
from app.recommendation.engine import build_recommendation
from app.utils.exceptions import ModelNotReadyException
from app.utils.file_utils import save_video_upload
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


async def run_video_prediction(
    file: UploadFile,
    user_id: int,
    db: AsyncSession,
    env_data: dict[str, Any] | None = None,
) -> VideoPredictionResponse:

    from app.ml.model_loader import is_model_loaded
    if not is_model_loaded():
        raise ModelNotReadyException()

    # ── 1. Save video ─────────────────────────────────────────────────────────
    stored_name, file_path = await save_video_upload(file)
    file_size = Path(file_path).stat().st_size

    db_file = UploadedFile(
        user_id           = user_id,
        file_type         = "video",
        original_filename = file.filename or "upload.mp4",
        stored_filename   = stored_name,
        file_path         = file_path,
        mime_type         = file.content_type,
        file_size         = file_size,
    )
    db.add(db_file)
    await db.flush()

    # ── 2–5. Video processing (frames → inference → aggregate → gradcam) ──────
    from app.video.processor import process_video

    model         = get_image_model()
    class_mapping = get_class_mapping()
    device        = get_device()

    video_result = process_video(
        video_path    = file_path,
        model         = model,
        class_mapping = class_mapping,
        device        = device,
    )

    predicted_class = video_result.predicted_class
    confidence      = video_result.confidence
    top3            = video_result.top_3_predictions
    from app.recommendation.safety import melanoma_safety_alert
    safety_alert    = melanoma_safety_alert(video_result.class_scores or top3)

    pred_class_idx = next(
        (k for k, v in class_mapping.items() if v == predicted_class), 0
    )
    n_classes = len(class_mapping)

    logger.info(
        "Video prediction: user=%d class=%r conf=%.3f frames=%d",
        user_id, predicted_class, confidence, video_result.n_frames_analysed,
    )

    # ── 6. Disease KB ─────────────────────────────────────────────────────────
    kb_record = get_disease_context(predicted_class) or {}

    skin_layer = SkinLayerInfo(
        primary_layer = kb_record.get("primary_layer", "Epidermis"),
        epi   = kb_record.get("epi",   1),
        der   = kb_record.get("der",   0),
        sub   = kb_record.get("sub",   0),
        depth = kb_record.get("depth", 1),
    )
    disease_ctx = DiseaseContextOut(
        group                = kb_record.get("group", "Skin condition"),
        ml_visual_features   = kb_record.get("ml_visual_features", []),
        cause_features       = kb_record.get("cause_features", []),
        environment_features = kb_record.get("environment_features", []),
        treatment_category   = kb_record.get("treatment_category", []),
        risk                 = "uncertain",
    )

    # ── 7. Recommendation ─────────────────────────────────────────────────────
    rec_dict = build_recommendation(
        predicted_class = predicted_class,
        confidence      = confidence,
        disease_context = kb_record,
        env             = env_data,
    )

    # ── 8. SHAP ───────────────────────────────────────────────────────────────
    shap_plot_url  = None
    shap_saved_path = None
    top_shap_factors = []
    try:
        from app.explainability.shap_explainer import generate_shap_explanation
        shap_result = generate_shap_explanation(
            env=env_data, kb_record=kb_record,
            predicted_class_idx=pred_class_idx, n_classes=n_classes,
        )
        if shap_result["success"]:
            top_shap_factors = shap_result["top_shap_factors"]
            shap_plot_url    = shap_result["bar_chart_url"]
            shap_saved_path  = shap_result["bar_chart_path"]
    except Exception as exc:
        logger.warning("SHAP skipped: %s", exc)

    # Build Grad-CAM frame list for response
    gc_frames = [
        VideoFrameGradCam(
            frame_url       = gc.get("frame_url"),
            overlay_url     = gc.get("overlay_url"),
            timestamp_sec   = gc.get("timestamp_sec", 0.0),
            predicted_class = gc.get("predicted_class", predicted_class),
            confidence      = gc.get("confidence", confidence),
        )
        for gc in video_result.gradcam_frames
    ]

    # First overlay URL for DB storage
    gradcam_saved_path = (
        video_result.gradcam_frames[0].get("overlay_url")
        if video_result.gradcam_frames else None
    )

    explainability = ExplainabilityOut(
        gradcam_image_url = gradcam_saved_path,
        shap_plot_url     = shap_plot_url,
        top_shap_factors  = top_shap_factors,
        model_input_url = video_result.gradcam_frames[0].get("model_input_url") if video_result.gradcam_frames else None,
        gradcam_version = video_result.gradcam_frames[0].get("gradcam_version") if video_result.gradcam_frames else None,
    )

    # ── 9. Persist ────────────────────────────────────────────────────────────
    db_analysis = AnalysisRecord(
        user_id          = user_id,
        uploaded_file_id = db_file.id,
        input_type       = "video",
        status           = "completed",
    )
    db.add(db_analysis)
    await db.flush()

    db_prediction = PredictionResult(
        analysis_id          = db_analysis.id,
        prediction_class     = predicted_class,
        confidence           = confidence,
        top_3_predictions    = top3,
        primary_layer        = skin_layer.primary_layer,
        epi                  = bool(skin_layer.epi),
        der                  = bool(skin_layer.der),
        sub                  = bool(skin_layer.sub),
        depth                = skin_layer.depth,
        disease_group        = disease_ctx.group,
        risk_level           = disease_ctx.risk,
        ml_visual_features   = disease_ctx.ml_visual_features,
        cause_features       = disease_ctx.cause_features,
        environment_features = disease_ctx.environment_features,
        treatment_category   = disease_ctx.treatment_category,
        gradcam_path         = gradcam_saved_path,
        shap_path            = shap_saved_path,
    )
    db.add(db_prediction)

    rec_dict["analysis_metadata"] = {
        "model": get_model_info(), "explainability": explainability.model_dump(),
        "safety_alert": safety_alert,
        "video": {"n_frames_total": video_result.n_frames_total,
                  "n_frames_analysed": video_result.n_frames_analysed,
                  "gradcam_frames": [frame.model_dump() for frame in gc_frames]},
    }
    db_rec = RecommendationRecord(
        analysis_id         = db_analysis.id,
        summary             = rec_dict["summary"],
        possible_triggers   = rec_dict["possible_triggers"],
        care_steps          = rec_dict["care_steps"],
        urgent_warning      = rec_dict["urgent_warning"],
        disclaimer          = rec_dict["disclaimer"],
        recommendation_json = rec_dict,
    )
    db.add(db_rec)
    await db.flush()

    logger.info("Video analysis persisted: id=%d", db_analysis.id)

    # ── 10. Return response ───────────────────────────────────────────────────
    return VideoPredictionResponse(
        analysis_id       = db_analysis.id,
        input_type        = "video",
        status            = "completed",
        safety_alert      = safety_alert,
        prediction        = PredictionOut(
            predicted_class   = predicted_class,
            confidence        = confidence,
            top_3_predictions = [TopPrediction(**p) for p in top3],
        ),
        skin_layer        = skin_layer,
        disease_context   = disease_ctx,
        explainability    = explainability,
        recommendation    = RecommendationOut(**rec_dict),
        model_info = get_model_info(),
        n_frames_total    = video_result.n_frames_total,
        n_frames_analysed = video_result.n_frames_analysed,
        gradcam_frames    = gc_frames,
        created_at        = db_analysis.created_at or datetime.now(timezone.utc),
    )
