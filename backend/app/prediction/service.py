"""
Prediction Service — Full Pipeline
====================================
Steps:
  1.  Save uploaded image
  2.  Preprocess (224×224, ImageNet norm)
  3.  ConvNeXt-Tiny inference → class, confidence, top-3, embedding
  4.  Disease KB enrichment
  5.  Auto-fetch latest env data (from DB) if not provided
  6.  Medical recommendation
  7.  Grad-CAM  ← fixed target layer
  8.  SHAP      ← always runs (uses fallback env if none)
  9.  Persist all records
  10. Return full response
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.ml.image_model import predict_image
from app.ml.model_loader import get_class_mapping, get_device, get_image_model, get_model_info
from app.prediction.models import (
    AnalysisRecord, PredictionResult, RecommendationRecord, UploadedFile,
)
from app.prediction.schemas import (
    DiseaseContextOut, ExplainabilityOut, ImagePredictionResponse,
    PredictionOut, RecommendationOut, SkinLayerInfo, TopPrediction,
)
from app.recommendation.disease_knowledge import get_disease_context
from app.recommendation.engine import build_recommendation
from app.utils.exceptions import ModelNotReadyException
from app.utils.file_utils import save_image_upload
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


def preprocess_image(image_path: str) -> torch.Tensor:
    from app.ml.model_loader import get_inference_transform
    transform = get_inference_transform()
    with Image.open(image_path) as source:
        img = ImageOps.exif_transpose(source).convert("RGB")
    return transform(img).unsqueeze(0)


async def run_image_prediction(
    file: UploadFile,
    user_id: int,
    db: AsyncSession,
    env_data: dict[str, Any] | None = None,
) -> ImagePredictionResponse:

    from app.ml.model_loader import is_model_loaded
    if not is_model_loaded():
        raise ModelNotReadyException()

    # ── 1. Save ───────────────────────────────────────────────────
    stored_name, file_path = await save_image_upload(file)
    file_size = Path(file_path).stat().st_size

    db_file = UploadedFile(
        user_id=user_id, file_type="image",
        original_filename=file.filename or "upload.jpg",
        stored_filename=stored_name, file_path=file_path,
        mime_type=file.content_type, file_size=file_size,
    )
    db.add(db_file)
    await db.flush()

    # ── 2. Preprocess ─────────────────────────────────────────────
    tensor = preprocess_image(file_path)

    # ── 3. Inference ──────────────────────────────────────────────
    model         = get_image_model()
    class_mapping = get_class_mapping()
    device        = get_device()

    result          = predict_image(model, tensor, class_mapping, device, top_k=3)
    predicted_class = result["predicted_class"]
    confidence      = result["confidence"]
    top3            = result["top_k_predictions"]
    from app.recommendation.safety import melanoma_safety_alert
    safety_alert    = melanoma_safety_alert(result["class_scores"])
    from app.ml.confidence_policy import assess
    from app.ml.model_loader import get_confidence_policy
    certainty       = assess(confidence, get_confidence_policy(), "image")
    pred_class_idx  = next((k for k, v in class_mapping.items() if v == predicted_class), 0)
    n_classes       = len(class_mapping)

    logger.info("Prediction: user=%d class=%r conf=%.3f", user_id, predicted_class, confidence)

    # ── 4. Disease KB ─────────────────────────────────────────────
    kb_record = get_disease_context(predicted_class) or {}
    skin_layer = SkinLayerInfo(
        primary_layer = kb_record.get("primary_layer", "Epidermis"),
        epi=kb_record.get("epi", 1), der=kb_record.get("der", 0),
        sub=kb_record.get("sub", 0), depth=kb_record.get("depth", 1),
    )
    disease_ctx = DiseaseContextOut(
        group                = kb_record.get("group", "Skin condition"),
        ml_visual_features   = kb_record.get("ml_visual_features", []),
        cause_features       = kb_record.get("cause_features", []),
        environment_features = kb_record.get("environment_features", []),
        treatment_category   = kb_record.get("treatment_category", []),
        risk                 = "uncertain",
    )

    # Environmental records currently have no owner. Never use another user's
    # last location; only explicitly supplied context may inform recommendations.

    # ── 6. Recommendation ─────────────────────────────────────────
    rec_dict = build_recommendation(
        predicted_class=predicted_class,
        confidence=confidence,
        disease_context=kb_record,
        env=env_data,
    )

    # ── 7. Grad-CAM ───────────────────────────────────────────────
    gc = {}
    gradcam_overlay_url = None
    gradcam_saved_path  = None
    try:
        from app.explainability.gradcam import generate_gradcam
        gc = generate_gradcam(model, tensor, pred_class_idx, device, file_path)
        if gc["success"]:
            gradcam_overlay_url = gc["overlay_url"]
            gradcam_saved_path  = gc["overlay_path"]
            logger.info("Grad-CAM OK: spatial=%s", gc.get("spatial_size"))
        else:
            logger.warning("Grad-CAM failed: %s", gc.get("error"))
    except Exception as exc:
        logger.warning("Grad-CAM skipped: %s", exc)

    # ── 8. SHAP ───────────────────────────────────────────────────
    # Always runs — env_data may be None but the explainer handles that
    shap_plot_url    = None
    shap_saved_path  = None
    top_shap_factors = []
    try:
        from app.explainability.shap_explainer import generate_shap_explanation
        shap_result = generate_shap_explanation(
            env=env_data,
            kb_record=kb_record,
            predicted_class_idx=pred_class_idx,
            n_classes=n_classes,
        )
        if shap_result["success"]:
            top_shap_factors = shap_result["top_shap_factors"]
            shap_plot_url    = shap_result["bar_chart_url"]
            shap_saved_path  = shap_result["bar_chart_path"]
            logger.info("SHAP OK: top_factor=%s", top_shap_factors[0]["feature"] if top_shap_factors else "—")
        else:
            logger.warning("SHAP failed: %s", shap_result.get("error"))
    except Exception as exc:
        logger.warning("SHAP skipped: %s", exc)

    explainability = ExplainabilityOut(
        gradcam_image_url=gradcam_overlay_url,
        shap_plot_url=shap_plot_url,
        top_shap_factors=top_shap_factors,
        model_input_url=gc.get("model_input_url"),
        gradcam_version=gc.get("version"),
    )

    # ── 9. Persist ────────────────────────────────────────────────
    db_analysis = AnalysisRecord(
        user_id=user_id, uploaded_file_id=db_file.id,
        input_type="image", status="completed",
    )
    db.add(db_analysis)
    await db.flush()

    db_prediction = PredictionResult(
        analysis_id=db_analysis.id,
        prediction_class=predicted_class, confidence=confidence,
        top_3_predictions=top3,
        primary_layer=skin_layer.primary_layer,
        epi=bool(skin_layer.epi), der=bool(skin_layer.der),
        sub=bool(skin_layer.sub), depth=skin_layer.depth,
        disease_group=disease_ctx.group, risk_level=disease_ctx.risk,
        ml_visual_features=disease_ctx.ml_visual_features,
        cause_features=disease_ctx.cause_features,
        environment_features=disease_ctx.environment_features,
        treatment_category=disease_ctx.treatment_category,
        gradcam_path=gradcam_saved_path, shap_path=shap_saved_path,
    )
    db.add(db_prediction)

    rec_dict["analysis_metadata"] = {
        "explainability": explainability.model_dump(),
        "model": get_model_info(),
        "safety_alert": safety_alert,
        "certainty": certainty,
    }
    db_rec = RecommendationRecord(
        analysis_id=db_analysis.id,
        summary=rec_dict["summary"],
        possible_triggers=rec_dict["possible_triggers"],
        care_steps=rec_dict["care_steps"],
        urgent_warning=rec_dict["urgent_warning"],
        disclaimer=rec_dict["disclaimer"],
        recommendation_json=rec_dict,
    )
    db.add(db_rec)
    await db.flush()

    logger.info("Analysis persisted: id=%d gradcam=%s shap=%s",
                db_analysis.id,
                "✓" if gradcam_saved_path else "✗",
                "✓" if shap_saved_path else "✗")

    # ── 10. Return ────────────────────────────────────────────────
    return ImagePredictionResponse(
        analysis_id=db_analysis.id, input_type="image", status="completed",
        safety_alert=safety_alert,
        prediction=PredictionOut(
            predicted_class=predicted_class, confidence=confidence,
            top_3_predictions=[TopPrediction(**p) for p in top3],
            certainty=certainty,
        ),
        skin_layer=skin_layer,
        disease_context=disease_ctx,
        explainability=explainability,
        recommendation=RecommendationOut(**rec_dict),
        model_info=get_model_info(),
        created_at=db_analysis.created_at or datetime.now(timezone.utc),
    )
