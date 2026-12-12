from __future__ import annotations

from datetime import datetime
from typing import Literal
from app.recommendation.guidance import review_guidance

from pydantic import BaseModel, Field


# ── Sub-schemas ───────────────────────────────────────────────────────────────

class TriageOut(BaseModel):
    policy_version: Literal["review-only-v1"]
    status: Literal["review_required"]
    title: str
    label: str
    summary: str
    next_step: str
    model_validated: Literal[False]
    emergency_advice: str
    prompt_advice: str
    symptom_note: str
    guidance_source: str


def default_triage() -> TriageOut:
    return TriageOut(**review_guidance())


class WarningSign(BaseModel):
    key: str
    label: str


class SafetyAlertOut(BaseModel):
    rule_version: str
    triggered: bool
    melanoma_score: float | None = None
    reasons: list[str] = Field(default_factory=list)
    title: str
    message: str
    next_step: str
    model_limit: str
    warning_signs: list[WarningSign]
    source: str


def default_safety_alert() -> SafetyAlertOut:
    from app.recommendation.safety import melanoma_safety_alert
    return SafetyAlertOut(**melanoma_safety_alert([]))


class TopPrediction(BaseModel):
    class_name: str
    confidence: float


class SkinLayerInfo(BaseModel):
    primary_layer: str
    epi: int
    der: int
    sub: int
    depth: int


class DiseaseContextOut(BaseModel):
    group: str
    ml_visual_features: list[str]
    cause_features: list[str]
    environment_features: list[str]
    treatment_category: list[str]
    risk: str


class CertaintyOut(BaseModel):
    status: Literal["confident", "not_sure", "uncalibrated"]
    title: str
    message: str
    threshold: float | None = None
    tested_accuracy: float | None = None


def default_certainty() -> CertaintyOut:
    from app.ml.confidence_policy import assess
    return CertaintyOut(**assess(0.0, None))


class PredictionOut(BaseModel):
    predicted_class: str
    confidence: float
    top_3_predictions: list[TopPrediction]
    certainty: CertaintyOut = Field(default_factory=default_certainty)


class ExplainabilityOut(BaseModel):
    model_input_url: str | None = None
    gradcam_version: str | None = None
    explanation_note: str = "Grad-CAM shows class activation, not a lesion boundary. Environmental SHAP is unavailable for this image-only model."
    gradcam_image_url: str | None = None
    shap_plot_url: str | None = None
    top_shap_factors: list[dict] = Field(default_factory=list)


class RecommendationOut(BaseModel):
    risk: str
    summary: str
    possible_triggers: list[str]
    care_steps: list[str]
    urgent_warning: list[str]
    disclaimer: str


# ── Video frame result ────────────────────────────────────────────────────────

class VideoFrameGradCam(BaseModel):
    frame_url:       str | None = None
    overlay_url:     str | None = None
    timestamp_sec:   float
    predicted_class: str
    confidence:      float


# ── Main prediction response ──────────────────────────────────────────────────

class ImagePredictionResponse(BaseModel):
    triage: TriageOut = Field(default_factory=default_triage)
    safety_alert: SafetyAlertOut = Field(default_factory=default_safety_alert)
    analysis_id: int
    n_frames_total: int | None = None
    n_frames_analysed: int | None = None
    gradcam_frames: list[VideoFrameGradCam] = Field(default_factory=list)
    input_type: str = "image"
    status: str = "completed"

    prediction: PredictionOut
    skin_layer: SkinLayerInfo
    disease_context: DiseaseContextOut
    explainability: ExplainabilityOut
    recommendation: RecommendationOut

    journal: dict = Field(default_factory=dict)
    model_info: dict = Field(default_factory=dict)
    created_at: datetime

    model_config = {"from_attributes": True}


class VideoPredictionResponse(BaseModel):
    triage: TriageOut = Field(default_factory=default_triage)
    safety_alert: SafetyAlertOut = Field(default_factory=default_safety_alert)
    analysis_id:      int
    input_type:       str = "video"
    status:           str = "completed"

    prediction:       PredictionOut
    skin_layer:       SkinLayerInfo
    disease_context:  DiseaseContextOut
    explainability:   ExplainabilityOut
    recommendation:   RecommendationOut

    # Video-specific
    n_frames_total:   int
    n_frames_analysed: int
    gradcam_frames:   list[VideoFrameGradCam] = Field(default_factory=list)

    journal: dict = Field(default_factory=dict)
    model_info: dict = Field(default_factory=dict)
    created_at: datetime

    model_config = {"from_attributes": True}


# ── History list item ─────────────────────────────────────────────────────────

class AnalysisHistoryItem(BaseModel):
    triage: TriageOut = Field(default_factory=default_triage)
    safety_alert: SafetyAlertOut = Field(default_factory=default_safety_alert)
    analysis_id: int
    input_type: str
    status: str
    predicted_class: str | None
    confidence: float | None
    risk_level: str | None
    journal: dict = Field(default_factory=dict)
    model_info: dict = Field(default_factory=dict)
    created_at: datetime

    model_config = {"from_attributes": True}


class AnalysisHistoryResponse(BaseModel):
    total: int
    items: list[AnalysisHistoryItem]
