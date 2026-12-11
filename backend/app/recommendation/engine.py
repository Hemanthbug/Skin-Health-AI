"""
Medical Recommendation Engine
==============================
Combines prediction, disease KB, and environmental data (Phase 6+)
to produce safe, medically-responsible recommendations.

Safe language rules:
  - NEVER say "You have X" or "You are diagnosed with X"
  - Never derive clinical urgency from unvalidated class scores
  - ALWAYS include the disclaimer
  - All current results require clinician review regardless of confidence
"""

from __future__ import annotations

from app.recommendation.disease_knowledge import get_disease_context
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ── Fixed disclaimer (never changes) ─────────────────────────────────────────

DISCLAIMER = (
    "This AI result is for educational and informational support only and is "
    "NOT a medical diagnosis. The analysis is based on visual pattern recognition "
    "and does not account for your full medical history, symptoms, or clinical "
    "examination. Please consult a licensed dermatologist or qualified healthcare "
    "professional for proper diagnosis and treatment."
)

# ── Urgent warning signs (always shown) ──────────────────────────────────────

URGENT_WARNINGS = [
    "Rapid spreading of the lesion or rash",
    "Severe pain, burning, or tenderness",
    "Fever or systemic symptoms (chills, fatigue)",
    "Bleeding or discharge from the lesion",
    "Presence of pus or signs of infection",
    "Dark, irregular mole with fast-changing appearance",
    "Sudden extensive swelling of skin or face",
    "Difficulty breathing, swallowing, or signs of anaphylaxis",
    "Signs of severe allergic reaction",
]

# ── Environmental trigger logic ───────────────────────────────────────────────
# Populated further in Phase 6; kept here as the single source of truth.

ENV_TRIGGER_RULES: dict[str, list[str]] = {
    "high_uv": [
        "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
        "Melanoma Skin Cancer Nevi and Moles",
        "Light Diseases and Disorders of Pigmentation",
        "Lupus and other Connective Tissue diseases",
    ],
    "high_aqi": [
        "Acne and Rosacea Photos",
        "Eczema Photos",
        "Atopic Dermatitis Photos",
        "Psoriasis pictures Lichen Planus and related diseases",
    ],
    "high_humidity": [
        "Tinea Ringworm Candidiasis and other Fungal Infections",
        "Cellulitis Impetigo and other Bacterial Infections",
        "Urticaria Hives",
    ],
    "low_humidity": [
        "Eczema Photos",
        "Atopic Dermatitis Photos",
        "Psoriasis pictures Lichen Planus and related diseases",
    ],
    "high_pm": [
        "Acne and Rosacea Photos",
        "Eczema Photos",
        "Atopic Dermatitis Photos",
    ],
    "high_temp": [
        "Tinea Ringworm Candidiasis and other Fungal Infections",
        "Urticaria Hives",
        "Acne and Rosacea Photos",
    ],
}


def _env_advice(predicted_class: str, env: dict | None) -> list[str]:
    """Generate environment-specific care advice based on current conditions."""
    if not env:
        return []

    advice = []
    uv    = env.get("uv_index", 0) or 0
    aqi   = env.get("aqi", 0) or 0
    hum   = env.get("humidity", 50) or 50
    temp  = env.get("temperature", 25) or 25
    pm25  = env.get("pm25", 0) or 0

    if uv > 6:
        advice.append(f"Current UV index is {uv:.1f} (high) — apply broad-spectrum SPF 30+ sunscreen and seek shade between 10am–4pm")
    if aqi > 100:
        advice.append(f"Air quality index is {aqi:.0f} (unhealthy) — limit outdoor exposure and consider a protective face mask")
    if hum < 35:
        advice.append(f"Humidity is low ({hum:.0f}%) — use a fragrance-free moisturiser immediately after bathing to lock in moisture")
    if hum > 75:
        advice.append(f"Humidity is high ({hum:.0f}%) — keep skin dry, change out of damp clothing promptly, and avoid occlusive fabrics")
    if temp > 33:
        advice.append(f"Temperature is {temp:.1f}°C (high) — stay cool, avoid excessive sweating, and wear breathable fabrics")
    if pm25 > 25:
        advice.append(f"PM2.5 particulate level is elevated ({pm25:.0f} µg/m³) — cleanse face gently after outdoor exposure")

    return advice


def build_recommendation(
    predicted_class: str,
    confidence: float,
    disease_context: dict | None = None,
    env: dict | None = None,
) -> dict:
    """
    Build a complete, safe recommendation dict.

    Args:
        predicted_class : dataset class name from ConvNeXt
        confidence      : model confidence (0–1)
        disease_context : DiseaseRecord from KB (may be None)
        env             : environment dict from Phase 6 (may be None for now)

    Returns dict matching RecommendationOut schema.
    """
    # All deployed models currently lack clinical triage validation. A 60% score
    # cutoff is not a validated medical decision threshold; neither is a KB risk.
    from app.recommendation.guidance import review_guidance
    guidance = review_guidance()
    return {
        "risk": "uncertain",
        "summary": guidance["summary"],
        "possible_triggers": [],
        "care_steps": [guidance["next_step"], "Save your observations and discuss any changes with your clinician."],
        "urgent_warning": [guidance["emergency_advice"], guidance["prompt_advice"]],
        "disclaimer": DISCLAIMER,
    }
