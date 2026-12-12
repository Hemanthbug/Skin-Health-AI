"""Melanoma safety rule.

The classifier misses most clinical melanoma photos: on the DDI clinical set the
active model put 0 of 21 melanomas first, and the best score-based rule below still
flags only 2 of 21. So this rule has two parts:

1. A model trigger. It fires if the melanoma/moles class is ranked in the top 3, or
   if its score is at least ``SCORE_THRESHOLD``. These settings were picked on the
   Dermnet validation split, where they flag 4 of 5 melanoma-class images and 4 of
   450 other images. On DDI they flag 2/21 melanomas, 6/141 moles and 11/494 other
   conditions.
2. Warning signs the person checks themselves. These are always returned, so a
   missed melanoma still leads to "see a doctor" when the person reports
   a sign the model cannot see (change over time, bleeding, a new spot).

A missing alert never means a spot is harmless.
"""
from __future__ import annotations

RULE_VERSION = "melanoma-check-v1"
MELANOMA_CLASS = "Melanoma Skin Cancer Nevi and Moles"
SCORE_THRESHOLD = 0.10
TOP_RANKS = 3
SOURCE = "https://www.aad.org/public/diseases/skin-cancer/find/at-risk/abcdes"

WARNING_SIGNS = [
    {"key": "new", "label": "It is a new spot, mole or growth (especially after age 30)"},
    {"key": "evolving", "label": "It is changing in size, shape or color"},
    {"key": "asymmetry", "label": "One half does not match the other half"},
    {"key": "border", "label": "The edge is irregular, ragged or blurred"},
    {"key": "color", "label": "It has several colors (brown, black, tan, red, white or blue)"},
    {"key": "diameter", "label": "It is larger than a pencil eraser (about 6 mm)"},
    {"key": "symptoms", "label": "It itches, bleeds, crusts or will not heal"},
    {"key": "different", "label": "It looks different from your other moles"},
    {"key": "hidden", "label": "It is a dark streak under a nail, or a dark spot on a palm, sole or inside the mouth"},
]


def _ranked(scores: list[dict]) -> list[dict]:
    return sorted(scores, key=lambda s: s.get("confidence", 0.0), reverse=True)


def melanoma_safety_alert(scores: list[dict] | None) -> dict:
    """Build the safety alert from class scores: ``[{class_name, confidence}, ...]``.

    Pass the full score list when available. Legacy records hold only the top 3,
    which still covers the rank part of the rule.
    """
    ranked = _ranked(scores or [])
    rank = next((i for i, s in enumerate(ranked) if s.get("class_name") == MELANOMA_CLASS), None)
    score = float(ranked[rank]["confidence"]) if rank is not None else None
    reasons = []
    if rank is not None and rank < TOP_RANKS:
        reasons.append(f"Melanoma, moles and nevi is ranked #{rank + 1} of the model's possible conditions.")
    if score is not None and score >= SCORE_THRESHOLD:
        reasons.append(f"Its model score ({score:.0%}) is above the {SCORE_THRESHOLD:.0%} safety level.")
    triggered = bool(reasons)
    return {
        "rule_version": RULE_VERSION,
        "triggered": triggered,
        "melanoma_score": round(score, 4) if score is not None else None,
        "reasons": reasons,
        "title": "Have this spot checked for skin cancer" if triggered else "Checking a mole or dark spot?",
        "message": (
            "The model found a possible match with melanoma or moles. Melanoma is a serious skin cancer "
            "that is very treatable when found early. Please book a visit with a dermatologist or doctor "
            "soon, and show them this spot. Do not treat it yourself."
            if triggered else
            "The model did not flag melanoma, but it misses most melanomas in ordinary photos. "
            "If any sign below is true for your spot, see a dermatologist or doctor even if the "
            "results above look harmless."
        ),
        "next_step": "Book a visit with a dermatologist or doctor and show them this spot. Do not use a medicine on it until it has been checked.",
        "model_limit": "This app misses many melanomas, particularly in ordinary phone photos. No alert does not mean a spot is safe.",
        "warning_signs": WARNING_SIGNS,
        "source": SOURCE,
    }
