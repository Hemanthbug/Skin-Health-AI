"""
Disease Knowledge Base
======================
Loads skin_disease_features.xlsx, normalises every row into a structured
DiseaseRecord dict, and exposes fast lookup by dataset class name.

If the Excel file is missing (e.g. during development before the dataset
is placed), a built-in fallback covers all 20 classes so the rest of the
application still runs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app.utils.logger import get_logger

logger = get_logger(__name__)

# ── Types ─────────────────────────────────────────────────────────────────────

DiseaseRecord = dict[str, Any]
# Shape:
# {
#   "class_name": str,          # exact dataset folder name
#   "primary_layer": str,
#   "epi": int,                 # 0 or 1
#   "der": int,
#   "sub": int,
#   "group": str,
#   "depth": int,
#   "ml_visual_features": list[str],
#   "cause_features": list[str],
#   "environment_features": list[str],
#   "treatment_category": list[str],
#   "risk": str,                # "low" | "medium" | "high"
# }

# ── Dataset class names (the 20 folder names) ─────────────────────────────────

ALL_CLASSES: list[str] = [
    "Acne and Rosacea Photos",
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
    "Atopic Dermatitis Photos",
    "Bullous Disease Photos",
    "Cellulitis Impetigo and other Bacterial Infections",
    "Eczema Photos",
    "Exanthems and Drug Eruptions",
    "Herpes HPV and other STDs Photos",
    "Light Diseases and Disorders of Pigmentation",
    "Lupus and other Connective Tissue diseases",
    "Melanoma Skin Cancer Nevi and Moles",
    "Poison Ivy Photos and other Contact Dermatitis",
    "Psoriasis pictures Lichen Planus and related diseases",
    "Seborrheic Keratoses and other Benign Tumors",
    "Systemic Disease",
    "Tinea Ringworm Candidiasis and other Fungal Infections",
    "Urticaria Hives",
    "Vascular Tumors",
    "Vasculitis Photos",
    "Warts Molluscum and other Viral Infections",
]

# ── Column name normaliser ────────────────────────────────────────────────────

def _norm_col(raw: str) -> str:
    """Lower-snake-case a raw Excel column header."""
    return re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")


def _split_list(value: Any) -> list[str]:
    """Split a comma/semicolon-separated cell value into a clean list."""
    if not value or (isinstance(value, float)):
        return []
    items = re.split(r"[;,]+", str(value))
    return [i.strip() for i in items if i.strip()]


def _to_int_flag(value: Any) -> int:
    """Convert 0/1/True/False/yes/no cell to 0 or 1."""
    if isinstance(value, (int, float)):
        return 1 if int(value) >= 1 else 0
    s = str(value).strip().lower()
    return 1 if s in {"1", "true", "yes", "y"} else 0


def _to_risk(value: Any) -> str:
    s = str(value).strip().lower()
    if s in {"high", "h", "critical"}:
        return "high"
    if s in {"medium", "med", "m", "moderate"}:
        return "medium"
    if s in {"low", "l"}:
        return "low"
    return "medium"


# ── Excel → DiseaseRecord converter ──────────────────────────────────────────

_COL_ALIASES: dict[str, str] = {
    # normalised excel col → our field name
    "dataset_class":           "class_name",
    "class":                   "class_name",
    "primary_layer":           "primary_layer",
    "epi":                     "epi",
    "der":                     "der",
    "sub":                     "sub",
    "group":                   "group",
    "depth":                   "depth",
    "ml_visual_features":      "ml_visual_features",
    "ml_visual_feature":       "ml_visual_features",
    "cause_features":          "cause_features",
    "cause_feature":           "cause_features",
    "environment_features":    "environment_features",
    "environment_feature":     "environment_features",
    "treatment_category":      "treatment_category",
    "treatment_categories":    "treatment_category",
    "risk":                    "risk",
}


def _row_to_record(row: dict[str, Any], col_map: dict[str, str]) -> DiseaseRecord | None:
    """
    Convert a pandas-row dict (normalised keys) into a DiseaseRecord.
    Returns None if class_name cannot be determined.
    """
    r: dict[str, Any] = {}

    for norm_col, field in col_map.items():
        if norm_col not in row:
            continue
        val = row[norm_col]

        if field == "class_name":
            r["class_name"] = str(val).strip()
        elif field == "primary_layer":
            r["primary_layer"] = str(val).strip() if val else "Epidermis"
        elif field in {"epi", "der", "sub"}:
            r[field] = _to_int_flag(val)
        elif field == "depth":
            try:
                r["depth"] = int(val)
            except (TypeError, ValueError):
                r["depth"] = 1
        elif field == "group":
            r["group"] = str(val).strip() if val else "Other"
        elif field in {"ml_visual_features", "cause_features",
                       "environment_features", "treatment_category"}:
            r[field] = _split_list(val)
        elif field == "risk":
            r["risk"] = _to_risk(val)

    if "class_name" not in r or not r["class_name"]:
        return None

    # Fill defaults for any missing fields
    r.setdefault("primary_layer", "Epidermis")
    r.setdefault("epi", 1)
    r.setdefault("der", 0)
    r.setdefault("sub", 0)
    r.setdefault("group", "Other")
    r.setdefault("depth", 1)
    r.setdefault("ml_visual_features", [])
    r.setdefault("cause_features", [])
    r.setdefault("environment_features", [])
    r.setdefault("treatment_category", ["Dermatologist consultation"])
    r.setdefault("risk", "medium")
    return r


# ── Fuzzy class-name matcher ──────────────────────────────────────────────────

def _best_match(name: str, candidates: list[str]) -> str | None:
    """
    Find the best-matching dataset class name for a raw Excel value.
    Tries exact → case-insensitive → first-word prefix.
    """
    name_stripped = name.strip()

    # 1. Exact match
    if name_stripped in candidates:
        return name_stripped

    # 2. Case-insensitive
    lower = name_stripped.lower()
    for c in candidates:
        if c.lower() == lower:
            return c

    aliases = {
        "actinic carcinoma": "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
        "urticarial hives": "Urticaria Hives",
    }
    if aliases.get(lower) in candidates:
        return aliases[lower]

    # 3. Substring — Excel value contains the candidate or vice-versa
    for c in candidates:
        if c.lower() in lower or lower in c.lower():
            return c

    # 4. First three significant words
    words = re.sub(r"[^a-z0-9 ]", "", lower).split()[:3]
    for c in candidates:
        c_words = re.sub(r"[^a-z0-9 ]", "", c.lower()).split()[:3]
        if words == c_words:
            return c

    return None


# ── Fallback built-in knowledge base ─────────────────────────────────────────
# Used when the Excel file is absent.  Values are medically grounded defaults.

_FALLBACK: list[DiseaseRecord] = [
    {
        "class_name": "Acne and Rosacea Photos",
        "primary_layer": "Epidermis + Dermis",
        "epi": 1, "der": 1, "sub": 0, "group": "Inflammatory skin disease", "depth": 2,
        "ml_visual_features": ["pustules", "papules", "redness", "comedones"],
        "cause_features": ["excess sebum", "bacterial overgrowth", "hormonal changes", "clogged pores"],
        "environment_features": ["high humidity", "high temperature", "air pollution", "high AQI"],
        "treatment_category": ["topical retinoids", "benzoyl peroxide", "antibiotic cream", "dermatologist consultation"],
        "risk": "low",
    },
    {
        "class_name": "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
        "primary_layer": "Epidermis + Dermis",
        "epi": 1, "der": 1, "sub": 0, "group": "Malignant skin lesion", "depth": 2,
        "ml_visual_features": ["rough scaly patch", "irregular border", "pearly bump", "asymmetry", "colour variation"],
        "cause_features": ["UV radiation", "sun exposure", "immunosuppression", "fair skin", "aging"],
        "environment_features": ["high UV index", "prolonged sun exposure"],
        "treatment_category": ["urgent dermatologist referral", "biopsy", "surgical excision", "photodynamic therapy"],
        "risk": "high",
    },
    {
        "class_name": "Atopic Dermatitis Photos",
        "primary_layer": "Epidermis + Dermis",
        "epi": 1, "der": 1, "sub": 0, "group": "Inflammatory skin disease", "depth": 2,
        "ml_visual_features": ["redness", "dry patches", "scaling", "thickened skin", "lichenification"],
        "cause_features": ["skin barrier dysfunction", "irritants", "immune response", "allergens"],
        "environment_features": ["low humidity", "air pollution", "temperature change", "high AQI"],
        "treatment_category": ["moisturiser", "topical corticosteroids", "antihistamine", "dermatologist consultation"],
        "risk": "medium",
    },
    {
        "class_name": "Bullous Disease Photos",
        "primary_layer": "Epidermis + Dermis",
        "epi": 1, "der": 1, "sub": 0, "group": "Blistering skin disease", "depth": 2,
        "ml_visual_features": ["blisters", "fluid-filled lesions", "erosions", "crusting"],
        "cause_features": ["autoimmune response", "genetic predisposition", "drug reactions"],
        "environment_features": ["heat", "mechanical friction"],
        "treatment_category": ["immunosuppressants", "corticosteroids", "wound care", "urgent dermatologist referral"],
        "risk": "high",
    },
    {
        "class_name": "Cellulitis Impetigo and other Bacterial Infections",
        "primary_layer": "Dermis + Subcutaneous",
        "epi": 0, "der": 1, "sub": 1, "group": "Bacterial skin infection", "depth": 2,
        "ml_visual_features": ["redness", "swelling", "warmth", "honey-coloured crust", "spreading erythema"],
        "cause_features": ["bacterial entry via skin break", "Staphylococcus", "Streptococcus", "poor hygiene"],
        "environment_features": ["high humidity", "high temperature", "poor sanitation"],
        "treatment_category": ["oral antibiotics", "topical antibiotics", "wound cleaning", "medical consultation"],
        "risk": "high",
    },
    {
        "class_name": "Eczema Photos",
        "primary_layer": "Epidermis",
        "epi": 1, "der": 0, "sub": 0, "group": "Inflammatory skin disease", "depth": 1,
        "ml_visual_features": ["itchy patches", "redness", "dry skin", "scaling", "oozing"],
        "cause_features": ["allergens", "irritants", "stress", "dry skin", "immune dysregulation"],
        "environment_features": ["low humidity", "air pollution", "PM2.5", "cold weather"],
        "treatment_category": ["emollients", "topical corticosteroids", "antihistamine", "trigger avoidance"],
        "risk": "medium",
    },
    {
        "class_name": "Exanthems and Drug Eruptions",
        "primary_layer": "Epidermis + Dermis",
        "epi": 1, "der": 1, "sub": 0, "group": "Drug reaction / viral exanthem", "depth": 2,
        "ml_visual_features": ["widespread rash", "maculopapular lesions", "diffuse redness", "urticarial plaques"],
        "cause_features": ["drug allergy", "viral infection", "immune reaction"],
        "environment_features": ["UV exposure (can worsen photosensitive drug eruptions)"],
        "treatment_category": ["discontinue causative drug", "antihistamines", "corticosteroids", "urgent medical review"],
        "risk": "medium",
    },
    {
        "class_name": "Herpes HPV and other STDs Photos",
        "primary_layer": "Epidermis",
        "epi": 1, "der": 0, "sub": 0, "group": "Sexually transmitted infection", "depth": 1,
        "ml_visual_features": ["vesicles", "ulcers", "warts", "grouped blisters", "genital lesions"],
        "cause_features": ["viral transmission", "HSV-1/2", "HPV", "sexual contact"],
        "environment_features": ["immunosuppression increases severity"],
        "treatment_category": ["antiviral therapy", "vaccination (HPV)", "STI specialist referral"],
        "risk": "high",
    },
    {
        "class_name": "Light Diseases and Disorders of Pigmentation",
        "primary_layer": "Epidermis",
        "epi": 1, "der": 0, "sub": 0, "group": "Pigmentation disorder", "depth": 1,
        "ml_visual_features": ["hypopigmented patches", "hyperpigmented spots", "uneven skin tone", "vitiligo-like patches"],
        "cause_features": ["UV exposure", "melasma", "vitiligo", "post-inflammatory hyperpigmentation"],
        "environment_features": ["high UV index", "sun exposure"],
        "treatment_category": ["photoprotection", "topical depigmenting agents", "dermatologist consultation"],
        "risk": "low",
    },
    {
        "class_name": "Lupus and other Connective Tissue diseases",
        "primary_layer": "Epidermis + Dermis",
        "epi": 1, "der": 1, "sub": 0, "group": "Autoimmune connective tissue disease", "depth": 2,
        "ml_visual_features": ["butterfly rash", "discoid lesions", "photosensitivity", "redness over cheeks"],
        "cause_features": ["autoimmune", "genetic predisposition", "UV trigger", "hormonal factors"],
        "environment_features": ["high UV index", "sun exposure"],
        "treatment_category": ["antimalarials", "corticosteroids", "immunosuppressants", "rheumatologist referral"],
        "risk": "high",
    },
    {
        "class_name": "Melanoma Skin Cancer Nevi and Moles",
        "primary_layer": "Epidermis + Dermis",
        "epi": 1, "der": 1, "sub": 0, "group": "Malignant melanocytic lesion", "depth": 2,
        "ml_visual_features": ["asymmetry", "irregular border", "colour variation", "diameter >6mm", "evolving lesion"],
        "cause_features": ["UV radiation", "genetic mutation", "fair skin", "family history", "excessive sun exposure"],
        "environment_features": ["high UV index", "tanning bed use"],
        "treatment_category": ["urgent dermatologist referral", "dermoscopy", "excision biopsy", "oncology referral"],
        "risk": "high",
    },
    {
        "class_name": "Poison Ivy Photos and other Contact Dermatitis",
        "primary_layer": "Epidermis",
        "epi": 1, "der": 0, "sub": 0, "group": "Contact dermatitis", "depth": 1,
        "ml_visual_features": ["linear rash", "vesicles", "redness", "itching", "streaky pattern"],
        "cause_features": ["plant contact", "urushiol", "nickel", "chemicals", "allergen exposure"],
        "environment_features": ["outdoor exposure", "high humidity (increases absorption)"],
        "treatment_category": ["wash skin immediately", "topical corticosteroids", "oral antihistamines", "allergen avoidance"],
        "risk": "low",
    },
    {
        "class_name": "Psoriasis pictures Lichen Planus and related diseases",
        "primary_layer": "Epidermis + Dermis",
        "epi": 1, "der": 1, "sub": 0, "group": "Immune-mediated skin disease", "depth": 2,
        "ml_visual_features": ["silvery scales", "plaques", "well-defined borders", "purple polygonal papules", "nail changes"],
        "cause_features": ["immune dysregulation", "genetic predisposition", "stress", "infection trigger"],
        "environment_features": ["low humidity", "cold weather", "stress", "air pollution"],
        "treatment_category": ["topical corticosteroids", "vitamin D analogues", "phototherapy", "biologics (severe)", "dermatologist consultation"],
        "risk": "medium",
    },
    {
        "class_name": "Seborrheic Keratoses and other Benign Tumors",
        "primary_layer": "Epidermis",
        "epi": 1, "der": 0, "sub": 0, "group": "Benign skin tumor", "depth": 1,
        "ml_visual_features": ["stuck-on appearance", "waxy surface", "tan-brown color", "well-defined borders"],
        "cause_features": ["aging", "genetic predisposition", "sun exposure (minor role)"],
        "environment_features": ["UV exposure (may increase number)"],
        "treatment_category": ["observation", "cryotherapy if bothersome", "dermatologist review to confirm benign"],
        "risk": "low",
    },
    {
        "class_name": "Systemic Disease",
        "primary_layer": "Epidermis + Dermis + Subcutaneous",
        "epi": 1, "der": 1, "sub": 1, "group": "Systemic disease manifestation", "depth": 3,
        "ml_visual_features": ["varied skin changes", "diffuse rash", "systemic signs"],
        "cause_features": ["underlying systemic disease", "diabetes", "thyroid disorders", "renal disease"],
        "environment_features": ["stress", "extreme temperatures"],
        "treatment_category": ["treat underlying disease", "urgent medical consultation", "specialist referral"],
        "risk": "high",
    },
    {
        "class_name": "Tinea Ringworm Candidiasis and other Fungal Infections",
        "primary_layer": "Epidermis",
        "epi": 1, "der": 0, "sub": 0, "group": "Fungal skin infection", "depth": 1,
        "ml_visual_features": ["ring-shaped lesion", "scaling", "central clearing", "white patches", "itching"],
        "cause_features": ["dermatophyte infection", "Candida", "moisture", "occlusion", "immunosuppression"],
        "environment_features": ["high humidity", "high temperature", "sweating", "tight clothing"],
        "treatment_category": ["topical antifungals", "oral antifungals (severe)", "keep area dry", "hygiene improvement"],
        "risk": "low",
    },
    {
        "class_name": "Urticaria Hives",
        "primary_layer": "Dermis",
        "epi": 0, "der": 1, "sub": 0, "group": "Allergic skin reaction", "depth": 1,
        "ml_visual_features": ["wheals", "flare", "transient swelling", "pale centre", "erythematous border"],
        "cause_features": ["allergen trigger", "food allergy", "drug reaction", "physical stimulus", "idiopathic"],
        "environment_features": ["heat", "high temperature", "pressure", "stress"],
        "treatment_category": ["antihistamines", "identify and avoid trigger", "epinephrine (if anaphylaxis)", "allergist referral"],
        "risk": "medium",
    },
    {
        "class_name": "Vascular Tumors",
        "primary_layer": "Dermis",
        "epi": 0, "der": 1, "sub": 0, "group": "Vascular skin lesion", "depth": 1,
        "ml_visual_features": ["red-purple color", "lobulated surface", "blanching", "vascular pattern"],
        "cause_features": ["abnormal blood vessel growth", "congenital", "trauma", "GLUT1 positive"],
        "environment_features": ["trauma can enlarge", "sun exposure"],
        "treatment_category": ["observation", "laser therapy", "surgical excision if needed", "dermatologist evaluation"],
        "risk": "low",
    },
    {
        "class_name": "Vasculitis Photos",
        "primary_layer": "Dermis + Subcutaneous",
        "epi": 0, "der": 1, "sub": 1, "group": "Vascular inflammation", "depth": 2,
        "ml_visual_features": ["palpable purpura", "non-blanching lesions", "livedo reticularis", "ulceration"],
        "cause_features": ["immune complex deposition", "infection trigger", "drug-induced", "autoimmune"],
        "environment_features": ["cold weather (Raynaud's component)", "stress"],
        "treatment_category": ["corticosteroids", "immunosuppressants", "treat underlying cause", "rheumatologist referral"],
        "risk": "high",
    },
    {
        "class_name": "Warts Molluscum and other Viral Infections",
        "primary_layer": "Epidermis",
        "epi": 1, "der": 0, "sub": 0, "group": "Viral skin infection", "depth": 1,
        "ml_visual_features": ["rough surface", "papules", "umbilicated lesions", "cauliflower-like growth"],
        "cause_features": ["HPV", "Molluscipoxvirus", "direct contact", "immunosuppression"],
        "environment_features": ["public swimming pools", "shared surfaces", "moist environments"],
        "treatment_category": ["cryotherapy", "salicylic acid", "curettage", "observation (self-limiting)"],
        "risk": "low",
    },
]

# Build fast lookup from fallback list
_FALLBACK_KB: dict[str, DiseaseRecord] = {r["class_name"]: r for r in _FALLBACK}


# ── Public loader ─────────────────────────────────────────────────────────────

_KB: dict[str, DiseaseRecord] = {}
_loaded_from_excel: bool = False


def load_knowledge_base(excel_path: str | None = None) -> dict[str, DiseaseRecord]:
    """
    Load (or reload) the knowledge base.

    1. Tries to read `excel_path` (or the path from settings).
    2. If Excel is missing or unreadable, uses the built-in fallback.
    Returns the full KB dict and caches it in module-level _KB.
    """
    global _KB, _loaded_from_excel

    path = Path(excel_path) if excel_path else _resolve_default_path()

    if path.exists():
        try:
            kb = _load_from_excel(path)
            if kb:
                _KB = kb
                _loaded_from_excel = True
                logger.info("Knowledge base loaded from Excel: %d records", len(_KB))
                return _KB
            else:
                logger.warning("Excel produced 0 records — using fallback KB")
        except Exception as exc:
            logger.warning("Excel load failed (%s) — using fallback KB", exc)
    else:
        logger.info("Excel not found at %s — using built-in fallback KB", path)

    _KB = dict(_FALLBACK_KB)
    _loaded_from_excel = False
    return _KB


def _resolve_default_path() -> Path:
    from app.config import get_settings
    return Path(get_settings().disease_kb_path)


def _load_from_excel(path: Path) -> dict[str, DiseaseRecord]:
    """Parse Excel → dict[class_name, DiseaseRecord]."""
    import pandas as pd

    df = pd.read_excel(path, engine="openpyxl")
    df.columns = [_norm_col(str(c)) for c in df.columns]

    # Build col_map: normalised_col → our field name
    col_map: dict[str, str] = {}
    for col in df.columns:
        if col in _COL_ALIASES:
            col_map[col] = _COL_ALIASES[col]

    if "class_name" not in col_map.values():
        logger.warning("No class-name column found in Excel; columns=%s", list(df.columns))
        return {}

    kb: dict[str, DiseaseRecord] = {}
    for _, row in df.iterrows():
        rec = _row_to_record(dict(row), col_map)
        if rec is None:
            continue
        # Try to match class_name to our known 20 classes
        matched = _best_match(rec["class_name"], ALL_CLASSES)
        if matched:
            rec["class_name"] = matched
            kb[matched] = rec
        else:
            # Store under original name as fallback
            kb[rec["class_name"]] = rec
            logger.debug("No fuzzy match for Excel class: %r", rec["class_name"])

    # Merge with fallback so we always have all 20 classes
    for cls in ALL_CLASSES:
        if cls not in kb:
            logger.debug("Excel missing class %r — using fallback record", cls)
            kb[cls] = _FALLBACK_KB[cls]

    return kb


# ── Public accessors ──────────────────────────────────────────────────────────

def get_knowledge_base() -> dict[str, DiseaseRecord]:
    """Return cached KB, loading it on first call."""
    if not _KB:
        load_knowledge_base()
    return _KB


def get_disease_context(class_name: str) -> DiseaseRecord | None:
    """
    Look up a disease record by dataset class name.
    Tries exact match first, then fuzzy match.
    Returns None if no match found.
    """
    kb = get_knowledge_base()

    # 1. Exact
    if class_name in kb:
        return kb[class_name]

    # 2. Fuzzy against loaded keys
    matched = _best_match(class_name, list(kb.keys()))
    if matched:
        return kb[matched]

    return None


def list_all_classes() -> list[str]:
    """Return sorted list of all loaded class names."""
    return sorted(get_knowledge_base().keys())


def get_kb_source() -> str:
    """Return 'excel' or 'fallback' depending on how KB was loaded."""
    if not _KB:
        load_knowledge_base()
    return "excel" if _loaded_from_excel else "fallback"
