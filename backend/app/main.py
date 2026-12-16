from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.auth.routes import router as auth_router
from app.care_team.routes import account_router, admin_router, clinician_router, sharing_router
from app.environment.routes import router as environment_router
from app.explainability.routes import explain_router, router as files_router
from app.prediction.routes import history_router, router as prediction_router
from app.recommendation.routes import router as knowledge_router
from app.config import get_settings
from app.database import init_db
from app.utils.exceptions import register_exception_handlers
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# ── Rate limiter ──────────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address, default_limits=["200/minute"])


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s [%s]", settings.app_name, settings.app_env)

    # Import all ORM models so SQLAlchemy sees them before create_all
    from app.prediction.models import (  # noqa: F401
        AnalysisRecord, PredictionResult, RecommendationRecord, UploadedFile,
    )
    from app.environment.models import EnvironmentRecord  # noqa: F401
    from app.care_team.models import ClinicianReview, ReportShare  # noqa: F401

    await init_db()
    logger.info("Database tables initialised")

    # Load disease knowledge base (Excel or fallback)
    from app.recommendation.disease_knowledge import load_knowledge_base
    kb = load_knowledge_base()
    logger.info("Disease knowledge base ready: %d classes", len(kb))

    # Attempt to load ConvNeXt model (graceful if not trained yet)
    from app.ml.model_loader import load_image_model
    model_loaded = load_image_model(
        settings.model_path,
        settings.class_mapping_path,
    )
    if model_loaded:
        logger.info("ConvNeXt model loaded and ready")
    else:
        logger.warning(
            "ConvNeXt model not loaded — train it first with: "
            "python notebooks/02_train_convnext.py"
        )

    yield
    logger.info("Shutting down %s", settings.app_name)


# ── Application factory ───────────────────────────────────────────────────────
app = FastAPI(
    title=settings.app_name,
    description=(
        "AI-powered skin disease analysis combining deep learning, "
        "real-time environmental data, and explainable AI."
    ),
    version="1.0.0",
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
    lifespan=lifespan,
)

# ── Rate limiter middleware ───────────────────────────────────────────────────
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Custom exception handlers ─────────────────────────────────────────────────
register_exception_handlers(app)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(auth_router)
app.include_router(account_router)
app.include_router(sharing_router)
app.include_router(clinician_router)
app.include_router(admin_router)
app.include_router(knowledge_router)
app.include_router(prediction_router)
app.include_router(history_router)
app.include_router(environment_router)
app.include_router(files_router)
app.include_router(explain_router)

# Future phases will add:
# app.include_router(prediction_router)
# app.include_router(environment_router)
# app.include_router(history_router)
# app.include_router(files_router)

# ── Static file serving (outputs) ────────────────────────────────────────────
import os
for folder in ["outputs/gradcam", "outputs/shap", "outputs/frames", "outputs/reports",
               "uploads/images", "uploads/videos"]:
    os.makedirs(folder, exist_ok=True)

# No public /outputs or /uploads mounts: photos and heatmaps are served only
# through signed, expiring links (GET /api/files/..., app/utils/signed_files.py).


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
async def health_check():
    return {
        "status": "ok",
        "app": settings.app_name,
        "env": settings.app_env,
    }
