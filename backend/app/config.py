from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # ── Application ──────────────────────────────────────────────────────────────
    app_name: str = "Skin Health AI"
    app_env: str = "development"
    debug: bool = True

    # ── Security ─────────────────────────────────────────────────────────────────
    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30

    # ── Database ─────────────────────────────────────────────────────────────────
    database_url: str = "sqlite+aiosqlite:///./skin_health.db"

    # ── File paths ───────────────────────────────────────────────────────────────
    upload_dir: str = "uploads"
    output_dir: str = "outputs"
    max_image_size_mb: int = 10
    max_video_size_mb: int = 500

    # ── ML models ────────────────────────────────────────────────────────────────
    model_path: str = "models/convnext_skin_best.pth"
    fusion_model_path: str = "models/fusion_model_best.pth"
    class_mapping_path: str = "models/class_mapping.json"
    feature_encoder_path: str = "models/feature_encoder.pkl"
    scaler_path: str = "models/scaler.pkl"
    disease_kb_path: str = "data/skin_disease_features.xlsx"

    # ── External APIs ────────────────────────────────────────────────────────────
    openweather_api_key: str = ""

    # ── CORS ─────────────────────────────────────────────────────────────────────
    allowed_origins: str = "http://localhost:5173,http://localhost:3000"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),  # allow model_path, model_dir fields
    )

    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",")]

    @property
    def max_image_size_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    @property
    def max_video_size_bytes(self) -> int:
        return self.max_video_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance. Reads .env once at startup."""
    return Settings()
