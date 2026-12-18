"""Application settings loaded safely from the project root .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Typed backend configuration sourced from environment variables."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    APP_NAME: str = "MediCortex AI"
    APP_ENV: str = "development"
    DEBUG: bool = False
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000
    API_V1_PREFIX: str = "/api/v1"
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000"

    # PostgreSQL (credentials must come from .env / environment; never hardcoded)
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "medicortex_db"
    POSTGRES_USER: str = ""
    POSTGRES_PASSWORD: str = Field(default="", repr=False)
    DATABASE_URL: str | None = Field(default=None, repr=False)

    # Security & JWT (secret must come from .env / environment; never hardcoded)
    JWT_SECRET_KEY: str = Field(default="", repr=False)
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # Preserved clinical, safety & public PostgreSQL schemas
    EHR_SCHEMA: str = "ehr"
    SAFETY_SCHEMA: str = "safety"
    PUBLIC_SCHEMA: str = "public"

    # Dataset, Reference & ML Artifact Paths
    DATA_SOURCE: str = "synthetic"
    SYNTHETIC_DATA_DIR: str = "./data/raw/synthetic"
    MIMIC_IV_RAW_DIR: str = "./data/raw/mimic_iv"
    MIMIC_IV_NOTE_DIR: str = "./data/raw/mimic_iv_note"
    MIMIC_III_RAW_DIR: str = "./data/raw/mimic_iii"
    PROCESSED_DATA_DIR: str = "./data/processed"
    PROCESSED_VERSIONS_DIR: str = "./data/processed_versions"
    DRUGBANK_REFERENCE_PATH: str = "./data/reference/drugbank_ddi_sample.csv"
    ML_ARTIFACTS_DIR: str = "./ml_artifacts"
    PREDICTION_HISTORY_PATH: str = "./ml_artifacts/runtime/prediction_history.jsonl"
    RAG_MIN_SIMILARITY: float = 0.08
    CLINICAL_BERT_MODEL_NAME: str = "emilyalsentzer/Bio_ClinicalBERT"

    # Optional external regulatory intelligence configuration (never embed secrets)
    FDA_API_KEY: str = Field(default="", repr=False)
    CDSCO_VERIFIED_PATH: str = ""
    REGULATORY_HTTP_TIMEOUT_SECONDS: float = 8.0

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    def build_database_url(self) -> URL:
        """Build a SQLAlchemy URL configured for PostgreSQL with psycopg 3."""
        if (
            self.POSTGRES_USER
            and self.POSTGRES_PASSWORD
            and "CHANGE_ME" not in self.POSTGRES_PASSWORD
            and self.POSTGRES_HOST
            and self.POSTGRES_DB
        ):
            return URL.create(
                drivername="postgresql+psycopg",
                username=self.POSTGRES_USER,
                password=self.POSTGRES_PASSWORD,
                host=self.POSTGRES_HOST,
                port=self.POSTGRES_PORT,
                database=self.POSTGRES_DB,
            )

        if self.DATABASE_URL and "CHANGE_ME" not in self.DATABASE_URL:
            parsed = make_url(self.DATABASE_URL)
            if parsed.drivername in ("postgresql", "postgres", "postgresql+psycopg2"):
                parsed = parsed.set(drivername="postgresql+psycopg")
            return parsed

        raise ValueError(
            "Database credentials are not configured. Set POSTGRES_USER and "
            "POSTGRES_PASSWORD (or a valid DATABASE_URL) in the root .env file."
        )

    @property
    def safe_database_summary(self) -> str:
        """Return a password-masked database target string for safe diagnostics."""
        return self.build_database_url().render_as_string(hide_password=True)

    def get_jwt_secret(self) -> str:
        """Return validated JWT secret key or fail safely if unconfigured."""
        secret = self.JWT_SECRET_KEY.strip()
        if not secret or "CHANGE_ME" in secret.upper():
            raise ValueError(
                "JWT_SECRET_KEY is not configured. Set a secure random key in the root .env file."
            )
        return secret


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


settings = get_settings()
