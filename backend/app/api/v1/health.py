"""Health-check API endpoint for application and PostgreSQL readiness."""

from typing import Literal

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ...core.config import settings
from ...core.database import check_database_health

router = APIRouter(prefix="/health", tags=["Health"])


class DatabaseHealthStatus(BaseModel):
    """Database connectivity and schema verification status."""

    connected: bool = Field(description="Whether PostgreSQL responded to SELECT 1.")
    dialect: str = Field(description="Active SQLAlchemy database dialect.")
    schemas: dict[str, bool] = Field(
        description="Availability of required PostgreSQL schemas (ehr and safety)."
    )
    error: str | None = Field(
        default=None,
        description="Safe error summary if the database check failed.",
    )


class HealthResponse(BaseModel):
    """Structured response payload for GET /api/v1/health."""

    status: Literal["ok", "degraded"] = Field(
        description="Overall backend health status."
    )
    app_name: str = Field(description="Configured application name.")
    environment: str = Field(description="Active runtime environment.")
    database: DatabaseHealthStatus = Field(
        description="PostgreSQL connectivity and schema status."
    )


@router.get(
    "",
    response_model=HealthResponse,
    summary="Check application and database health",
    description=(
        "Verifies FastAPI responsiveness, PostgreSQL connectivity via SQLAlchemy 2.x "
        "(psycopg 3), and availability of the `ehr` and `safety` schemas."
    ),
    responses={
        status.HTTP_200_OK: {
            "model": HealthResponse,
            "description": "Application and PostgreSQL database are healthy.",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": HealthResponse,
            "description": "Database is unreachable or required schemas are unavailable.",
        },
    },
)
def get_health() -> HealthResponse | JSONResponse:
    """Return application status and PostgreSQL connectivity status."""
    db_health = check_database_health()
    db_status = DatabaseHealthStatus(**db_health)
    all_schemas_present = all(db_status.schemas.values())

    if db_status.connected and all_schemas_present:
        return HealthResponse(
            status="ok",
            app_name=settings.APP_NAME,
            environment=settings.APP_ENV,
            database=db_status,
        )

    if db_status.connected and not all_schemas_present and db_status.error is None:
        db_status.error = "One or more required PostgreSQL schemas (ehr, safety) are missing."

    payload = HealthResponse(
        status="degraded",
        app_name=settings.APP_NAME,
        environment=settings.APP_ENV,
        database=db_status,
    )
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload.model_dump(),
    )
