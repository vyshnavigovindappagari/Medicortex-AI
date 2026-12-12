"""Model Metadata & Provenance API endpoint."""

from fastapi import APIRouter, Depends

from ...models.user import User
from ...schemas.prediction_history import ModelMetadataResponse
from ...services.model_registry import ModelRegistry, get_model_registry
from ..deps import require_authenticated

router = APIRouter(prefix="/models", tags=["Model Metadata & Provenance"])


@router.get(
    "/metadata",
    response_model=ModelMetadataResponse,
    summary="Retrieve model, preprocessing, calibration, and limitations metadata",
)
def get_models_metadata(
    _: User = Depends(require_authenticated),
    registry: ModelRegistry = Depends(get_model_registry),
) -> ModelMetadataResponse:
    """Return traceable versions, schema hashes, calibration status, and clinical limitations."""
    return ModelMetadataResponse(**registry.metadata_summary())
