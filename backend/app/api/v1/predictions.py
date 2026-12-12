"""Prediction History API endpoints (anonymized, zero raw PHI/clinical notes)."""

from fastapi import APIRouter, Depends, HTTPException, Query, status

from ...models.user import User
from ...schemas.prediction_history import (
    PredictionHistoryListResponse,
    PredictionHistoryRecord,
)
from ...services.prediction_history_service import (
    get_prediction_history_record,
    list_prediction_history,
)
from ..deps import require_authenticated

router = APIRouter(prefix="/predictions", tags=["Prediction History"])


@router.get(
    "/history",
    response_model=PredictionHistoryListResponse,
    summary="List anonymized clinical risk and CDSS prediction history",
)
def get_prediction_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    endpoint: str | None = Query(default=None),
    _: User = Depends(require_authenticated),
) -> PredictionHistoryListResponse:
    """Return paginated non-PHI prediction provenance history records."""
    return list_prediction_history(limit=limit, offset=offset, endpoint=endpoint)


@router.get(
    "/history/{record_id}",
    response_model=PredictionHistoryRecord,
    summary="Get one anonymized prediction history record by ID",
)
def get_prediction_history_item(
    record_id: str,
    _: User = Depends(require_authenticated),
) -> PredictionHistoryRecord:
    """Retrieve a single non-PHI prediction history record."""
    rec = get_prediction_history_record(record_id)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction history record '{record_id}' was not found.",
        )
    return rec
