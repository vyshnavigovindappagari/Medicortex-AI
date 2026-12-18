"""Thread-safe, PHI-free server-side Prediction History service (non-DB isolated JSONL)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from typing import Any
import uuid

from ..core.config import PROJECT_ROOT, settings
from ..schemas.prediction_history import PredictionHistoryListResponse, PredictionHistoryRecord

_HISTORY_LOCK = Lock()


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _resolve_history_path() -> Path:
    raw = Path(settings.PREDICTION_HISTORY_PATH)
    return raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()


def append_prediction_history(
    *,
    request_type: str,
    endpoint: str,
    p_gbm: float | None,
    p_text: float | None,
    late_fusion_raw_prob: float | None,
    calibrated_probability: float | None,
    model_version: str,
    preprocessing_version: str,
    feature_schema_hash: str | None,
    is_synthetic: bool,
    missing_warnings_count: int,
    clinical_notice: str,
    user_id: int | None = None,
    user_role: str | None = None,
    eligible_candidate_count: int | None = None,
    flagged_candidate_count: int | None = None,
    unresolved_candidate_count: int | None = None,
    assessment_group_id: str | None = None,
    prediction_created_at_utc: datetime | None = None,
    assessment_index_time_utc: datetime | None = None,
    endpoints_summary: dict[str, float] | None = None,
) -> PredictionHistoryRecord:
    """Append a strictly anonymized prediction summary (no PHI, no clinical note text)."""
    now_utc = datetime.now(timezone.utc)
    record = PredictionHistoryRecord(
        record_id=uuid.uuid4().hex[:16],
        assessment_group_id=assessment_group_id,
        recorded_at_utc=now_utc,
        prediction_created_at_utc=_ensure_utc(prediction_created_at_utc) or now_utc,
        assessment_index_time_utc=_ensure_utc(assessment_index_time_utc),
        user_id=user_id,
        user_role=user_role,
        request_type=request_type,
        endpoint=endpoint,
        endpoints_summary=endpoints_summary,
        p_gbm=p_gbm,
        p_text=p_text,
        late_fusion_raw_prob=late_fusion_raw_prob,
        calibrated_probability=calibrated_probability,
        model_version=model_version,
        preprocessing_version=preprocessing_version,
        feature_schema_hash=feature_schema_hash,
        is_synthetic=is_synthetic,
        missing_warnings_count=int(missing_warnings_count),
        eligible_candidate_count=eligible_candidate_count,
        flagged_candidate_count=flagged_candidate_count,
        unresolved_candidate_count=unresolved_candidate_count,
        clinical_notice=clinical_notice,
    )
    path = _resolve_history_path()
    line = record.model_dump_json() + "\n"
    with _HISTORY_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
    return record


def _load_all_records() -> list[PredictionHistoryRecord]:
    path = _resolve_history_path()
    if not path.is_file():
        return []
    indexed_records: list[tuple[int, PredictionHistoryRecord]] = []
    with _HISTORY_LOCK:
        for idx, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = PredictionHistoryRecord.model_validate(json.loads(stripped))
                indexed_records.append((idx, rec))
            except Exception:
                continue
    indexed_records.sort(
        key=lambda pair: (
            (_ensure_utc(pair[1].recorded_at_utc) or datetime.min.replace(tzinfo=timezone.utc)).timestamp(),
            pair[0],
        ),
        reverse=True,
    )
    return [pair[1] for pair in indexed_records]


def list_prediction_history(
    *,
    limit: int = 50,
    offset: int = 0,
    endpoint: str | None = None,
) -> PredictionHistoryListResponse:
    """Return paginated anonymized prediction history records."""
    rows = _load_all_records()
    if endpoint:
        norm = endpoint.strip().lower()
        rows = [r for r in rows if r.endpoint.lower() == norm]
    total = len(rows)
    sliced = rows[offset : offset + limit]
    return PredictionHistoryListResponse(
        items=sliced,
        total=total,
        limit=limit,
        offset=offset,
        is_synthetic=True,
    )


def get_prediction_history_record(record_id: str) -> PredictionHistoryRecord | None:
    """Lookup one prediction history record by identifier."""
    for row in _load_all_records():
        if row.record_id == record_id:
            return row
    return None
