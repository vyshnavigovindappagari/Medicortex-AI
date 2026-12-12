"""MIMIC-IV (hosp/icu + optional MIMIC-IV-Note) and synthetic chunked ingestion adapter.

Supports memory-efficient streaming over large `.csv` and `.csv.gz` tables
(especially ``chartevents`` and ``labevents``) while keeping Phase 5A synthetic
fixtures strictly separated from genuine MIMIC-IV research data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import gzip
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger("medicortex.data_pipeline.ingestion")

DEFAULT_CHUNK_SIZE = 250_000


@dataclass(frozen=True)
class IngestionConfig:
    """Memory-bounded chunked ingestion configuration for 16-32 GB workstations."""

    chunk_size: int = DEFAULT_CHUNK_SIZE
    chartevents_chunk_size: int | None = None
    labevents_chunk_size: int | None = None
    filter_to_cohort_hadm_ids: bool = False
    allowed_itemids: frozenset[int] | None = None
    deduplicate_events: bool = False

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("IngestionConfig.chunk_size must be a positive integer.")
        if self.chartevents_chunk_size is not None and self.chartevents_chunk_size <= 0:
            raise ValueError("IngestionConfig.chartevents_chunk_size must be a positive integer.")
        if self.labevents_chunk_size is not None and self.labevents_chunk_size <= 0:
            raise ValueError("IngestionConfig.labevents_chunk_size must be a positive integer.")

    def chunk_size_for(self, table_key: str) -> int:
        """Return effective chunk size for a specific clinical table."""
        norm = table_key.strip().lower()
        if "chartevents" in norm and self.chartevents_chunk_size is not None:
            return int(self.chartevents_chunk_size)
        if "labevents" in norm and self.labevents_chunk_size is not None:
            return int(self.labevents_chunk_size)
        return int(self.chunk_size)


def build_ingestion_config(
    pipeline_cfg: dict[str, Any] | None = None,
    *,
    chunk_size_override: int | None = None,
) -> IngestionConfig:
    """Build an IngestionConfig from pipeline YAML settings and optional CLI override."""
    cfg = pipeline_cfg or {}
    ing_cfg = cfg.get("ingestion", {}) if isinstance(cfg, dict) else {}

    base_chunk = (
        int(chunk_size_override)
        if chunk_size_override is not None
        else int(ing_cfg.get("default_chunk_size", DEFAULT_CHUNK_SIZE))
    )
    chart_chunk = (
        int(chunk_size_override)
        if chunk_size_override is not None
        else (
            int(ing_cfg["chartevents_chunk_size"])
            if ing_cfg.get("chartevents_chunk_size") is not None
            else None
        )
    )
    lab_chunk = (
        int(chunk_size_override)
        if chunk_size_override is not None
        else (
            int(ing_cfg["labevents_chunk_size"])
            if ing_cfg.get("labevents_chunk_size") is not None
            else None
        )
    )

    allowed_ids: set[int] = {
        int(x) for x in (ing_cfg.get("allowed_itemids") or [])
    }
    if bool(ing_cfg.get("filter_to_configured_itemids", False)):
        meas_cfg = cfg.get("measurements", {}) if isinstance(cfg, dict) else {}
        for group_key in ("vitals", "labs"):
            for item_id in (meas_cfg.get(group_key) or {}).keys():
                allowed_ids.add(int(item_id))

    return IngestionConfig(
        chunk_size=base_chunk,
        chartevents_chunk_size=chart_chunk,
        labevents_chunk_size=lab_chunk,
        filter_to_cohort_hadm_ids=bool(ing_cfg.get("filter_to_cohort_hadm_ids", False)),
        allowed_itemids=frozenset(allowed_ids) if allowed_ids else None,
        deduplicate_events=bool(ing_cfg.get("deduplicate_events", False)),
    )


CANONICAL_COLUMNS: dict[str, list[str]] = {
    "patients": [
        "subject_id",
        "gender",
        "anchor_age",
        "anchor_year",
        "anchor_year_group",
        "is_age_89_plus",
        "dob",
        "dod",
        "is_synthetic",
        "source_dataset",
    ],
    "admissions": [
        "subject_id",
        "hadm_id",
        "admittime",
        "dischtime",
        "deathtime",
        "admission_type",
        "hospital_expire_flag",
        "is_synthetic",
    ],
    "icustays": [
        "subject_id",
        "hadm_id",
        "stay_id",
        "first_careunit",
        "last_careunit",
        "intime",
        "outtime",
        "los",
        "is_synthetic",
    ],
    "chartevents": [
        "subject_id",
        "hadm_id",
        "stay_id",
        "itemid",
        "item_label",
        "charttime",
        "valuenum",
        "valueuom",
        "is_synthetic",
    ],
    "labevents": [
        "labevent_id",
        "subject_id",
        "hadm_id",
        "itemid",
        "item_label",
        "charttime",
        "valuenum",
        "valueuom",
        "flag",
        "is_synthetic",
    ],
    "clinical_notes": [
        "note_id",
        "subject_id",
        "hadm_id",
        "note_type",
        "charttime",
        "text",
        "is_discharge_summary",
        "is_synthetic",
    ],
    "diagnoses": [
        "subject_id",
        "hadm_id",
        "seq_num",
        "icd_code",
        "icd_version",
        "icd_title",
        "recorded_time",
        "is_billing_code",
        "is_synthetic",
    ],
    "prescriptions": [
        "subject_id",
        "hadm_id",
        "starttime",
        "stoptime",
        "drug",
        "dose_val_rx",
        "dose_unit_rx",
        "route",
        "is_historical",
        "is_synthetic",
    ],
}

REQUIRED_SOURCE_COLUMNS: dict[str, dict[str, set[str]]] = {
    "mimic_iv": {
        "patients": {"subject_id", "gender", "anchor_age", "anchor_year"},
        "admissions": {"subject_id", "hadm_id", "admittime"},
        "icustays": {"subject_id", "hadm_id", "stay_id", "intime"},
        "chartevents": {"subject_id", "hadm_id", "itemid", "charttime"},
        "labevents": {"subject_id", "itemid", "charttime"},
        "diagnoses_icd": {"subject_id", "hadm_id", "icd_code"},
        "prescriptions": {"subject_id", "hadm_id", "starttime", "drug"},
        "d_items": {"itemid", "label"},
        "d_labitems": {"itemid", "label"},
        "d_icd_diagnoses": {"icd_code", "long_title"},
        "note": {"subject_id", "hadm_id", "charttime", "text"},
    },
    "synthetic": {
        "patients": {"subject_id", "gender", "dob"},
        "admissions": {"subject_id", "hadm_id", "admittime"},
        "chartevents": {"subject_id", "hadm_id", "itemid", "charttime"},
        "labevents": {"subject_id", "hadm_id", "itemid", "charttime"},
        "noteevents": {"subject_id", "hadm_id", "charttime", "text"},
        "diagnoses_icd": {"subject_id", "hadm_id", "icd9_code"},
        "prescriptions": {"subject_id", "hadm_id", "startdate", "drug"},
    },
}

PROJECTED_SOURCE_COLUMNS: dict[str, dict[str, set[str]]] = {
    "mimic_iv": {
        "patients": {"subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"},
        "admissions": {
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "deathtime",
            "admission_type",
            "hospital_expire_flag",
        },
        "icustays": {
            "subject_id",
            "hadm_id",
            "stay_id",
            "first_careunit",
            "last_careunit",
            "intime",
            "outtime",
            "los",
        },
        "chartevents": {
            "subject_id",
            "hadm_id",
            "stay_id",
            "itemid",
            "charttime",
            "valuenum",
            "valueuom",
        },
        "labevents": {
            "labevent_id",
            "subject_id",
            "hadm_id",
            "itemid",
            "charttime",
            "valuenum",
            "valueuom",
            "flag",
        },
        "diagnoses_icd": {
            "subject_id",
            "hadm_id",
            "seq_num",
            "icd_code",
            "icd_version",
            "recorded_time",
            "is_billing_code",
        },
        "prescriptions": {
            "subject_id",
            "hadm_id",
            "starttime",
            "stoptime",
            "drug",
            "dose_val_rx",
            "dose_unit_rx",
            "route",
            "is_historical",
        },
        "d_items": {"itemid", "label", "category"},
        "d_labitems": {"itemid", "label", "category"},
        "d_icd_diagnoses": {"icd_code", "icd_version", "long_title"},
        "note": {"note_id", "subject_id", "hadm_id", "note_type", "charttime", "text"},
    },
    "synthetic": {
        "patients": {"subject_id", "gender", "dob", "dod", "is_synthetic"},
        "admissions": {
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "deathtime",
            "admission_type",
            "hospital_expire_flag",
        },
        "chartevents": {"subject_id", "hadm_id", "itemid", "charttime", "valuenum", "valueuom"},
        "labevents": {"row_id", "subject_id", "hadm_id", "itemid", "charttime", "valuenum", "valueuom", "flag"},
        "noteevents": {"row_id", "subject_id", "hadm_id", "category", "charttime", "text", "is_discharge_summary"},
        "diagnoses_icd": {"subject_id", "hadm_id", "seq_num", "icd9_code", "recorded_time", "is_billing_code"},
        "prescriptions": {
            "subject_id",
            "hadm_id",
            "startdate",
            "enddate",
            "drug",
            "dose_val_rx",
            "dose_unit_rx",
            "route",
            "is_historical",
        },
    },
}


@dataclass
class ClinicalBundle:
    """Canonical in-memory representation of clinical tables for Phase 5B+."""

    patients: pd.DataFrame
    admissions: pd.DataFrame
    icustays: pd.DataFrame
    chartevents: pd.DataFrame
    labevents: pd.DataFrame
    clinical_notes: pd.DataFrame
    diagnoses: pd.DataFrame
    prescriptions: pd.DataFrame
    d_items: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["itemid", "label", "category"])
    )
    d_labitems: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["itemid", "label", "category"])
    )
    d_icd_diagnoses: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["icd_code", "icd_version", "long_title"])
    )
    metadata: dict[str, Any] = field(default_factory=dict)


def _empty_canonical(table_name: str) -> pd.DataFrame:
    return pd.DataFrame(columns=CANONICAL_COLUMNS[table_name])


def _resolve_table_path(base_dir: Path, *relative_stems: str) -> Path | None:
    """Resolve the first existing .csv or .csv.gz path under base_dir."""
    for stem in relative_stems:
        for suffix in ("", ".csv", ".csv.gz"):
            candidate = base_dir / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
    return None


def _parse_utc_with_malformed_count(series: pd.Series) -> tuple[pd.Series, int]:
    """Parse timestamps consistently to UTC and count malformed non-empty strings."""
    raw_non_null = (
        series.notna()
        & (series.astype(str).str.strip() != "")
        & (series.astype(str).str.lower() != "nan")
    )
    parsed = pd.to_datetime(series, utc=True, errors="coerce")
    malformed = int((raw_non_null & parsed.isna()).sum())
    return parsed, malformed


def _to_int64_with_malformed_count(series: pd.Series) -> tuple[pd.Series, int]:
    """Convert identifier series to nullable Int64 and count malformed non-empty entries."""
    raw_non_null = (
        series.notna()
        & (series.astype(str).str.strip() != "")
        & (series.astype(str).str.lower() != "nan")
    )
    parsed = pd.to_numeric(series, errors="coerce").astype("Int64")
    malformed = int((raw_non_null & parsed.isna()).sum())
    return parsed, malformed


def _accumulate_malformed(
    accumulator: dict[str, int],
    chunk_counts: dict[str, int],
) -> None:
    for key, val in chunk_counts.items():
        accumulator[key] = accumulator.get(key, 0) + int(val)


def _inspect_csv_header(
    path: Path,
    *,
    required_cols: set[str],
    projected_cols: set[str] | None,
    table_label: str,
    allow_empty: bool,
) -> tuple[list[str], Callable[[str], bool] | None] | None:
    """Validate file readability and required columns before streaming chunks."""
    if not path.is_file():
        raise FileNotFoundError(f"Table {table_label} does not exist at {path}.")

    if path.stat().st_size == 0:
        msg = f"Table {table_label} is empty (0 bytes): {path.name}."
        if allow_empty:
            logger.warning(msg)
            return None
        raise ValueError(msg)

    try:
        header_df = pd.read_csv(path, nrows=0, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        msg = f"Table {table_label} contains no header/columns ({path.name})."
        if allow_empty:
            logger.warning(msg)
            return None
        raise ValueError(msg) from exc
    except (gzip.BadGzipFile, EOFError, UnicodeDecodeError, pd.errors.ParserError, OSError) as exc:
        raise ValueError(f"Invalid or corrupted CSV/CSV.GZ table {table_label} ({path.name}): {exc}") from exc

    normalized_cols = [str(col).strip().lower() for col in header_df.columns]
    missing = sorted(required_cols - set(normalized_cols))
    if missing:
        raise ValueError(f"Table {table_label or path.name} missing required columns: {missing}")

    if projected_cols is None:
        return normalized_cols, None

    target_set = set(projected_cols) | set(required_cols)
    selected_cols = [col for col in normalized_cols if col in target_set]

    def _usecols(raw_col: str) -> bool:
        return str(raw_col).strip().lower() in target_set

    return selected_cols, _usecols


CANONICAL_TEXT_COLUMNS = frozenset(
    {
        "gender",
        "anchor_year_group",
        "source_dataset",
        "admission_type",
        "first_careunit",
        "last_careunit",
        "item_label",
        "valueuom",
        "flag",
        "note_id",
        "note_type",
        "text",
        "icd_code",
        "icd_title",
        "drug",
        "dose_val_rx",
        "dose_unit_rx",
        "route",
    }
)


def _normalize_canonical_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce identical column dtypes across single-chunk and multi-chunk streams."""
    if df.empty:
        return df
    for col in df.columns:
        if col in CANONICAL_TEXT_COLUMNS:
            df[col] = df[col].astype(object)
        elif col in ("valuenum", "los"):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def _deduplicate_chunk_across_stream(
    df: pd.DataFrame,
    seen_hashes: set[int],
    subset_cols: list[str],
) -> tuple[pd.DataFrame, int]:
    """Deterministically drop duplicate rows across streamed chunks without full-table buffering."""
    if df.empty:
        return df, 0
    row_hashes = pd.util.hash_pandas_object(df[subset_cols], index=False).tolist()
    keep_mask: list[bool] = []
    dropped = 0
    for h in row_hashes:
        if h in seen_hashes:
            keep_mask.append(False)
            dropped += 1
        else:
            seen_hashes.add(h)
            keep_mask.append(True)
    if dropped == 0:
        return df, 0
    return df.loc[keep_mask].copy(), dropped


def _iter_table_chunks(
    *,
    path: Path,
    table_label: str,
    canonical_table: str | None,
    required_cols: set[str],
    projected_cols: set[str] | None,
    chunk_size: int,
    allow_empty: bool,
    transform_chunk: Callable[[pd.DataFrame, int], tuple[pd.DataFrame, dict[str, int]]],
    dedup_subset: list[str] | None = None,
    warnings_list: list[str] | None = None,
    summary_out: dict[str, Any] | None = None,
    malformed_out: dict[str, int] | None = None,
):
    """Yield transformed chunks from CSV or CSV.GZ with bounded RAM and guaranteed cleanup."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive for {table_label}, got {chunk_size}.")

    header_info = _inspect_csv_header(
        path,
        required_cols=required_cols,
        projected_cols=projected_cols,
        table_label=table_label,
        allow_empty=allow_empty,
    )
    is_gzip = path.name.lower().endswith(".gz")
    if header_info is None:
        if warnings_list is not None:
            warnings_list.append(f"Empty optional table skipped: {table_label}.")
        if summary_out is not None:
            summary_out.update(
                {
                    "path": str(path),
                    "compression": "gzip" if is_gzip else "none",
                    "chunk_size": int(chunk_size),
                    "chunks_processed": 0,
                    "rows_scanned": 0,
                    "rows_retained": 0,
                    "rows_filtered": 0,
                    "duplicates_dropped": 0,
                    "projected_columns": [],
                    "empty_data": True,
                }
            )
        return

    selected_cols, usecols_fn = header_info
    seen_hashes: set[int] = set()
    rows_scanned = 0
    rows_retained_total = 0
    chunks_processed = 0
    duplicates_dropped = 0
    malformed_totals: dict[str, int] = {}

    try:
        with pd.read_csv(
            path,
            usecols=usecols_fn,
            chunksize=int(chunk_size),
            low_memory=False,
        ) as reader:
            for raw_chunk in reader:
                chunks_processed += 1
                raw_chunk.columns = [str(col).strip().lower() for col in raw_chunk.columns]
                chunk_len = int(len(raw_chunk))
                transformed, chunk_malformed = transform_chunk(raw_chunk, rows_scanned)
                transformed = _normalize_canonical_dtypes(transformed)
                rows_scanned += chunk_len
                _accumulate_malformed(malformed_totals, chunk_malformed)

                if dedup_subset is not None and not transformed.empty:
                    transformed, dup_drop = _deduplicate_chunk_across_stream(
                        transformed, seen_hashes, dedup_subset
                    )
                    duplicates_dropped += dup_drop

                rows_retained_total += int(len(transformed))
                del raw_chunk
                if not transformed.empty:
                    yield transformed
    except (gzip.BadGzipFile, EOFError, UnicodeDecodeError, pd.errors.ParserError, OSError) as exc:
        raise ValueError(
            f"Streaming failure while reading {table_label} ({path.name}) at chunk {chunks_processed}: {exc}"
        ) from exc

    rows_filtered = max(0, rows_scanned - rows_retained_total - duplicates_dropped)
    if rows_scanned == 0 and warnings_list is not None:
        warnings_list.append(f"Header-only table with 0 data rows: {table_label}.")
    if malformed_out is not None:
        _accumulate_malformed(malformed_out, malformed_totals)
    if summary_out is not None:
        summary_out.update(
            {
                "path": str(path),
                "compression": "gzip" if is_gzip else "none",
                "chunk_size": int(chunk_size),
                "chunks_processed": int(chunks_processed),
                "rows_scanned": int(rows_scanned),
                "rows_retained": int(rows_retained_total),
                "rows_filtered": int(rows_filtered),
                "duplicates_dropped": int(duplicates_dropped),
                "projected_columns": selected_cols,
                "empty_data": rows_scanned == 0,
            }
        )
    logger.info(
        "Streamed %s (%s): chunks=%d, scanned=%d, retained=%d, filtered=%d, dedup_dropped=%d",
        table_label,
        "gzip" if is_gzip else "none",
        chunks_processed,
        rows_scanned,
        rows_retained_total,
        rows_filtered,
        duplicates_dropped,
    )


def _stream_table_chunks(
    *,
    path: Path,
    table_label: str,
    canonical_table: str | None,
    required_cols: set[str],
    projected_cols: set[str] | None,
    chunk_size: int,
    allow_empty: bool,
    transform_chunk: Callable[[pd.DataFrame, int], tuple[pd.DataFrame, dict[str, int]]],
    dedup_subset: list[str] | None = None,
    warnings_list: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int], dict[str, Any]]:
    """Stream CSV or CSV.GZ in bounded chunks with column normalization and resource cleanup."""
    summary: dict[str, Any] = {}
    malformed_totals: dict[str, int] = {}
    chunks_out = list(
        _iter_table_chunks(
            path=path,
            table_label=table_label,
            canonical_table=canonical_table,
            required_cols=required_cols,
            projected_cols=projected_cols,
            chunk_size=chunk_size,
            allow_empty=allow_empty,
            transform_chunk=transform_chunk,
            dedup_subset=dedup_subset,
            warnings_list=warnings_list,
            summary_out=summary,
            malformed_out=malformed_totals,
        )
    )
    if chunks_out:
        result_df = (
            chunks_out[0]
            if len(chunks_out) == 1
            else pd.concat(chunks_out, ignore_index=True)
        )
        result_df = _normalize_canonical_dtypes(result_df)
    else:
        selected = summary.get("projected_columns", [])
        result_df = (
            _empty_canonical(canonical_table)
            if canonical_table is not None
            else pd.DataFrame(columns=selected)
        )
    return result_df, malformed_totals, summary


def _build_chartevents_transform(
    *,
    is_synthetic: bool,
    config: IngestionConfig,
    d_items_lookup: pd.Series,
    cohort_hadm_ids: set[int] | None,
    allowed_itemids_override: frozenset[int] | None = None,
) -> Callable[[pd.DataFrame, int], tuple[pd.DataFrame, dict[str, int]]]:
    effective_itemids = allowed_itemids_override if allowed_itemids_override is not None else config.allowed_itemids

    def _transform(chunk: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
        c_sub, m_sub = _to_int64_with_malformed_count(chunk["subject_id"])
        c_hadm, m_hadm = _to_int64_with_malformed_count(chunk["hadm_id"])
        c_item, m_item = _to_int64_with_malformed_count(chunk["itemid"])
        c_time, m_time = _parse_utc_with_malformed_count(chunk["charttime"])
        c_stay = (
            _to_int64_with_malformed_count(chunk["stay_id"])[0]
            if "stay_id" in chunk.columns
            else pd.Series(pd.NA, index=chunk.index, dtype="Int64")
        )
        malformed = {
            "subject_id": m_sub,
            "hadm_id": m_hadm,
            "itemid": m_item,
            "charttime": m_time,
        }
        item_labels = (
            c_item.map(d_items_lookup)
            if not d_items_lookup.empty
            else pd.Series(pd.NA, index=chunk.index)
        )
        out = pd.DataFrame(
            {
                "subject_id": c_sub,
                "hadm_id": c_hadm,
                "stay_id": c_stay,
                "itemid": c_item,
                "item_label": item_labels,
                "charttime": c_time,
                "valuenum": pd.to_numeric(chunk.get("valuenum"), errors="coerce"),
                "valueuom": chunk.get("valueuom", pd.Series(pd.NA, index=chunk.index)),
                "is_synthetic": is_synthetic,
            }
        )
        if config.filter_to_cohort_hadm_ids and cohort_hadm_ids is not None:
            out = out[out["hadm_id"].isin(cohort_hadm_ids)]
        if effective_itemids is not None:
            out = out[out["itemid"].isin(effective_itemids)]
        return out, malformed

    return _transform


def _stream_chartevents_table(
    *,
    path: Path,
    table_label: str,
    required_cols: set[str],
    projected_cols: set[str],
    is_synthetic: bool,
    config: IngestionConfig,
    d_items_lookup: pd.Series,
    cohort_hadm_ids: set[int] | None,
    warnings_list: list[str],
) -> tuple[pd.DataFrame, dict[str, int], dict[str, Any]]:
    """Shared streaming processor for MIMIC-IV icu/chartevents and synthetic CHARTEVENTS."""
    _transform = _build_chartevents_transform(
        is_synthetic=is_synthetic,
        config=config,
        d_items_lookup=d_items_lookup,
        cohort_hadm_ids=cohort_hadm_ids,
    )

    return _stream_table_chunks(
        path=path,
        table_label=table_label,
        canonical_table="chartevents",
        required_cols=required_cols,
        projected_cols=projected_cols,
        chunk_size=config.chunk_size_for("chartevents"),
        allow_empty=True,
        transform_chunk=_transform,
        dedup_subset=["subject_id", "hadm_id", "itemid", "charttime", "valuenum"]
        if config.deduplicate_events
        else None,
        warnings_list=warnings_list,
    )


def _build_labevents_transform(
    *,
    id_column: str,
    is_synthetic: bool,
    config: IngestionConfig,
    d_lab_lookup: pd.Series,
    cohort_hadm_ids: set[int] | None,
    cohort_subject_ids: set[int] | None,
    allowed_itemids_override: frozenset[int] | None = None,
) -> Callable[[pd.DataFrame, int], tuple[pd.DataFrame, dict[str, int]]]:
    effective_itemids = allowed_itemids_override if allowed_itemids_override is not None else config.allowed_itemids

    def _transform(chunk: pd.DataFrame, row_offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
        l_sub, m_sub = _to_int64_with_malformed_count(chunk["subject_id"])
        l_hadm, m_hadm = (
            _to_int64_with_malformed_count(chunk["hadm_id"])
            if "hadm_id" in chunk.columns
            else (pd.Series(pd.NA, index=chunk.index, dtype="Int64"), 0)
        )
        l_item, m_item = _to_int64_with_malformed_count(chunk["itemid"])
        l_time, m_time = _parse_utc_with_malformed_count(chunk["charttime"])
        malformed = {
            "subject_id": m_sub,
            "hadm_id": m_hadm,
            "itemid": m_item,
            "charttime": m_time,
        }
        lab_labels = (
            l_item.map(d_lab_lookup)
            if not d_lab_lookup.empty
            else pd.Series(pd.NA, index=chunk.index)
        )
        if id_column in chunk.columns:
            lab_ids = _to_int64_with_malformed_count(chunk[id_column])[0]
        else:
            lab_ids = pd.Series(
                range(row_offset + 1, row_offset + 1 + len(chunk)),
                index=chunk.index,
                dtype="Int64",
            )
        out = pd.DataFrame(
            {
                "labevent_id": lab_ids,
                "subject_id": l_sub,
                "hadm_id": l_hadm,
                "itemid": l_item,
                "item_label": lab_labels,
                "charttime": l_time,
                "valuenum": pd.to_numeric(chunk.get("valuenum"), errors="coerce"),
                "valueuom": chunk.get("valueuom", pd.Series(pd.NA, index=chunk.index)),
                "flag": chunk.get("flag", pd.Series(pd.NA, index=chunk.index)),
                "is_synthetic": is_synthetic,
            }
        )
        if config.filter_to_cohort_hadm_ids:
            if cohort_hadm_ids is not None and cohort_subject_ids is not None:
                out = out[
                    out["hadm_id"].isin(cohort_hadm_ids)
                    | (out["hadm_id"].isna() & out["subject_id"].isin(cohort_subject_ids))
                ]
            elif cohort_hadm_ids is not None:
                out = out[out["hadm_id"].isin(cohort_hadm_ids)]
        if effective_itemids is not None:
            out = out[out["itemid"].isin(effective_itemids)]
        return out, malformed

    return _transform


def _stream_labevents_table(
    *,
    path: Path,
    table_label: str,
    required_cols: set[str],
    projected_cols: set[str],
    id_column: str,
    is_synthetic: bool,
    config: IngestionConfig,
    d_lab_lookup: pd.Series,
    cohort_hadm_ids: set[int] | None,
    cohort_subject_ids: set[int] | None,
    warnings_list: list[str],
) -> tuple[pd.DataFrame, dict[str, int], dict[str, Any]]:
    """Shared streaming processor for MIMIC-IV hosp/labevents and synthetic LABEVENTS."""
    _transform = _build_labevents_transform(
        id_column=id_column,
        is_synthetic=is_synthetic,
        config=config,
        d_lab_lookup=d_lab_lookup,
        cohort_hadm_ids=cohort_hadm_ids,
        cohort_subject_ids=cohort_subject_ids,
    )

    return _stream_table_chunks(
        path=path,
        table_label=table_label,
        canonical_table="labevents",
        required_cols=required_cols,
        projected_cols=projected_cols,
        chunk_size=config.chunk_size_for("labevents"),
        allow_empty=True,
        transform_chunk=_transform,
        dedup_subset=["subject_id", "hadm_id", "itemid", "charttime", "valuenum"]
        if config.deduplicate_events
        else None,
        warnings_list=warnings_list,
    )


def _ingest_mimic_iv(
    mimic_iv_dir: Path,
    mimic_iv_note_dir: Path | None = None,
    age_cap: int = 89,
    config: IngestionConfig | None = None,
    stream_heavy_events: bool = False,
) -> ClinicalBundle:
    """Ingest native MIMIC-IV (hosp + icu + dictionary tables) and optional MIMIC-IV-Note."""
    cfg = config or IngestionConfig()
    warnings: list[str] = []
    malformed_values: dict[str, dict[str, int]] = {}
    chunking_summary: dict[str, dict[str, Any]] = {}
    present_tables: list[str] = []
    missing_optional_tables: list[str] = []
    stream_specs: dict[str, Any] = {
        "chartevents": None,
        "labevents": None,
        "diagnoses": None,
        "prescriptions": None,
        "clinical_notes": [],
        "config": cfg,
    }

    patients_path = _resolve_table_path(mimic_iv_dir, "hosp/patients", "patients")
    admissions_path = _resolve_table_path(mimic_iv_dir, "hosp/admissions", "admissions")
    missing_mandatory = [
        name
        for name, p in (("hosp/patients", patients_path), ("hosp/admissions", admissions_path))
        if p is None
    ]
    if missing_mandatory:
        raise FileNotFoundError(
            f"Missing mandatory MIMIC-IV table(s) under {mimic_iv_dir}: {missing_mandatory}"
        )

    assert patients_path is not None and admissions_path is not None
    present_tables.extend(["hosp/patients", "hosp/admissions"])

    def _transform_patients(raw_pat: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
        pat_sub, m_pat_sub = _to_int64_with_malformed_count(raw_pat["subject_id"])
        anchor_age, m_age = _to_int64_with_malformed_count(raw_pat["anchor_age"])
        anchor_year, m_ay = _to_int64_with_malformed_count(raw_pat["anchor_year"])
        if "dod" in raw_pat.columns:
            dod, m_dod = _parse_utc_with_malformed_count(raw_pat["dod"])
        else:
            dod, m_dod = pd.Series(pd.NaT, index=raw_pat.index, dtype="datetime64[ns, UTC]"), 0
        out = pd.DataFrame(
            {
                "subject_id": pat_sub,
                "gender": raw_pat["gender"].astype(str).str.strip(),
                "anchor_age": anchor_age,
                "anchor_year": anchor_year,
                "anchor_year_group": raw_pat.get(
                    "anchor_year_group", pd.Series(pd.NA, index=raw_pat.index)
                ),
                "is_age_89_plus": (anchor_age >= age_cap).fillna(False).astype(bool),
                "dob": pd.Series(pd.NaT, index=raw_pat.index, dtype="datetime64[ns, UTC]"),
                "dod": dod,
                "is_synthetic": False,
                "source_dataset": "mimic_iv",
            }
        )
        return out, {
            "subject_id": m_pat_sub,
            "anchor_age": m_age,
            "anchor_year": m_ay,
            "dod": m_dod,
        }

    patients, pat_malformed, pat_chunk = _stream_table_chunks(
        path=patients_path,
        table_label="hosp/patients",
        canonical_table="patients",
        required_cols=REQUIRED_SOURCE_COLUMNS["mimic_iv"]["patients"],
        projected_cols=PROJECTED_SOURCE_COLUMNS["mimic_iv"]["patients"],
        chunk_size=cfg.chunk_size_for("patients"),
        allow_empty=False,
        transform_chunk=_transform_patients,
        warnings_list=warnings,
    )
    malformed_values["hosp/patients"] = pat_malformed
    chunking_summary["hosp/patients"] = pat_chunk

    def _transform_admissions(raw_adm: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
        adm_sub, m_adm_sub = _to_int64_with_malformed_count(raw_adm["subject_id"])
        adm_hadm, m_adm_hadm = _to_int64_with_malformed_count(raw_adm["hadm_id"])
        admittime, m_admit = _parse_utc_with_malformed_count(raw_adm["admittime"])
        dischtime, m_disch = (
            _parse_utc_with_malformed_count(raw_adm["dischtime"])
            if "dischtime" in raw_adm.columns
            else (pd.Series(pd.NaT, index=raw_adm.index, dtype="datetime64[ns, UTC]"), 0)
        )
        deathtime, m_death = (
            _parse_utc_with_malformed_count(raw_adm["deathtime"])
            if "deathtime" in raw_adm.columns
            else (pd.Series(pd.NaT, index=raw_adm.index, dtype="datetime64[ns, UTC]"), 0)
        )
        out = pd.DataFrame(
            {
                "subject_id": adm_sub,
                "hadm_id": adm_hadm,
                "admittime": admittime,
                "dischtime": dischtime,
                "deathtime": deathtime,
                "admission_type": raw_adm.get(
                    "admission_type", pd.Series("UNKNOWN", index=raw_adm.index)
                ).astype(str),
                "hospital_expire_flag": pd.to_numeric(
                    raw_adm.get("hospital_expire_flag", pd.Series(0, index=raw_adm.index)),
                    errors="coerce",
                )
                .fillna(0)
                .astype(int),
                "is_synthetic": False,
            }
        )
        return out, {
            "subject_id": m_adm_sub,
            "hadm_id": m_adm_hadm,
            "admittime": m_admit,
            "dischtime": m_disch,
            "deathtime": m_death,
        }

    admissions, adm_malformed, adm_chunk = _stream_table_chunks(
        path=admissions_path,
        table_label="hosp/admissions",
        canonical_table="admissions",
        required_cols=REQUIRED_SOURCE_COLUMNS["mimic_iv"]["admissions"],
        projected_cols=PROJECTED_SOURCE_COLUMNS["mimic_iv"]["admissions"],
        chunk_size=cfg.chunk_size_for("admissions"),
        allow_empty=False,
        transform_chunk=_transform_admissions,
        warnings_list=warnings,
    )
    malformed_values["hosp/admissions"] = adm_malformed
    chunking_summary["hosp/admissions"] = adm_chunk

    cohort_subject_ids = {int(s) for s in patients["subject_id"].dropna().tolist()}
    cohort_hadm_ids = {int(h) for h in admissions["hadm_id"].dropna().tolist()}

    # Optional Dictionary tables: d_items, d_labitems, d_icd_diagnoses
    def _transform_dict_items(raw_dict: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
        out = pd.DataFrame(
            {
                "itemid": pd.to_numeric(raw_dict["itemid"], errors="coerce").astype("Int64"),
                "label": raw_dict["label"].astype(str),
                "category": raw_dict.get("category", pd.Series("", index=raw_dict.index)).astype(str),
            }
        )
        return out, {}

    d_items_path = _resolve_table_path(mimic_iv_dir, "icu/d_items", "hosp/d_items", "d_items")
    if d_items_path is not None:
        present_tables.append("icu/d_items")
        d_items, _, d_items_chunk = _stream_table_chunks(
            path=d_items_path,
            table_label="icu/d_items",
            canonical_table=None,
            required_cols=REQUIRED_SOURCE_COLUMNS["mimic_iv"]["d_items"],
            projected_cols=PROJECTED_SOURCE_COLUMNS["mimic_iv"]["d_items"],
            chunk_size=cfg.chunk_size_for("d_items"),
            allow_empty=True,
            transform_chunk=_transform_dict_items,
            warnings_list=warnings,
        )
        chunking_summary["icu/d_items"] = d_items_chunk
        d_items_lookup = (
            d_items.dropna(subset=["itemid"]).drop_duplicates("itemid").set_index("itemid")["label"]
            if not d_items.empty
            else pd.Series(dtype="object")
        )
    else:
        missing_optional_tables.append("icu/d_items")
        d_items = pd.DataFrame(columns=["itemid", "label", "category"])
        d_items_lookup = pd.Series(dtype="object")

    d_labitems_path = _resolve_table_path(mimic_iv_dir, "hosp/d_labitems", "d_labitems")
    if d_labitems_path is not None:
        present_tables.append("hosp/d_labitems")
        d_labitems, _, d_lab_chunk = _stream_table_chunks(
            path=d_labitems_path,
            table_label="hosp/d_labitems",
            canonical_table=None,
            required_cols=REQUIRED_SOURCE_COLUMNS["mimic_iv"]["d_labitems"],
            projected_cols=PROJECTED_SOURCE_COLUMNS["mimic_iv"]["d_labitems"],
            chunk_size=cfg.chunk_size_for("d_labitems"),
            allow_empty=True,
            transform_chunk=_transform_dict_items,
            warnings_list=warnings,
        )
        chunking_summary["hosp/d_labitems"] = d_lab_chunk
        d_lab_lookup = (
            d_labitems.dropna(subset=["itemid"]).drop_duplicates("itemid").set_index("itemid")["label"]
            if not d_labitems.empty
            else pd.Series(dtype="object")
        )
    else:
        missing_optional_tables.append("hosp/d_labitems")
        d_labitems = pd.DataFrame(columns=["itemid", "label", "category"])
        d_lab_lookup = pd.Series(dtype="object")

    d_icd_path = _resolve_table_path(mimic_iv_dir, "hosp/d_icd_diagnoses", "d_icd_diagnoses")
    if d_icd_path is not None:
        present_tables.append("hosp/d_icd_diagnoses")

        def _transform_dicd(raw_dicd: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
            out = pd.DataFrame(
                {
                    "icd_code": raw_dicd["icd_code"].astype(str).str.strip(),
                    "icd_version": pd.to_numeric(
                        raw_dicd.get("icd_version", pd.Series(10, index=raw_dicd.index)),
                        errors="coerce",
                    )
                    .fillna(10)
                    .astype(int),
                    "long_title": raw_dicd["long_title"].astype(str),
                }
            )
            return out, {}

        d_icd_diagnoses, _, d_icd_chunk = _stream_table_chunks(
            path=d_icd_path,
            table_label="hosp/d_icd_diagnoses",
            canonical_table=None,
            required_cols=REQUIRED_SOURCE_COLUMNS["mimic_iv"]["d_icd_diagnoses"],
            projected_cols=PROJECTED_SOURCE_COLUMNS["mimic_iv"]["d_icd_diagnoses"],
            chunk_size=cfg.chunk_size_for("d_icd_diagnoses"),
            allow_empty=True,
            transform_chunk=_transform_dicd,
            warnings_list=warnings,
        )
        chunking_summary["hosp/d_icd_diagnoses"] = d_icd_chunk
    else:
        missing_optional_tables.append("hosp/d_icd_diagnoses")
        d_icd_diagnoses = pd.DataFrame(columns=["icd_code", "icd_version", "long_title"])

    # Optional ICU stays
    icustays_path = _resolve_table_path(mimic_iv_dir, "icu/icustays", "icustays")
    if icustays_path is not None:
        present_tables.append("icu/icustays")

        def _transform_icu(raw_icu: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
            icu_sub, m_icu_sub = _to_int64_with_malformed_count(raw_icu["subject_id"])
            icu_hadm, m_icu_hadm = _to_int64_with_malformed_count(raw_icu["hadm_id"])
            icu_stay, m_icu_stay = _to_int64_with_malformed_count(raw_icu["stay_id"])
            icu_in, m_icu_in = _parse_utc_with_malformed_count(raw_icu["intime"])
            icu_out, m_icu_out = (
                _parse_utc_with_malformed_count(raw_icu["outtime"])
                if "outtime" in raw_icu.columns
                else (pd.Series(pd.NaT, index=raw_icu.index, dtype="datetime64[ns, UTC]"), 0)
            )
            out = pd.DataFrame(
                {
                    "subject_id": icu_sub,
                    "hadm_id": icu_hadm,
                    "stay_id": icu_stay,
                    "first_careunit": raw_icu.get(
                        "first_careunit", pd.Series("", index=raw_icu.index)
                    ).astype(str),
                    "last_careunit": raw_icu.get(
                        "last_careunit", pd.Series("", index=raw_icu.index)
                    ).astype(str),
                    "intime": icu_in,
                    "outtime": icu_out,
                    "los": pd.to_numeric(raw_icu.get("los"), errors="coerce"),
                    "is_synthetic": False,
                }
            )
            return out, {
                "subject_id": m_icu_sub,
                "hadm_id": m_icu_hadm,
                "stay_id": m_icu_stay,
                "intime": m_icu_in,
                "outtime": m_icu_out,
            }

        icustays, icu_malformed, icu_chunk = _stream_table_chunks(
            path=icustays_path,
            table_label="icu/icustays",
            canonical_table="icustays",
            required_cols=REQUIRED_SOURCE_COLUMNS["mimic_iv"]["icustays"],
            projected_cols=PROJECTED_SOURCE_COLUMNS["mimic_iv"]["icustays"],
            chunk_size=cfg.chunk_size_for("icustays"),
            allow_empty=True,
            transform_chunk=_transform_icu,
            warnings_list=warnings,
        )
        malformed_values["icu/icustays"] = icu_malformed
        chunking_summary["icu/icustays"] = icu_chunk
    else:
        missing_optional_tables.append("icu/icustays")
        warnings.append("Optional table icu/icustays not found; proceeding with hospital-only stays.")
        icustays = _empty_canonical("icustays")

    # Optional ICU chartevents (chunked streaming + column projection)
    chart_path = _resolve_table_path(mimic_iv_dir, "icu/chartevents", "chartevents")
    if chart_path is not None:
        present_tables.append("icu/chartevents")
        if stream_heavy_events:
            chartevents = _empty_canonical("chartevents")
            stream_specs["chartevents"] = {
                "path": str(chart_path),
                "table_label": "icu/chartevents",
                "required_cols": sorted(REQUIRED_SOURCE_COLUMNS["mimic_iv"]["chartevents"]),
                "projected_cols": sorted(PROJECTED_SOURCE_COLUMNS["mimic_iv"]["chartevents"]),
                "is_synthetic": False,
                "lookup_map": d_items_lookup.to_dict() if not d_items_lookup.empty else {},
            }
        else:
            chartevents, chart_malformed, chart_chunk = _stream_chartevents_table(
                path=chart_path,
                table_label="icu/chartevents",
                required_cols=REQUIRED_SOURCE_COLUMNS["mimic_iv"]["chartevents"],
                projected_cols=PROJECTED_SOURCE_COLUMNS["mimic_iv"]["chartevents"],
                is_synthetic=False,
                config=cfg,
                d_items_lookup=d_items_lookup,
                cohort_hadm_ids=cohort_hadm_ids,
                warnings_list=warnings,
            )
            malformed_values["icu/chartevents"] = chart_malformed
            chunking_summary["icu/chartevents"] = chart_chunk
    else:
        missing_optional_tables.append("icu/chartevents")
        warnings.append(
            "Optional table icu/chartevents not found; hospital admissions without ICU chartevents supported."
        )
        chartevents = _empty_canonical("chartevents")

    # Optional hosp/labevents (chunked streaming + column projection)
    lab_path = _resolve_table_path(mimic_iv_dir, "hosp/labevents", "labevents")
    if lab_path is not None:
        present_tables.append("hosp/labevents")
        if stream_heavy_events:
            labevents = _empty_canonical("labevents")
            stream_specs["labevents"] = {
                "path": str(lab_path),
                "table_label": "hosp/labevents",
                "required_cols": sorted(REQUIRED_SOURCE_COLUMNS["mimic_iv"]["labevents"]),
                "projected_cols": sorted(PROJECTED_SOURCE_COLUMNS["mimic_iv"]["labevents"]),
                "id_column": "labevent_id",
                "is_synthetic": False,
                "lookup_map": d_lab_lookup.to_dict() if not d_lab_lookup.empty else {},
            }
        else:
            labevents, lab_malformed, lab_chunk = _stream_labevents_table(
                path=lab_path,
                table_label="hosp/labevents",
                required_cols=REQUIRED_SOURCE_COLUMNS["mimic_iv"]["labevents"],
                projected_cols=PROJECTED_SOURCE_COLUMNS["mimic_iv"]["labevents"],
                id_column="labevent_id",
                is_synthetic=False,
                config=cfg,
                d_lab_lookup=d_lab_lookup,
                cohort_hadm_ids=cohort_hadm_ids,
                cohort_subject_ids=cohort_subject_ids,
                warnings_list=warnings,
            )
            malformed_values["hosp/labevents"] = lab_malformed
            chunking_summary["hosp/labevents"] = lab_chunk
    else:
        missing_optional_tables.append("hosp/labevents")
        labevents = _empty_canonical("labevents")

    # Optional hosp/diagnoses_icd
    diag_path = _resolve_table_path(mimic_iv_dir, "hosp/diagnoses_icd", "diagnoses_icd")
    if diag_path is not None:
        present_tables.append("hosp/diagnoses_icd")
        title_map = (
            d_icd_diagnoses.drop_duplicates(["icd_code", "icd_version"])
            if not d_icd_diagnoses.empty
            else pd.DataFrame(columns=["icd_code", "icd_version", "long_title"])
        )
        if stream_heavy_events:
            diagnoses = _empty_canonical("diagnoses")
            stream_specs["diagnoses"] = {
                "source_kind": "mimic_iv",
                "path": str(diag_path),
                "table_label": "hosp/diagnoses_icd",
                "required_cols": sorted(REQUIRED_SOURCE_COLUMNS["mimic_iv"]["diagnoses_icd"]),
                "projected_cols": sorted(PROJECTED_SOURCE_COLUMNS["mimic_iv"]["diagnoses_icd"]),
                "is_synthetic": False,
                "title_lookup": (
                    title_map.set_index(["icd_code", "icd_version"])["long_title"].to_dict()
                    if not title_map.empty
                    else {}
                ),
            }
        else:

            def _transform_diag(raw_diag: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
                d_sub, m_d_sub = _to_int64_with_malformed_count(raw_diag["subject_id"])
                d_hadm, m_d_hadm = _to_int64_with_malformed_count(raw_diag["hadm_id"])
                icd_code = raw_diag["icd_code"].astype(str).str.strip()
                icd_ver = (
                    pd.to_numeric(raw_diag.get("icd_version", 10), errors="coerce")
                    .fillna(10)
                    .astype(int)
                )
                rec_time, m_d_time = (
                    _parse_utc_with_malformed_count(raw_diag["recorded_time"])
                    if "recorded_time" in raw_diag.columns
                    else (pd.Series(pd.NaT, index=raw_diag.index, dtype="datetime64[ns, UTC]"), 0)
                )
                out = pd.DataFrame(
                    {
                        "subject_id": d_sub,
                        "hadm_id": d_hadm,
                        "seq_num": pd.to_numeric(raw_diag.get("seq_num", 1), errors="coerce")
                        .fillna(1)
                        .astype(int),
                        "icd_code": icd_code,
                        "icd_version": icd_ver,
                        "icd_title": pd.Series(pd.NA, index=raw_diag.index),
                        "recorded_time": rec_time,
                        "is_billing_code": raw_diag["is_billing_code"].astype(bool)
                        if "is_billing_code" in raw_diag.columns
                        else True,
                        "is_synthetic": False,
                    }
                )
                if not title_map.empty:
                    out = out.drop(columns=["icd_title"]).merge(
                        title_map.rename(columns={"long_title": "icd_title"}),
                        on=["icd_code", "icd_version"],
                        how="left",
                    )
                return out, {
                    "subject_id": m_d_sub,
                    "hadm_id": m_d_hadm,
                    "recorded_time": m_d_time,
                }

            diagnoses, diag_malformed, diag_chunk = _stream_table_chunks(
                path=diag_path,
                table_label="hosp/diagnoses_icd",
                canonical_table="diagnoses",
                required_cols=REQUIRED_SOURCE_COLUMNS["mimic_iv"]["diagnoses_icd"],
                projected_cols=PROJECTED_SOURCE_COLUMNS["mimic_iv"]["diagnoses_icd"],
                chunk_size=cfg.chunk_size_for("diagnoses_icd"),
                allow_empty=True,
                transform_chunk=_transform_diag,
                warnings_list=warnings,
            )
            malformed_values["hosp/diagnoses_icd"] = diag_malformed
            chunking_summary["hosp/diagnoses_icd"] = diag_chunk
    else:
        missing_optional_tables.append("hosp/diagnoses_icd")
        diagnoses = _empty_canonical("diagnoses")

    # Optional hosp/prescriptions
    rx_path = _resolve_table_path(mimic_iv_dir, "hosp/prescriptions", "prescriptions")
    if rx_path is not None:
        present_tables.append("hosp/prescriptions")
        if stream_heavy_events:
            prescriptions = _empty_canonical("prescriptions")
            stream_specs["prescriptions"] = {
                "source_kind": "mimic_iv",
                "path": str(rx_path),
                "table_label": "hosp/prescriptions",
                "required_cols": sorted(REQUIRED_SOURCE_COLUMNS["mimic_iv"]["prescriptions"]),
                "projected_cols": sorted(PROJECTED_SOURCE_COLUMNS["mimic_iv"]["prescriptions"]),
                "is_synthetic": False,
            }
        else:

            def _transform_rx(raw_rx: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
                r_sub, m_r_sub = _to_int64_with_malformed_count(raw_rx["subject_id"])
                r_hadm, m_r_hadm = _to_int64_with_malformed_count(raw_rx["hadm_id"])
                r_start, m_r_start = _parse_utc_with_malformed_count(raw_rx["starttime"])
                r_stop, m_r_stop = (
                    _parse_utc_with_malformed_count(raw_rx["stoptime"])
                    if "stoptime" in raw_rx.columns
                    else (pd.Series(pd.NaT, index=raw_rx.index, dtype="datetime64[ns, UTC]"), 0)
                )
                out = pd.DataFrame(
                    {
                        "subject_id": r_sub,
                        "hadm_id": r_hadm,
                        "starttime": r_start,
                        "stoptime": r_stop,
                        "drug": raw_rx["drug"].astype(str).str.strip(),
                        "dose_val_rx": raw_rx.get("dose_val_rx", pd.Series(pd.NA, index=raw_rx.index)),
                        "dose_unit_rx": raw_rx.get("dose_unit_rx", pd.Series(pd.NA, index=raw_rx.index)),
                        "route": raw_rx.get("route", pd.Series(pd.NA, index=raw_rx.index)),
                        "is_historical": raw_rx["is_historical"].astype(bool)
                        if "is_historical" in raw_rx.columns
                        else False,
                        "is_synthetic": False,
                    }
                )
                return out, {
                    "subject_id": m_r_sub,
                    "hadm_id": m_r_hadm,
                    "starttime": m_r_start,
                    "stoptime": m_r_stop,
                }

            prescriptions, rx_malformed, rx_chunk = _stream_table_chunks(
                path=rx_path,
                table_label="hosp/prescriptions",
                canonical_table="prescriptions",
                required_cols=REQUIRED_SOURCE_COLUMNS["mimic_iv"]["prescriptions"],
                projected_cols=PROJECTED_SOURCE_COLUMNS["mimic_iv"]["prescriptions"],
                chunk_size=cfg.chunk_size_for("prescriptions"),
                allow_empty=True,
                transform_chunk=_transform_rx,
                warnings_list=warnings,
            )
            malformed_values["hosp/prescriptions"] = rx_malformed
            chunking_summary["hosp/prescriptions"] = rx_chunk
    else:
        missing_optional_tables.append("hosp/prescriptions")
        prescriptions = _empty_canonical("prescriptions")

    # Optional MIMIC-IV-Note module
    note_frames: list[pd.DataFrame] = []
    note_roots = [mimic_iv_dir / "note", mimic_iv_dir]
    if mimic_iv_note_dir is not None:
        note_roots = [mimic_iv_note_dir / "note", mimic_iv_note_dir, *note_roots]

    seen_note_paths: set[Path] = set()
    for root in note_roots:
        if not root.exists():
            continue
        for stem, default_type, is_disch in (
            ("discharge", "DS", True),
            ("radiology", "RR", False),
        ):
            npath = _resolve_table_path(root, stem)
            if npath is None or npath in seen_note_paths:
                continue
            seen_note_paths.add(npath)
            present_tables.append(f"note/{stem}")

            def _make_note_transform(
                _stem: str, _default_type: str, _is_disch: bool
            ) -> Callable[[pd.DataFrame, int], tuple[pd.DataFrame, dict[str, int]]]:
                def _transform_note(raw_note: pd.DataFrame, row_offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
                    n_sub, m_n_sub = _to_int64_with_malformed_count(raw_note["subject_id"])
                    n_hadm, m_n_hadm = _to_int64_with_malformed_count(raw_note["hadm_id"])
                    n_time, m_n_time = _parse_utc_with_malformed_count(raw_note["charttime"])
                    note_type_series = (
                        raw_note["note_type"].astype(str)
                        if "note_type" in raw_note.columns
                        else pd.Series(_default_type, index=raw_note.index)
                    )
                    note_ids = (
                        raw_note["note_id"].astype(str)
                        if "note_id" in raw_note.columns
                        else pd.Series(
                            [f"{_stem}_{i}" for i in range(row_offset + 1, row_offset + 1 + len(raw_note))],
                            index=raw_note.index,
                        )
                    )
                    out = pd.DataFrame(
                        {
                            "note_id": note_ids,
                            "subject_id": n_sub,
                            "hadm_id": n_hadm,
                            "note_type": note_type_series,
                            "charttime": n_time,
                            "text": raw_note["text"].fillna("").astype(str),
                            "is_discharge_summary": _is_disch
                            | note_type_series.str.upper().isin(
                                {"DS", "DISCHARGE", "DISCHARGE SUMMARY"}
                            ),
                            "is_synthetic": False,
                        }
                    )
                    return out, {
                        "subject_id": m_n_sub,
                        "hadm_id": m_n_hadm,
                        "charttime": m_n_time,
                    }

                return _transform_note

            if stream_heavy_events:
                stream_specs["clinical_notes"].append(
                    {
                        "source_kind": "mimic_iv",
                        "path": str(npath),
                        "table_label": f"note/{stem}",
                        "stem": stem,
                        "default_type": default_type,
                        "is_disch": is_disch,
                        "required_cols": sorted(REQUIRED_SOURCE_COLUMNS["mimic_iv"]["note"]),
                        "projected_cols": sorted(PROJECTED_SOURCE_COLUMNS["mimic_iv"]["note"]),
                        "is_synthetic": False,
                    }
                )
            else:
                note_df, note_malformed, note_chunk = _stream_table_chunks(
                    path=npath,
                    table_label=f"note/{stem}",
                    canonical_table="clinical_notes",
                    required_cols=REQUIRED_SOURCE_COLUMNS["mimic_iv"]["note"],
                    projected_cols=PROJECTED_SOURCE_COLUMNS["mimic_iv"]["note"],
                    chunk_size=cfg.chunk_size_for("clinical_notes"),
                    allow_empty=True,
                    transform_chunk=_make_note_transform(stem, default_type, is_disch),
                    warnings_list=warnings,
                )
                malformed_values[f"note/{stem}"] = note_malformed
                chunking_summary[f"note/{stem}"] = note_chunk
                if not note_df.empty:
                    note_frames.append(note_df)

    if stream_heavy_events:
        clinical_notes = _empty_canonical("clinical_notes")
        if not stream_specs["clinical_notes"]:
            missing_optional_tables.append("note/discharge|radiology")
            warnings.append("Optional MIMIC-IV-Note tables not found; proceeding without clinical notes.")
    elif note_frames:
        clinical_notes = (
            note_frames[0] if len(note_frames) == 1 else pd.concat(note_frames, ignore_index=True)
        )
    else:
        missing_optional_tables.append("note/discharge|radiology")
        warnings.append("Optional MIMIC-IV-Note tables not found; proceeding without clinical notes.")
        clinical_notes = _empty_canonical("clinical_notes")

    raw_row_counts = {
        "patients": int(len(patients)),
        "admissions": int(len(admissions)),
        "icustays": int(len(icustays)),
        "chartevents": int(len(chartevents)),
        "labevents": int(len(labevents)),
        "clinical_notes": int(len(clinical_notes)),
        "diagnoses": int(len(diagnoses)),
        "prescriptions": int(len(prescriptions)),
    }

    return ClinicalBundle(
        patients=patients,
        admissions=admissions,
        icustays=icustays,
        chartevents=chartevents,
        labevents=labevents,
        clinical_notes=clinical_notes,
        diagnoses=diagnoses,
        prescriptions=prescriptions,
        d_items=d_items,
        d_labitems=d_labitems,
        d_icd_diagnoses=d_icd_diagnoses,
        metadata={
            "data_source": "mimic_iv",
            "source_dataset": "mimic_iv",
            "is_synthetic": False,
            "timestamp_timezone": "UTC",
            "present_tables": present_tables,
            "missing_optional_tables": missing_optional_tables,
            "icustays_available": not icustays.empty,
            "chartevents_available": (stream_specs["chartevents"] is not None) if stream_heavy_events else (not chartevents.empty),
            "notes_available": bool(stream_specs["clinical_notes"]) if stream_heavy_events else (not clinical_notes.empty),
            "stream_heavy_events": bool(stream_heavy_events),
            "stream_specs": stream_specs if stream_heavy_events else None,
            "raw_row_counts": raw_row_counts,
            "malformed_values": malformed_values,
            "chunking_summary": chunking_summary,
            "ingestion_config": {
                "chunk_size": cfg.chunk_size,
                "chartevents_chunk_size": cfg.chunk_size_for("chartevents"),
                "labevents_chunk_size": cfg.chunk_size_for("labevents"),
                "filter_to_cohort_hadm_ids": cfg.filter_to_cohort_hadm_ids,
                "deduplicate_events": cfg.deduplicate_events,
            },
            "warnings": warnings,
            "source_dir": str(mimic_iv_dir),
            "note_dir": str(mimic_iv_note_dir) if mimic_iv_note_dir else None,
        },
    )


def _ingest_synthetic_compat(
    synthetic_dir: Path,
    config: IngestionConfig | None = None,
    stream_heavy_events: bool = False,
) -> ClinicalBundle:
    """Ingest Phase 5A synthetic MIMIC-III-compatible CSV/CSV.GZ fixtures via chunked streaming."""
    cfg = config or IngestionConfig()
    warnings: list[str] = []
    malformed_values: dict[str, dict[str, int]] = {}
    chunking_summary: dict[str, dict[str, Any]] = {}
    present_tables: list[str] = []
    missing_optional_tables: list[str] = []
    stream_specs: dict[str, Any] = {
        "chartevents": None,
        "labevents": None,
        "diagnoses": None,
        "prescriptions": None,
        "clinical_notes": [],
        "config": cfg,
    }

    patients_path = _resolve_table_path(synthetic_dir, "PATIENTS", "patients")
    admissions_path = _resolve_table_path(synthetic_dir, "ADMISSIONS", "admissions")
    if patients_path is None or admissions_path is None:
        raise FileNotFoundError(
            f"Missing mandatory synthetic CSVs (PATIENTS.csv / ADMISSIONS.csv) under {synthetic_dir}."
        )
    present_tables.extend(["PATIENTS.csv", "ADMISSIONS.csv"])

    def _transform_pat(raw_pat: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
        p_sub, m_p_sub = _to_int64_with_malformed_count(raw_pat["subject_id"])
        dob, m_dob = _parse_utc_with_malformed_count(raw_pat["dob"])
        dod, m_dod = (
            _parse_utc_with_malformed_count(raw_pat["dod"])
            if "dod" in raw_pat.columns
            else (pd.Series(pd.NaT, index=raw_pat.index, dtype="datetime64[ns, UTC]"), 0)
        )
        out = pd.DataFrame(
            {
                "subject_id": p_sub,
                "gender": raw_pat["gender"].astype(str).str.strip(),
                "anchor_age": pd.Series(pd.NA, index=raw_pat.index, dtype="Int64"),
                "anchor_year": pd.Series(pd.NA, index=raw_pat.index, dtype="Int64"),
                "anchor_year_group": pd.Series(pd.NA, index=raw_pat.index),
                "is_age_89_plus": False,
                "dob": dob,
                "dod": dod,
                "is_synthetic": raw_pat["is_synthetic"].astype(bool)
                if "is_synthetic" in raw_pat.columns
                else True,
                "source_dataset": "synthetic_mimic_iii_compat",
            }
        )
        return out, {"subject_id": m_p_sub, "dob": m_dob, "dod": m_dod}

    patients, pat_m, pat_chunk = _stream_table_chunks(
        path=patients_path,
        table_label="PATIENTS.csv",
        canonical_table="patients",
        required_cols=REQUIRED_SOURCE_COLUMNS["synthetic"]["patients"],
        projected_cols=PROJECTED_SOURCE_COLUMNS["synthetic"]["patients"],
        chunk_size=cfg.chunk_size_for("patients"),
        allow_empty=False,
        transform_chunk=_transform_pat,
        warnings_list=warnings,
    )
    malformed_values["PATIENTS.csv"] = pat_m
    chunking_summary["PATIENTS.csv"] = pat_chunk

    def _transform_adm(raw_adm: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
        a_sub, m_a_sub = _to_int64_with_malformed_count(raw_adm["subject_id"])
        a_hadm, m_a_hadm = _to_int64_with_malformed_count(raw_adm["hadm_id"])
        admittime, m_admit = _parse_utc_with_malformed_count(raw_adm["admittime"])
        dischtime, m_disch = (
            _parse_utc_with_malformed_count(raw_adm["dischtime"])
            if "dischtime" in raw_adm.columns
            else (pd.Series(pd.NaT, index=raw_adm.index, dtype="datetime64[ns, UTC]"), 0)
        )
        deathtime, m_death = (
            _parse_utc_with_malformed_count(raw_adm["deathtime"])
            if "deathtime" in raw_adm.columns
            else (pd.Series(pd.NaT, index=raw_adm.index, dtype="datetime64[ns, UTC]"), 0)
        )
        out = pd.DataFrame(
            {
                "subject_id": a_sub,
                "hadm_id": a_hadm,
                "admittime": admittime,
                "dischtime": dischtime,
                "deathtime": deathtime,
                "admission_type": raw_adm.get(
                    "admission_type", pd.Series("EMERGENCY", index=raw_adm.index)
                ).astype(str),
                "hospital_expire_flag": pd.to_numeric(
                    raw_adm.get("hospital_expire_flag", pd.Series(0, index=raw_adm.index)),
                    errors="coerce",
                )
                .fillna(0)
                .astype(int),
                "is_synthetic": True,
            }
        )
        return out, {
            "subject_id": m_a_sub,
            "hadm_id": m_a_hadm,
            "admittime": m_admit,
            "dischtime": m_disch,
            "deathtime": m_death,
        }

    admissions, adm_m, adm_chunk = _stream_table_chunks(
        path=admissions_path,
        table_label="ADMISSIONS.csv",
        canonical_table="admissions",
        required_cols=REQUIRED_SOURCE_COLUMNS["synthetic"]["admissions"],
        projected_cols=PROJECTED_SOURCE_COLUMNS["synthetic"]["admissions"],
        chunk_size=cfg.chunk_size_for("admissions"),
        allow_empty=False,
        transform_chunk=_transform_adm,
        warnings_list=warnings,
    )
    malformed_values["ADMISSIONS.csv"] = adm_m
    chunking_summary["ADMISSIONS.csv"] = adm_chunk

    cohort_subject_ids = {int(s) for s in patients["subject_id"].dropna().tolist()}
    cohort_hadm_ids = {int(h) for h in admissions["hadm_id"].dropna().tolist()}

    chart_path = _resolve_table_path(synthetic_dir, "CHARTEVENTS", "chartevents")
    if chart_path is not None:
        present_tables.append("CHARTEVENTS.csv")
        if stream_heavy_events:
            chartevents = _empty_canonical("chartevents")
            stream_specs["chartevents"] = {
                "path": str(chart_path),
                "table_label": "CHARTEVENTS.csv",
                "required_cols": sorted(REQUIRED_SOURCE_COLUMNS["synthetic"]["chartevents"]),
                "projected_cols": sorted(PROJECTED_SOURCE_COLUMNS["synthetic"]["chartevents"]),
                "is_synthetic": True,
                "lookup_map": {},
            }
        else:
            chartevents, c_m, c_chunk = _stream_chartevents_table(
                path=chart_path,
                table_label="CHARTEVENTS.csv",
                required_cols=REQUIRED_SOURCE_COLUMNS["synthetic"]["chartevents"],
                projected_cols=PROJECTED_SOURCE_COLUMNS["synthetic"]["chartevents"],
                is_synthetic=True,
                config=cfg,
                d_items_lookup=pd.Series(dtype="object"),
                cohort_hadm_ids=cohort_hadm_ids,
                warnings_list=warnings,
            )
            malformed_values["CHARTEVENTS.csv"] = c_m
            chunking_summary["CHARTEVENTS.csv"] = c_chunk
    else:
        missing_optional_tables.append("CHARTEVENTS.csv")
        chartevents = _empty_canonical("chartevents")

    lab_path = _resolve_table_path(synthetic_dir, "LABEVENTS", "labevents")
    if lab_path is not None:
        present_tables.append("LABEVENTS.csv")
        if stream_heavy_events:
            labevents = _empty_canonical("labevents")
            stream_specs["labevents"] = {
                "path": str(lab_path),
                "table_label": "LABEVENTS.csv",
                "required_cols": sorted(REQUIRED_SOURCE_COLUMNS["synthetic"]["labevents"]),
                "projected_cols": sorted(PROJECTED_SOURCE_COLUMNS["synthetic"]["labevents"]),
                "id_column": "row_id",
                "is_synthetic": True,
                "lookup_map": {},
            }
        else:
            labevents, l_m, l_chunk = _stream_labevents_table(
                path=lab_path,
                table_label="LABEVENTS.csv",
                required_cols=REQUIRED_SOURCE_COLUMNS["synthetic"]["labevents"],
                projected_cols=PROJECTED_SOURCE_COLUMNS["synthetic"]["labevents"],
                id_column="row_id",
                is_synthetic=True,
                config=cfg,
                d_lab_lookup=pd.Series(dtype="object"),
                cohort_hadm_ids=cohort_hadm_ids,
                cohort_subject_ids=cohort_subject_ids,
                warnings_list=warnings,
            )
            malformed_values["LABEVENTS.csv"] = l_m
            chunking_summary["LABEVENTS.csv"] = l_chunk
    else:
        missing_optional_tables.append("LABEVENTS.csv")
        labevents = _empty_canonical("labevents")

    note_path = _resolve_table_path(synthetic_dir, "NOTEEVENTS", "noteevents")
    if note_path is not None:
        present_tables.append("NOTEEVENTS.csv")
        if stream_heavy_events:
            clinical_notes = _empty_canonical("clinical_notes")
            stream_specs["clinical_notes"].append(
                {
                    "source_kind": "synthetic",
                    "path": str(note_path),
                    "table_label": "NOTEEVENTS.csv",
                    "required_cols": sorted(REQUIRED_SOURCE_COLUMNS["synthetic"]["noteevents"]),
                    "projected_cols": sorted(PROJECTED_SOURCE_COLUMNS["synthetic"]["noteevents"]),
                    "is_synthetic": True,
                }
            )
        else:

            def _transform_note(raw_note: pd.DataFrame, row_offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
                n_sub, m_n_sub = _to_int64_with_malformed_count(raw_note["subject_id"])
                n_hadm, m_n_hadm = _to_int64_with_malformed_count(raw_note["hadm_id"])
                n_time, m_n_time = _parse_utc_with_malformed_count(raw_note["charttime"])
                note_ids = (
                    raw_note["row_id"].astype(str)
                    if "row_id" in raw_note.columns
                    else pd.Series(
                        [str(i) for i in range(row_offset + 1, row_offset + 1 + len(raw_note))],
                        index=raw_note.index,
                    )
                )
                out = pd.DataFrame(
                    {
                        "note_id": note_ids,
                        "subject_id": n_sub,
                        "hadm_id": n_hadm,
                        "note_type": raw_note.get(
                            "category", pd.Series("Note", index=raw_note.index)
                        ).astype(str),
                        "charttime": n_time,
                        "text": raw_note["text"].fillna("").astype(str),
                        "is_discharge_summary": pd.to_numeric(
                            raw_note.get("is_discharge_summary", 0), errors="coerce"
                        )
                        .fillna(0)
                        .astype(int)
                        .astype(bool),
                        "is_synthetic": True,
                    }
                )
                return out, {
                    "subject_id": m_n_sub,
                    "hadm_id": m_n_hadm,
                    "charttime": m_n_time,
                }

            clinical_notes, n_m, n_chunk = _stream_table_chunks(
                path=note_path,
                table_label="NOTEEVENTS.csv",
                canonical_table="clinical_notes",
                required_cols=REQUIRED_SOURCE_COLUMNS["synthetic"]["noteevents"],
                projected_cols=PROJECTED_SOURCE_COLUMNS["synthetic"]["noteevents"],
                chunk_size=cfg.chunk_size_for("clinical_notes"),
                allow_empty=True,
                transform_chunk=_transform_note,
                warnings_list=warnings,
            )
            malformed_values["NOTEEVENTS.csv"] = n_m
            chunking_summary["NOTEEVENTS.csv"] = n_chunk
    else:
        missing_optional_tables.append("NOTEEVENTS.csv")
        clinical_notes = _empty_canonical("clinical_notes")

    diag_path = _resolve_table_path(synthetic_dir, "DIAGNOSES_ICD", "diagnoses_icd")
    if diag_path is not None:
        present_tables.append("DIAGNOSES_ICD.csv")
        if stream_heavy_events:
            diagnoses = _empty_canonical("diagnoses")
            stream_specs["diagnoses"] = {
                "source_kind": "synthetic",
                "path": str(diag_path),
                "table_label": "DIAGNOSES_ICD.csv",
                "required_cols": sorted(REQUIRED_SOURCE_COLUMNS["synthetic"]["diagnoses_icd"]),
                "projected_cols": sorted(PROJECTED_SOURCE_COLUMNS["synthetic"]["diagnoses_icd"]),
                "is_synthetic": True,
                "title_lookup": {},
            }
        else:

            def _transform_diag(raw_diag: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
                d_sub, m_d_sub = _to_int64_with_malformed_count(raw_diag["subject_id"])
                d_hadm, m_d_hadm = _to_int64_with_malformed_count(raw_diag["hadm_id"])
                d_time, m_d_time = (
                    _parse_utc_with_malformed_count(raw_diag["recorded_time"])
                    if "recorded_time" in raw_diag.columns
                    else (pd.Series(pd.NaT, index=raw_diag.index, dtype="datetime64[ns, UTC]"), 0)
                )
                out = pd.DataFrame(
                    {
                        "subject_id": d_sub,
                        "hadm_id": d_hadm,
                        "seq_num": pd.to_numeric(raw_diag.get("seq_num", 1), errors="coerce")
                        .fillna(1)
                        .astype(int),
                        "icd_code": raw_diag["icd9_code"].astype(str).str.strip(),
                        "icd_version": 9,
                        "icd_title": pd.Series(pd.NA, index=raw_diag.index),
                        "recorded_time": d_time,
                        "is_billing_code": pd.to_numeric(
                            raw_diag.get("is_billing_code", 1), errors="coerce"
                        )
                        .fillna(1)
                        .astype(int)
                        .astype(bool),
                        "is_synthetic": True,
                    }
                )
                return out, {
                    "subject_id": m_d_sub,
                    "hadm_id": m_d_hadm,
                    "recorded_time": m_d_time,
                }

            diagnoses, d_m, d_chunk = _stream_table_chunks(
                path=diag_path,
                table_label="DIAGNOSES_ICD.csv",
                canonical_table="diagnoses",
                required_cols=REQUIRED_SOURCE_COLUMNS["synthetic"]["diagnoses_icd"],
                projected_cols=PROJECTED_SOURCE_COLUMNS["synthetic"]["diagnoses_icd"],
                chunk_size=cfg.chunk_size_for("diagnoses_icd"),
                allow_empty=True,
                transform_chunk=_transform_diag,
                warnings_list=warnings,
            )
            malformed_values["DIAGNOSES_ICD.csv"] = d_m
            chunking_summary["DIAGNOSES_ICD.csv"] = d_chunk
    else:
        missing_optional_tables.append("DIAGNOSES_ICD.csv")
        diagnoses = _empty_canonical("diagnoses")

    rx_path = _resolve_table_path(synthetic_dir, "PRESCRIPTIONS", "prescriptions")
    if rx_path is not None:
        present_tables.append("PRESCRIPTIONS.csv")
        if stream_heavy_events:
            prescriptions = _empty_canonical("prescriptions")
            stream_specs["prescriptions"] = {
                "source_kind": "synthetic",
                "path": str(rx_path),
                "table_label": "PRESCRIPTIONS.csv",
                "required_cols": sorted(REQUIRED_SOURCE_COLUMNS["synthetic"]["prescriptions"]),
                "projected_cols": sorted(PROJECTED_SOURCE_COLUMNS["synthetic"]["prescriptions"]),
                "is_synthetic": True,
            }
        else:

            def _transform_rx(raw_rx: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
                r_sub, m_r_sub = _to_int64_with_malformed_count(raw_rx["subject_id"])
                r_hadm, m_r_hadm = _to_int64_with_malformed_count(raw_rx["hadm_id"])
                r_start, m_r_start = _parse_utc_with_malformed_count(raw_rx["startdate"])
                r_stop, m_r_stop = (
                    _parse_utc_with_malformed_count(raw_rx["enddate"])
                    if "enddate" in raw_rx.columns
                    else (pd.Series(pd.NaT, index=raw_rx.index, dtype="datetime64[ns, UTC]"), 0)
                )
                out = pd.DataFrame(
                    {
                        "subject_id": r_sub,
                        "hadm_id": r_hadm,
                        "starttime": r_start,
                        "stoptime": r_stop,
                        "drug": raw_rx["drug"].astype(str).str.strip(),
                        "dose_val_rx": raw_rx.get("dose_val_rx", pd.Series(pd.NA, index=raw_rx.index)),
                        "dose_unit_rx": raw_rx.get("dose_unit_rx", pd.Series(pd.NA, index=raw_rx.index)),
                        "route": raw_rx.get("route", pd.Series(pd.NA, index=raw_rx.index)),
                        "is_historical": pd.to_numeric(
                            raw_rx.get("is_historical", 0), errors="coerce"
                        )
                        .fillna(0)
                        .astype(int)
                        .astype(bool),
                        "is_synthetic": True,
                    }
                )
                return out, {
                    "subject_id": m_r_sub,
                    "hadm_id": m_r_hadm,
                    "starttime": m_r_start,
                    "stoptime": m_r_stop,
                }

            prescriptions, r_m, r_chunk = _stream_table_chunks(
                path=rx_path,
                table_label="PRESCRIPTIONS.csv",
                canonical_table="prescriptions",
                required_cols=REQUIRED_SOURCE_COLUMNS["synthetic"]["prescriptions"],
                projected_cols=PROJECTED_SOURCE_COLUMNS["synthetic"]["prescriptions"],
                chunk_size=cfg.chunk_size_for("prescriptions"),
                allow_empty=True,
                transform_chunk=_transform_rx,
                warnings_list=warnings,
            )
            malformed_values["PRESCRIPTIONS.csv"] = r_m
            chunking_summary["PRESCRIPTIONS.csv"] = r_chunk
    else:
        missing_optional_tables.append("PRESCRIPTIONS.csv")
        prescriptions = _empty_canonical("prescriptions")

    missing_optional_tables.append("icu/icustays (synthetic Phase 5A fixture)")
    warnings.append(
        "Synthetic Phase 5A fixtures ingested (MIMIC-III-compatible test data, NOT MIMIC-IV)."
    )

    raw_row_counts = {
        "patients": int(len(patients)),
        "admissions": int(len(admissions)),
        "icustays": 0,
        "chartevents": int(len(chartevents)),
        "labevents": int(len(labevents)),
        "clinical_notes": int(len(clinical_notes)),
        "diagnoses": int(len(diagnoses)),
        "prescriptions": int(len(prescriptions)),
    }

    return ClinicalBundle(
        patients=patients,
        admissions=admissions,
        icustays=_empty_canonical("icustays"),
        chartevents=chartevents,
        labevents=labevents,
        clinical_notes=clinical_notes,
        diagnoses=diagnoses,
        prescriptions=prescriptions,
        metadata={
            "data_source": "synthetic",
            "source_dataset": "synthetic_mimic_iii_compat",
            "is_synthetic": True,
            "timestamp_timezone": "UTC",
            "present_tables": present_tables,
            "missing_optional_tables": missing_optional_tables,
            "icustays_available": False,
            "chartevents_available": (stream_specs["chartevents"] is not None) if stream_heavy_events else (not chartevents.empty),
            "notes_available": bool(stream_specs["clinical_notes"]) if stream_heavy_events else (not clinical_notes.empty),
            "stream_heavy_events": bool(stream_heavy_events),
            "stream_specs": stream_specs if stream_heavy_events else None,
            "raw_row_counts": raw_row_counts,
            "malformed_values": malformed_values,
            "chunking_summary": chunking_summary,
            "ingestion_config": {
                "chunk_size": cfg.chunk_size,
                "chartevents_chunk_size": cfg.chunk_size_for("chartevents"),
                "labevents_chunk_size": cfg.chunk_size_for("labevents"),
                "filter_to_cohort_hadm_ids": cfg.filter_to_cohort_hadm_ids,
                "deduplicate_events": cfg.deduplicate_events,
            },
            "warnings": warnings,
            "source_dir": str(synthetic_dir),
            "note_dir": None,
        },
    )


def ingest_clinical_data(
    data_source: str,
    source_dir: Path,
    note_dir: Path | None = None,
    age_cap: int = 89,
    *,
    chunk_size: int | None = None,
    ingestion_config: IngestionConfig | None = None,
    stream_heavy_events: bool = False,
) -> ClinicalBundle:
    """Ingest clinical tables via memory-bounded chunked streaming."""
    normalized = data_source.strip().lower()
    cfg = ingestion_config or (
        IngestionConfig(chunk_size=chunk_size) if chunk_size is not None else IngestionConfig()
    )
    if normalized == "mimic_iv":
        return _ingest_mimic_iv(
            mimic_iv_dir=Path(source_dir),
            mimic_iv_note_dir=Path(note_dir) if note_dir is not None else None,
            age_cap=age_cap,
            config=cfg,
            stream_heavy_events=stream_heavy_events,
        )
    if normalized in ("synthetic", "mimic_iii"):
        bundle = _ingest_synthetic_compat(
            Path(source_dir),
            config=cfg,
            stream_heavy_events=stream_heavy_events,
        )
        if normalized == "mimic_iii":
            bundle.metadata["data_source"] = "mimic_iii"
            bundle.metadata["is_synthetic"] = False
            if bundle.metadata.get("stream_specs"):
                specs = bundle.metadata["stream_specs"]
                for k in ("chartevents", "labevents", "diagnoses", "prescriptions"):
                    if specs.get(k) is not None:
                        specs[k]["is_synthetic"] = False
                for nspec in specs.get("clinical_notes") or []:
                    nspec["is_synthetic"] = False
        return bundle
    raise ValueError(f"Unsupported data_source: {data_source!r}")


def iter_event_table_chunks(
    bundle: ClinicalBundle,
    table_name: str,
    *,
    cohort_hadm_ids: set[int] | None = None,
    cohort_subject_ids: set[int] | None = None,
    allowed_itemids: frozenset[int] | None = None,
    chunk_size_override: int | None = None,
):
    """Stream canonical chunks for chartevents, labevents, clinical_notes, diagnoses, or prescriptions."""
    if table_name not in ("chartevents", "labevents", "clinical_notes", "diagnoses", "prescriptions"):
        raise ValueError(f"Unsupported streaming event table: {table_name!r}")

    stream_specs = (bundle.metadata or {}).get("stream_specs")
    if not stream_specs:
        df = getattr(bundle, table_name)
        if not df.empty:
            if cohort_hadm_ids is not None and "hadm_id" in df.columns:
                df = df[df["hadm_id"].isin(cohort_hadm_ids)]
            if cohort_subject_ids is not None and "subject_id" in df.columns:
                df = df[df["subject_id"].isin(cohort_subject_ids)]
            if allowed_itemids is not None and "itemid" in df.columns:
                df = df[df["itemid"].isin(allowed_itemids)]
            if not df.empty:
                yield df
        return

    cfg: IngestionConfig = stream_specs.get("config") or IngestionConfig()
    if table_name == "chartevents":
        spec = stream_specs.get("chartevents")
        if spec is None:
            return
        d_lookup = pd.Series(spec.get("lookup_map") or {}, dtype="object")
        transform_fn = _build_chartevents_transform(
            is_synthetic=bool(spec["is_synthetic"]),
            config=IngestionConfig(
                chunk_size=cfg.chunk_size,
                chartevents_chunk_size=chunk_size_override or cfg.chartevents_chunk_size,
                filter_to_cohort_hadm_ids=cohort_hadm_ids is not None,
                allowed_itemids=allowed_itemids,
                deduplicate_events=cfg.deduplicate_events,
            ),
            d_items_lookup=d_lookup,
            cohort_hadm_ids=cohort_hadm_ids,
            allowed_itemids_override=allowed_itemids,
        )
        yield from _iter_table_chunks(
            path=Path(spec["path"]),
            table_label=str(spec["table_label"]),
            canonical_table="chartevents",
            required_cols=set(spec["required_cols"]),
            projected_cols=set(spec["projected_cols"]),
            chunk_size=int(chunk_size_override or cfg.chunk_size_for("chartevents")),
            allow_empty=True,
            transform_chunk=transform_fn,
            dedup_subset=["subject_id", "hadm_id", "itemid", "charttime", "valuenum"]
            if cfg.deduplicate_events
            else None,
        )
        return

    if table_name == "labevents":
        spec = stream_specs.get("labevents")
        if spec is None:
            return
        d_lookup = pd.Series(spec.get("lookup_map") or {}, dtype="object")
        transform_fn = _build_labevents_transform(
            id_column=str(spec["id_column"]),
            is_synthetic=bool(spec["is_synthetic"]),
            config=IngestionConfig(
                chunk_size=cfg.chunk_size,
                labevents_chunk_size=chunk_size_override or cfg.labevents_chunk_size,
                filter_to_cohort_hadm_ids=cohort_hadm_ids is not None,
                allowed_itemids=allowed_itemids,
                deduplicate_events=cfg.deduplicate_events,
            ),
            d_lab_lookup=d_lookup,
            cohort_hadm_ids=cohort_hadm_ids,
            cohort_subject_ids=None,
            allowed_itemids_override=allowed_itemids,
        )
        yield from _iter_table_chunks(
            path=Path(spec["path"]),
            table_label=str(spec["table_label"]),
            canonical_table="labevents",
            required_cols=set(spec["required_cols"]),
            projected_cols=set(spec["projected_cols"]),
            chunk_size=int(chunk_size_override or cfg.chunk_size_for("labevents")),
            allow_empty=True,
            transform_chunk=transform_fn,
            dedup_subset=["subject_id", "hadm_id", "itemid", "charttime", "valuenum"]
            if cfg.deduplicate_events
            else None,
        )
        return

    if table_name == "clinical_notes":
        for nspec in stream_specs.get("clinical_notes") or []:
            is_synth = bool(nspec["is_synthetic"])
            source_kind = str(nspec["source_kind"])

            def _transform_note_chunk(
                raw_note: pd.DataFrame,
                row_offset: int,
                *,
                _source_kind: str = source_kind,
                _is_synth: bool = is_synth,
                _stem: str = str(nspec.get("stem", "note")),
                _default_type: str = str(nspec.get("default_type", "Note")),
                _is_disch: bool = bool(nspec.get("is_disch", False)),
            ) -> tuple[pd.DataFrame, dict[str, int]]:
                n_sub, m_n_sub = _to_int64_with_malformed_count(raw_note["subject_id"])
                n_hadm, m_n_hadm = _to_int64_with_malformed_count(raw_note["hadm_id"])
                n_time, m_n_time = _parse_utc_with_malformed_count(raw_note["charttime"])
                if _source_kind == "synthetic":
                    note_type_series = raw_note.get(
                        "category", pd.Series("Note", index=raw_note.index)
                    ).astype(str)
                    note_ids = (
                        raw_note["row_id"].astype(str)
                        if "row_id" in raw_note.columns
                        else pd.Series(
                            [str(i) for i in range(row_offset + 1, row_offset + 1 + len(raw_note))],
                            index=raw_note.index,
                        )
                    )
                    disch_flags = (
                        pd.to_numeric(raw_note.get("is_discharge_summary", 0), errors="coerce")
                        .fillna(0)
                        .astype(int)
                        .astype(bool)
                    )
                else:
                    note_type_series = (
                        raw_note["note_type"].astype(str)
                        if "note_type" in raw_note.columns
                        else pd.Series(_default_type, index=raw_note.index)
                    )
                    note_ids = (
                        raw_note["note_id"].astype(str)
                        if "note_id" in raw_note.columns
                        else pd.Series(
                            [f"{_stem}_{i}" for i in range(row_offset + 1, row_offset + 1 + len(raw_note))],
                            index=raw_note.index,
                        )
                    )
                    disch_flags = _is_disch | note_type_series.str.upper().isin(
                        {"DS", "DISCHARGE", "DISCHARGE SUMMARY"}
                    )
                out = pd.DataFrame(
                    {
                        "note_id": note_ids,
                        "subject_id": n_sub,
                        "hadm_id": n_hadm,
                        "note_type": note_type_series,
                        "charttime": n_time,
                        "text": raw_note["text"].fillna("").astype(str),
                        "is_discharge_summary": disch_flags,
                        "is_synthetic": _is_synth,
                    }
                )
                if cohort_hadm_ids is not None:
                    out = out[out["hadm_id"].isin(cohort_hadm_ids)]
                return out, {"subject_id": m_n_sub, "hadm_id": m_n_hadm, "charttime": m_n_time}

            yield from _iter_table_chunks(
                path=Path(nspec["path"]),
                table_label=str(nspec["table_label"]),
                canonical_table="clinical_notes",
                required_cols=set(nspec["required_cols"]),
                projected_cols=set(nspec["projected_cols"]),
                chunk_size=int(chunk_size_override or cfg.chunk_size_for("clinical_notes")),
                allow_empty=True,
                transform_chunk=_transform_note_chunk,
            )
        return

    if table_name == "diagnoses":
        dspec = stream_specs.get("diagnoses")
        if dspec is None:
            return
        d_is_synth = bool(dspec["is_synthetic"])
        d_source_kind = str(dspec["source_kind"])
        d_title_lookup: dict[tuple[str, int], Any] = dspec.get("title_lookup") or {}

        def _transform_diag_chunk(raw_diag: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
            d_sub, m_d_sub = _to_int64_with_malformed_count(raw_diag["subject_id"])
            d_hadm, m_d_hadm = _to_int64_with_malformed_count(raw_diag["hadm_id"])
            rec_time, m_d_time = (
                _parse_utc_with_malformed_count(raw_diag["recorded_time"])
                if "recorded_time" in raw_diag.columns
                else (pd.Series(pd.NaT, index=raw_diag.index, dtype="datetime64[ns, UTC]"), 0)
            )
            if d_source_kind == "synthetic":
                codes = raw_diag["icd9_code"].astype(str).str.strip()
                vers = pd.Series(9, index=raw_diag.index, dtype="int64")
                bill_mask = (
                    pd.to_numeric(raw_diag.get("is_billing_code", 1), errors="coerce")
                    .fillna(1)
                    .astype(int)
                    .astype(bool)
                )
            else:
                codes = raw_diag["icd_code"].astype(str).str.strip()
                vers = (
                    pd.to_numeric(raw_diag.get("icd_version", 10), errors="coerce")
                    .fillna(10)
                    .astype(int)
                )
                bill_mask = (
                    raw_diag["is_billing_code"].astype(bool)
                    if "is_billing_code" in raw_diag.columns
                    else True
                )
            out = pd.DataFrame(
                {
                    "subject_id": d_sub,
                    "hadm_id": d_hadm,
                    "seq_num": pd.to_numeric(raw_diag.get("seq_num", 1), errors="coerce")
                    .fillna(1)
                    .astype(int),
                    "icd_code": codes,
                    "icd_version": vers,
                    "icd_title": pd.Series(pd.NA, index=raw_diag.index),
                    "recorded_time": rec_time,
                    "is_billing_code": bill_mask,
                    "is_synthetic": d_is_synth,
                }
            )
            if cohort_hadm_ids is not None:
                out = out[out["hadm_id"].isin(cohort_hadm_ids)]
            if cohort_subject_ids is not None:
                out = out[out["subject_id"].isin(cohort_subject_ids)]
            if d_title_lookup and not out.empty:
                out["icd_title"] = [
                    d_title_lookup.get((str(c), int(v)), pd.NA)
                    for c, v in zip(out["icd_code"], out["icd_version"])
                ]
            return out, {"subject_id": m_d_sub, "hadm_id": m_d_hadm, "recorded_time": m_d_time}

        yield from _iter_table_chunks(
            path=Path(dspec["path"]),
            table_label=str(dspec["table_label"]),
            canonical_table="diagnoses",
            required_cols=set(dspec["required_cols"]),
            projected_cols=set(dspec["projected_cols"]),
            chunk_size=int(chunk_size_override or cfg.chunk_size_for("diagnoses_icd")),
            allow_empty=True,
            transform_chunk=_transform_diag_chunk,
        )
        return

    if table_name == "prescriptions":
        rspec = stream_specs.get("prescriptions")
        if rspec is None:
            return
        r_is_synth = bool(rspec["is_synthetic"])
        r_source_kind = str(rspec["source_kind"])

        def _transform_rx_chunk(raw_rx: pd.DataFrame, _offset: int) -> tuple[pd.DataFrame, dict[str, int]]:
            r_sub, m_r_sub = _to_int64_with_malformed_count(raw_rx["subject_id"])
            r_hadm, m_r_hadm = _to_int64_with_malformed_count(raw_rx["hadm_id"])
            if r_source_kind == "synthetic":
                r_start, m_r_start = _parse_utc_with_malformed_count(raw_rx["startdate"])
                r_stop, m_r_stop = (
                    _parse_utc_with_malformed_count(raw_rx["enddate"])
                    if "enddate" in raw_rx.columns
                    else (pd.Series(pd.NaT, index=raw_rx.index, dtype="datetime64[ns, UTC]"), 0)
                )
                is_hist = (
                    pd.to_numeric(raw_rx.get("is_historical", 0), errors="coerce")
                    .fillna(0)
                    .astype(int)
                    .astype(bool)
                )
            else:
                r_start, m_r_start = _parse_utc_with_malformed_count(raw_rx["starttime"])
                r_stop, m_r_stop = (
                    _parse_utc_with_malformed_count(raw_rx["stoptime"])
                    if "stoptime" in raw_rx.columns
                    else (pd.Series(pd.NaT, index=raw_rx.index, dtype="datetime64[ns, UTC]"), 0)
                )
                is_hist = (
                    raw_rx["is_historical"].astype(bool)
                    if "is_historical" in raw_rx.columns
                    else False
                )
            out = pd.DataFrame(
                {
                    "subject_id": r_sub,
                    "hadm_id": r_hadm,
                    "starttime": r_start,
                    "stoptime": r_stop,
                    "drug": raw_rx["drug"].astype(str).str.strip(),
                    "dose_val_rx": raw_rx.get("dose_val_rx", pd.Series(pd.NA, index=raw_rx.index)),
                    "dose_unit_rx": raw_rx.get("dose_unit_rx", pd.Series(pd.NA, index=raw_rx.index)),
                    "route": raw_rx.get("route", pd.Series(pd.NA, index=raw_rx.index)),
                    "is_historical": is_hist,
                    "is_synthetic": r_is_synth,
                }
            )
            if cohort_hadm_ids is not None:
                out = out[out["hadm_id"].isin(cohort_hadm_ids)]
            if cohort_subject_ids is not None:
                out = out[out["subject_id"].isin(cohort_subject_ids)]
            return out, {
                "subject_id": m_r_sub,
                "hadm_id": m_r_hadm,
                "starttime": m_r_start,
                "stoptime": m_r_stop,
            }

        yield from _iter_table_chunks(
            path=Path(rspec["path"]),
            table_label=str(rspec["table_label"]),
            canonical_table="prescriptions",
            required_cols=set(rspec["required_cols"]),
            projected_cols=set(rspec["projected_cols"]),
            chunk_size=int(chunk_size_override or cfg.chunk_size_for("prescriptions")),
            allow_empty=True,
            transform_chunk=_transform_rx_chunk,
        )
