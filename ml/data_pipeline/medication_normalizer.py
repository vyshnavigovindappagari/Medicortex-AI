"""Conservative medication name normalization and reference ingredient mapping."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import pandas as pd

from .partitioning import ShardedCsvGzWriter, atomic_write_json
from .temporal_gatekeeper import GatekeptTaskData
from .transformation_logger import TransformationAuditLogger

DOSE_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|kg|ml|l|meq|units|iu|%)\b", re.I)
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]+")
WHITESPACE_PATTERN = re.compile(r"\s+")

DEFAULT_STRIP_TOKENS: set[str] = {
    "tablet",
    "tablets",
    "tab",
    "capsule",
    "capsules",
    "cap",
    "injection",
    "solution",
    "suspension",
    "oral",
    "hcl",
    "sodium",
    "po",
    "iv",
    "im",
    "sq",
    "sc",
    "mg",
    "mcg",
    "g",
    "ml",
    "units",
    "dose",
}


def normalize_drug_name(
    raw_drug: str | None,
    strip_tokens: set[str] | None = None,
) -> str:
    """Normalize medication string conservatively without inventing ingredient IDs."""
    if raw_drug is None:
        return ""
    tokens_to_strip = strip_tokens if strip_tokens is not None else DEFAULT_STRIP_TOKENS
    cleaned = str(raw_drug).lower().replace("_", " ")
    cleaned = DOSE_PATTERN.sub(" ", cleaned)
    cleaned = NON_ALNUM_PATTERN.sub(" ", cleaned)
    parts = [
        tok
        for tok in WHITESPACE_PATTERN.split(cleaned.strip())
        if tok and tok not in tokens_to_strip and not tok.isdigit()
    ]
    return "".join(parts)


def load_reference_ingredient_vocabulary(
    drugbank_reference_path: Path,
    contraindications_reference_path: Path | None = None,
    strip_tokens: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build normalized ingredient lookup from synthetic reference CSVs."""
    if not drugbank_reference_path.is_file():
        raise FileNotFoundError(
            f"Drug reference CSV not found: {drugbank_reference_path}"
        )

    vocab_entries: dict[int, dict[str, Any]] = {}
    is_synthetic_ref = False

    ddi_df = pd.read_csv(drugbank_reference_path)
    if "is_synthetic" in ddi_df.columns and bool(ddi_df["is_synthetic"].all()):
        is_synthetic_ref = True

    for side in ("a", "b"):
        id_col = f"ingredient_{side}_id"
        name_col = f"ingredient_{side}_name"
        db_col = f"ingredient_{side}_drugbank_id"
        rx_col = f"ingredient_{side}_rxnorm_cui"
        if id_col not in ddi_df.columns or name_col not in ddi_df.columns:
            continue
        for row in ddi_df.itertuples(index=False):
            ing_id = int(getattr(row, id_col))
            ing_name = str(getattr(row, name_col)).strip()
            vocab_entries[ing_id] = {
                "ingredient_id": ing_id,
                "ingredient_name": ing_name,
                "drugbank_id": str(getattr(row, db_col)) if hasattr(row, db_col) else None,
                "rxnorm_cui": str(getattr(row, rx_col)) if hasattr(row, rx_col) else None,
            }

    if contraindications_reference_path is not None and contraindications_reference_path.is_file():
        contra_df = pd.read_csv(contraindications_reference_path)
        for row in contra_df.itertuples(index=False):
            ing_id = int(row.ingredient_id)
            if ing_id not in vocab_entries:
                vocab_entries[ing_id] = {
                    "ingredient_id": ing_id,
                    "ingredient_name": str(row.ingredient_name).strip(),
                    "drugbank_id": str(row.ingredient_drugbank_id)
                    if hasattr(row, "ingredient_drugbank_id")
                    else None,
                    "rxnorm_cui": None,
                }

    lookup: dict[str, list[dict[str, Any]]] = {}
    for entry in vocab_entries.values():
        norm_key = normalize_drug_name(entry["ingredient_name"], strip_tokens=strip_tokens)
        if not norm_key:
            continue
        lookup.setdefault(norm_key, []).append(entry)

    provenance = {
        "drugbank_reference_path": str(drugbank_reference_path),
        "contraindications_reference_path": (
            str(contraindications_reference_path)
            if contraindications_reference_path is not None
            else None
        ),
        "is_synthetic_reference_fixture": is_synthetic_ref,
        "notice": (
            "Illustrative synthetic software testing fixture only; not genuine licensed DrugBank or RxNorm data."
        ),
        "unique_ingredients_loaded": len(vocab_entries),
    }
    return lookup, provenance


def normalize_medications(
    task_data: GatekeptTaskData,
    vocab_lookup: dict[str, list[dict[str, Any]]],
    strip_tokens: set[str] | None = None,
    audit_logger: TransformationAuditLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Map governed medication prescriptions to canonical ingredient IDs with audit logging."""
    rx = task_data.prescriptions.copy()
    columns = [
        "subject_id",
        "hadm_id",
        "split_group",
        "starttime",
        "stoptime",
        "drug_raw",
        "drug_normalized",
        "ingredient_id",
        "ingredient_name",
        "drugbank_id",
        "rxnorm_cui",
        "mapping_status",
        "candidate_ingredient_ids",
        "is_historical",
    ]
    if rx.empty:
        return pd.DataFrame(columns=columns), {
            "task_name": task_data.task_name,
            "total_prescriptions": 0,
            "mapped_count": 0,
            "unmapped_count": 0,
            "ambiguous_count": 0,
            "unmapped_drug_names": [],
            "ambiguous_drug_names": [],
        }

    records: list[dict[str, Any]] = []
    unmapped_names: set[str] = set()
    ambiguous_names: set[str] = set()
    counts = {"mapped": 0, "unmapped": 0, "ambiguous": 0}

    for row in rx.itertuples(index=False):
        raw_name = str(row.drug) if pd.notna(row.drug) else ""
        norm_name = normalize_drug_name(raw_name, strip_tokens=strip_tokens)
        matches = vocab_lookup.get(norm_name, []) if norm_name else []

        if len(matches) == 1:
            match = matches[0]
            status = "mapped"
            ing_id = int(match["ingredient_id"])
            ing_name = match["ingredient_name"]
            db_id = match["drugbank_id"]
            rx_cui = match["rxnorm_cui"]
            cand_ids = str(ing_id)
            counts["mapped"] += 1
        elif len(matches) > 1:
            status = "ambiguous"
            ing_id = pd.NA
            ing_name = None
            db_id = None
            rx_cui = None
            cand_ids = ",".join(str(m["ingredient_id"]) for m in matches)
            counts["ambiguous"] += 1
            ambiguous_names.add(raw_name)
        else:
            status = "unmapped"
            ing_id = pd.NA
            ing_name = None
            db_id = None
            rx_cui = None
            cand_ids = ""
            counts["unmapped"] += 1
            unmapped_names.add(raw_name)

        records.append(
            {
                "subject_id": int(row.subject_id),
                "hadm_id": int(row.hadm_id),
                "split_group": row.split_group,
                "starttime": row.starttime,
                "stoptime": row.stoptime,
                "drug_raw": raw_name,
                "drug_normalized": norm_name,
                "ingredient_id": ing_id,
                "ingredient_name": ing_name,
                "drugbank_id": db_id,
                "rxnorm_cui": rx_cui,
                "mapping_status": status,
                "candidate_ingredient_ids": cand_ids,
                "is_historical": bool(row.is_historical),
            }
        )

        if audit_logger is not None:
            audit_logger.log(
                transformation_name="medication_ingredient_normalization",
                input_source=f"{task_data.task_name}:prescriptions",
                record_id=f"hadm_id={row.hadm_id}",
                original_value=raw_name,
                transformed_value=ing_name if status == "mapped" else norm_name,
                missingness_status="present" if raw_name else "missing",
                mapping_status=status,
            )

    mapped_df = pd.DataFrame(records)
    mapped_df["ingredient_id"] = pd.to_numeric(
        mapped_df["ingredient_id"], errors="coerce"
    ).astype("Int64")

    summary = {
        "task_name": task_data.task_name,
        "total_prescriptions": int(len(mapped_df)),
        "mapped_count": counts["mapped"],
        "unmapped_count": counts["unmapped"],
        "ambiguous_count": counts["ambiguous"],
        "unmapped_drug_names": sorted(unmapped_names),
        "ambiguous_drug_names": sorted(ambiguous_names),
    }
    return mapped_df, summary


def save_medication_artifacts(
    mapped_df: pd.DataFrame,
    summary: dict[str, Any],
    provenance: dict[str, Any],
    task_name: str,
    processed_dir: Path,
    artifacts_dir: Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, Any]:
    """Persist split-separated normalized medication CSVs and mapping summary JSON."""
    med_proc_dir = processed_dir / task_name / "medications"
    med_proc_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Any] = {"splits": {}}

    for split_name in splits:
        sub = mapped_df[mapped_df["split_group"] == split_name].reset_index(drop=True)
        csv_path = med_proc_dir / f"medications_normalized_{split_name}.csv"
        sub.to_csv(csv_path, index=False)
        saved["splits"][split_name] = {
            "csv": str(csv_path),
            "row_count": int(len(sub)),
        }

    art_dir = artifacts_dir / task_name
    art_dir.mkdir(parents=True, exist_ok=True)
    summary_path = art_dir / "medication_mapping_summary.json"
    atomic_write_json(summary_path, {"summary": summary, "reference_provenance": provenance})
    saved["summary_json"] = str(summary_path)
    return saved


def normalize_and_save_medications_sharded(
    *,
    task_name: str,
    prescriptions_df: pd.DataFrame,
    vocab_lookup: dict[str, list[dict[str, Any]]],
    provenance: dict[str, Any],
    strip_tokens: set[str] | None,
    processed_dir: Path,
    artifacts_dir: Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
    shard_size_rows: int = 10_000,
    batch_rows: int = 5_000,
    audit_logger: TransformationAuditLogger | None = None,
) -> dict[str, Any]:
    """Normalize prescriptions in bounded batches and stream directly to sharded csv.gz files."""
    columns = [
        "subject_id",
        "hadm_id",
        "split_group",
        "starttime",
        "stoptime",
        "drug_raw",
        "drug_normalized",
        "ingredient_id",
        "ingredient_name",
        "drugbank_id",
        "rxnorm_cui",
        "mapping_status",
        "candidate_ingredient_ids",
        "is_historical",
    ]
    med_proc_dir = processed_dir / task_name / "medications"
    writers: dict[str, ShardedCsvGzWriter] = {
        sp: ShardedCsvGzWriter(
            med_proc_dir / sp,
            relative_root=processed_dir,
            columns=columns,
            shard_size_rows=shard_size_rows,
        )
        for sp in splits
    }

    unmapped_names: set[str] = set()
    ambiguous_names: set[str] = set()
    counts = {"mapped": 0, "unmapped": 0, "ambiguous": 0}
    total_rx = int(len(prescriptions_df))

    for start in range(0, total_rx, max(1, int(batch_rows))):
        rx_slice = prescriptions_df.iloc[start : start + max(1, int(batch_rows))]
        records: list[dict[str, Any]] = []
        for row in rx_slice.itertuples(index=False):
            raw_name = str(row.drug) if pd.notna(row.drug) else ""
            norm_name = normalize_drug_name(raw_name, strip_tokens=strip_tokens)
            matches = vocab_lookup.get(norm_name, []) if norm_name else []

            if len(matches) == 1:
                match = matches[0]
                status = "mapped"
                ing_id = int(match["ingredient_id"])
                ing_name = match["ingredient_name"]
                db_id = match["drugbank_id"]
                rx_cui = match["rxnorm_cui"]
                cand_ids = str(ing_id)
                counts["mapped"] += 1
            elif len(matches) > 1:
                status = "ambiguous"
                ing_id = pd.NA
                ing_name = None
                db_id = None
                rx_cui = None
                cand_ids = ",".join(str(m["ingredient_id"]) for m in matches)
                counts["ambiguous"] += 1
                ambiguous_names.add(raw_name)
            else:
                status = "unmapped"
                ing_id = pd.NA
                ing_name = None
                db_id = None
                rx_cui = None
                cand_ids = ""
                counts["unmapped"] += 1
                unmapped_names.add(raw_name)

            records.append(
                {
                    "subject_id": int(row.subject_id),
                    "hadm_id": int(row.hadm_id),
                    "split_group": row.split_group,
                    "starttime": row.starttime,
                    "stoptime": row.stoptime,
                    "drug_raw": raw_name,
                    "drug_normalized": norm_name,
                    "ingredient_id": ing_id,
                    "ingredient_name": ing_name,
                    "drugbank_id": db_id,
                    "rxnorm_cui": rx_cui,
                    "mapping_status": status,
                    "candidate_ingredient_ids": cand_ids,
                    "is_historical": bool(row.is_historical),
                }
            )
            if audit_logger is not None:
                audit_logger.log(
                    transformation_name="medication_ingredient_normalization",
                    input_source=f"{task_name}:prescriptions",
                    record_id=f"hadm_id={row.hadm_id}",
                    original_value=raw_name,
                    transformed_value=ing_name if status == "mapped" else None,
                    missingness_status="present" if raw_name else "missing",
                    mapping_status=status,
                )

        batch_df = pd.DataFrame(records, columns=columns)
        for sp in splits:
            sub = batch_df[batch_df["split_group"] == sp]
            if not sub.empty:
                writers[sp].write(sub)

    saved_splits: dict[str, Any] = {}
    for sp in splits:
        shards = writers[sp].finalize()
        saved_splits[sp] = {
            "row_count": int(writers[sp].total_rows),
            "shard_count": int(len(shards)),
            "shards": shards,
        }

    summary = {
        "task_name": task_name,
        "total_prescriptions": int(total_rx),
        "mapped_count": counts["mapped"],
        "unmapped_count": counts["unmapped"],
        "ambiguous_count": counts["ambiguous"],
        "unmapped_drug_names": sorted(unmapped_names),
        "ambiguous_drug_names": sorted(ambiguous_names),
    }

    art_dir = artifacts_dir / task_name
    art_dir.mkdir(parents=True, exist_ok=True)
    summary_path = art_dir / "medication_mapping_summary.json"
    atomic_write_json(summary_path, {"summary": summary, "reference_provenance": provenance})

    return {
        "splits": saved_splits,
        "summary": summary,
        "summary_json": str(summary_path),
    }


def stream_normalize_and_save_medications_sharded(
    *,
    task_name: str,
    rx_chunks_iter: Any,
    adm_index_lookup: dict[int, tuple[pd.Timestamp, str]],
    vocab_lookup: dict[str, list[dict[str, Any]]],
    provenance: dict[str, Any],
    strip_tokens: set[str] | None,
    processed_dir: Path,
    artifacts_dir: Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
    shard_size_rows: int = 10_000,
    batch_rows: int = 5_000,
    audit_logger: TransformationAuditLogger | None = None,
) -> dict[str, Any]:
    """Stream raw prescriptions chunk-by-chunk, filter strict < index_time, and flush sharded csv.gz."""
    columns = [
        "subject_id",
        "hadm_id",
        "split_group",
        "starttime",
        "stoptime",
        "drug_raw",
        "drug_normalized",
        "ingredient_id",
        "ingredient_name",
        "drugbank_id",
        "rxnorm_cui",
        "mapping_status",
        "candidate_ingredient_ids",
        "is_historical",
    ]
    med_proc_dir = processed_dir / task_name / "medications"
    writers: dict[str, ShardedCsvGzWriter] = {
        sp: ShardedCsvGzWriter(
            med_proc_dir / sp,
            relative_root=processed_dir,
            columns=columns,
            shard_size_rows=shard_size_rows,
        )
        for sp in splits
    }

    rx_count_by_hadm: dict[int, int] = {}
    rx_hist_count_by_hadm: dict[int, int] = {}
    unmapped_names: set[str] = set()
    ambiguous_names: set[str] = set()
    counts = {"mapped": 0, "unmapped": 0, "ambiguous": 0}
    total_rx = 0

    for raw_chunk in rx_chunks_iter:
        if raw_chunk.empty:
            continue
        valid_mask = raw_chunk["hadm_id"].notna() & raw_chunk["hadm_id"].isin(adm_index_lookup)
        scoped = raw_chunk.loc[valid_mask].copy()
        if scoped.empty:
            continue

        ts = pd.to_datetime(scoped["starttime"], utc=True, errors="coerce")
        scoped = scoped.loc[ts.notna()].copy()
        if scoped.empty:
            continue
        ts = ts.loc[scoped.index]
        idx_series = scoped["hadm_id"].astype(int).map(lambda h: adm_index_lookup[int(h)][0])
        pre_rx = scoped.loc[ts < idx_series].copy()
        if pre_rx.empty:
            continue

        pre_rx["split_group"] = pre_rx["hadm_id"].astype(int).map(lambda h: adm_index_lookup[int(h)][1])
        chunk_len = int(len(pre_rx))
        total_rx += chunk_len

        for start in range(0, chunk_len, max(1, int(batch_rows))):
            rx_slice = pre_rx.iloc[start : start + max(1, int(batch_rows))]
            records: list[dict[str, Any]] = []
            for row in rx_slice.itertuples(index=False):
                hid = int(row.hadm_id)
                is_hist = bool(row.is_historical)
                rx_count_by_hadm[hid] = rx_count_by_hadm.get(hid, 0) + 1
                if is_hist:
                    rx_hist_count_by_hadm[hid] = rx_hist_count_by_hadm.get(hid, 0) + 1

                raw_name = str(row.drug) if pd.notna(row.drug) else ""
                norm_name = normalize_drug_name(raw_name, strip_tokens=strip_tokens)
                matches = vocab_lookup.get(norm_name, []) if norm_name else []

                if len(matches) == 1:
                    match = matches[0]
                    status = "mapped"
                    ing_id = int(match["ingredient_id"])
                    ing_name = match["ingredient_name"]
                    db_id = match["drugbank_id"]
                    rx_cui = match["rxnorm_cui"]
                    cand_ids = str(ing_id)
                    counts["mapped"] += 1
                elif len(matches) > 1:
                    status = "ambiguous"
                    ing_id = pd.NA
                    ing_name = None
                    db_id = None
                    rx_cui = None
                    cand_ids = ",".join(str(m["ingredient_id"]) for m in matches)
                    counts["ambiguous"] += 1
                    ambiguous_names.add(raw_name)
                else:
                    status = "unmapped"
                    ing_id = pd.NA
                    ing_name = None
                    db_id = None
                    rx_cui = None
                    cand_ids = ""
                    counts["unmapped"] += 1
                    unmapped_names.add(raw_name)

                records.append(
                    {
                        "subject_id": int(row.subject_id),
                        "hadm_id": hid,
                        "split_group": row.split_group,
                        "starttime": row.starttime,
                        "stoptime": row.stoptime,
                        "drug_raw": raw_name,
                        "drug_normalized": norm_name,
                        "ingredient_id": ing_id,
                        "ingredient_name": ing_name,
                        "drugbank_id": db_id,
                        "rxnorm_cui": rx_cui,
                        "mapping_status": status,
                        "candidate_ingredient_ids": cand_ids,
                        "is_historical": is_hist,
                    }
                )
                if audit_logger is not None:
                    audit_logger.log(
                        transformation_name="medication_ingredient_normalization",
                        input_source=f"{task_name}:prescriptions",
                        record_id=f"hadm_id={hid}",
                        original_value=raw_name,
                        transformed_value=ing_name if status == "mapped" else None,
                        missingness_status="present" if raw_name else "missing",
                        mapping_status=status,
                    )

            batch_df = pd.DataFrame(records, columns=columns)
            for sp in splits:
                sub = batch_df[batch_df["split_group"] == sp]
                if not sub.empty:
                    writers[sp].write(sub)

    saved_splits: dict[str, Any] = {}
    for sp in splits:
        shards = writers[sp].finalize()
        saved_splits[sp] = {
            "row_count": int(writers[sp].total_rows),
            "shard_count": int(len(shards)),
            "shards": shards,
        }

    summary = {
        "task_name": task_name,
        "total_prescriptions": int(total_rx),
        "mapped_count": counts["mapped"],
        "unmapped_count": counts["unmapped"],
        "ambiguous_count": counts["ambiguous"],
        "unmapped_drug_names": sorted(unmapped_names),
        "ambiguous_drug_names": sorted(ambiguous_names),
    }

    art_dir = artifacts_dir / task_name
    art_dir.mkdir(parents=True, exist_ok=True)
    summary_path = art_dir / "medication_mapping_summary.json"
    atomic_write_json(summary_path, {"summary": summary, "reference_provenance": provenance})

    return {
        "splits": saved_splits,
        "summary": summary,
        "summary_json": str(summary_path),
        "rx_count_by_hadm": rx_count_by_hadm,
        "rx_hist_count_by_hadm": rx_hist_count_by_hadm,
    }
