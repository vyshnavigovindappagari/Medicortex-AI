"""Phase 5C CLI and orchestrator for modality-specific preprocessing and feature store."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
from typing import Any
import uuid

import numpy as np
import pandas as pd

from .ingestion import iter_event_table_chunks
from .item_mapping import build_feature_stem_list
from .medication_normalizer import (
    load_reference_ingredient_vocabulary,
    normalize_medications,
    save_medication_artifacts,
    stream_normalize_and_save_medications_sharded,
)
from .partitioning import (
    SCHEMA_VERSION_LEGACY_5C,
    SCHEMA_VERSION_PARTITIONED_12B3,
    SUPPORTED_STORAGE_FORMATS,
    ShardedCsvGzWriter,
    atomic_write_json,
    compute_feature_schema_hash,
    sha256_file,
)
from .structured_preprocessor import (
    MeasurementFeatureAccumulator,
    build_admission_context_and_features,
    extract_structured_feature_table,
    fit_structured_transformers,
    load_structured_artifacts,
    save_structured_artifacts,
    standardize_and_flag_measurements,
    transform_structured_split,
)
from .synthetic_generator import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_pipeline_config
from .temporal_gatekeeper import (
    GatekeptTaskData,
    _extract_prior_admission_diagnoses,
    run_phase5b_governance_pipeline,
)
from .text_preprocessor import (
    preprocess_clinical_notes,
    save_tokenized_notes_artifacts,
    stream_preprocess_clinical_notes_sharded,
)
from .transformation_logger import (
    DEFAULT_PREPROCESSING_CONFIG_PATH,
    TransformationAuditLogger,
    load_preprocessing_config,
)


def _resolve_splits(split_arg: str) -> tuple[str, ...]:
    normalized = split_arg.strip().lower()
    if normalized == "all":
        return ("train", "val", "test")
    if normalized in ("train", "val", "test"):
        return (normalized,)
    raise ValueError(f"Unsupported --split value: {split_arg!r}. Use all, train, val, or test.")


def _resolve_tasks(task_arg: str) -> tuple[str, ...]:
    normalized = task_arg.strip().lower()
    if normalized == "all":
        return ("mortality", "readmission_30d")
    if normalized in ("mortality", "readmission_30d"):
        return (normalized,)
    raise ValueError(
        f"Unsupported --task value: {task_arg!r}. Use all, mortality, or readmission_30d."
    )


def _verify_split_manifest(
    processed_dir: Path,
    split_bundle_patients: pd.DataFrame,
) -> dict[str, Any]:
    """Verify saved patient split manifest matches governed subject_id -> split_group."""
    manifest_csv = processed_dir / "patient_splits.csv"
    summary_json = processed_dir / "split_summary.json"
    if not manifest_csv.is_file() or not summary_json.is_file():
        raise FileNotFoundError(
            f"Required split manifest files missing under {processed_dir}. "
            "Run Phase 5B governance or '--split all' first."
        )
    manifest_df = pd.read_csv(manifest_csv)
    if manifest_df.empty or not {"subject_id", "split_group"}.issubset(manifest_df.columns):
        raise ValueError(f"Invalid split manifest schema in {manifest_csv}.")

    expected = split_bundle_patients[["subject_id", "split_group"]].sort_values("subject_id").reset_index(drop=True)
    actual = manifest_df[["subject_id", "split_group"]].sort_values("subject_id").reset_index(drop=True)
    expected["subject_id"] = expected["subject_id"].astype(int)
    actual["subject_id"] = actual["subject_id"].astype(int)
    if not expected.equals(actual):
        raise ValueError("Split manifest mismatch against Phase 5B governed patient splits.")

    return {
        "patient_splits_csv": str(manifest_csv),
        "split_summary_json": str(summary_json),
        "verified": True,
        "patient_count": int(len(actual)),
    }


def _commit_staged_dir(stage_dir: Path, target_dir: Path) -> None:
    """Atomically publish a staged directory onto target_dir cleanly on Windows and POSIX."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if not target_dir.exists():
        os.replace(stage_dir, target_dir)
        return
    for src_root, _dirs, files in os.walk(stage_dir):
        rel_root = Path(src_root).relative_to(stage_dir)
        dst_root = target_dir / rel_root
        dst_root.mkdir(parents=True, exist_ok=True)
        for fname in files:
            os.replace(Path(src_root) / fname, dst_root / fname)
    shutil.rmtree(stage_dir, ignore_errors=True)


def _run_partitioned_csv_gz(
    *,
    target_splits: tuple[str, ...],
    target_tasks: tuple[str, ...],
    data_source: str,
    source_dir: Path | None,
    note_dir: Path | None,
    pipeline_config_path: Path,
    preproc_cfg: dict[str, Any],
    pipeline_cfg: dict[str, Any],
    out_processed_dir: Path,
    out_artifacts_dir: Path,
    out_logs_dir: Path,
    governance_audit_path: Path | None,
    shard_size_rows: int,
    admission_batch_size: int,
    max_chunks_per_shard: int,
    active_pointer_path: Path | None = None,
    version_id: str | None = None,
    chunk_size: int | None = None,
    fail_before_commit: bool = False,
) -> dict[str, Any]:
    """Memory-bounded sequential endpoint preprocessing with atomic staging & csv_gz sharding."""
    run_id = version_id or (
        f"{SCHEMA_VERSION_PARTITIONED_12B3}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    )

    stage_root = out_processed_dir.parent / f".staging_{run_id}"
    stage_proc_dir = stage_root / "processed"
    stage_art_dir = out_artifacts_dir.parent / f".staging_{run_id}_art"
    stage_logs_dir = out_logs_dir.parent / f".staging_{run_id}_logs"
    stage_proc_dir.mkdir(parents=True, exist_ok=True)
    stage_art_dir.mkdir(parents=True, exist_ok=True)
    stage_logs_dir.mkdir(parents=True, exist_ok=True)

    stage_gov_audit = (
        governance_audit_path.with_name(f".{governance_audit_path.name}.staging_{run_id}")
        if governance_audit_path is not None
        else stage_art_dir / "governance_audit.json"
    )

    try:
        if "train" not in target_splits:
            manifest_file = out_processed_dir / "patient_splits.csv"
            if not manifest_file.is_file():
                raise FileNotFoundError(
                    f"Cannot run '--split {target_splits}' before split manifest exists at {manifest_file}."
                )

        # Phase 5B lightweight governance (defers heavy event/dx/rx tables to per-endpoint streaming)
        gov = run_phase5b_governance_pipeline(
            data_source=data_source,
            source_dir=source_dir,
            note_dir=note_dir,
            config_path=pipeline_config_path,
            split_output_dir=stage_proc_dir,
            audit_output_path=stage_gov_audit,
            chunk_size=chunk_size,
            stream_heavy_events=True,
        )
        split_bundle = gov["bundle"]
        split_manifest_info = _verify_split_manifest(stage_proc_dir, split_bundle.patients)
        split_manifest_info["patient_splits_csv"] = str(out_processed_dir / "patient_splits.csv")
        split_manifest_info["split_summary_json"] = str(out_processed_dir / "split_summary.json")
        split_manifest_info["patient_splits_csv_sha256"] = sha256_file(stage_proc_dir / "patient_splits.csv")
        split_manifest_info["split_summary_json_sha256"] = sha256_file(stage_proc_dir / "split_summary.json")

        cfg_paths = preproc_cfg["paths"]
        drugbank_ref_path = PROJECT_ROOT / cfg_paths["drugbank_reference_path"]
        contra_ref_path = PROJECT_ROOT / cfg_paths["contraindications_reference_path"]
        strip_tokens = set(preproc_cfg.get("medications", {}).get("strip_tokens", []))
        vocab_lookup, ref_provenance = load_reference_ingredient_vocabulary(
            drugbank_reference_path=drugbank_ref_path,
            contraindications_reference_path=contra_ref_path,
            strip_tokens=strip_tokens,
        )

        struct_cfg = preproc_cfg["structured"]
        measurements_cfg = {int(k): v for k, v in struct_cfg["measurements"].items()}
        allowed_itemids = frozenset(measurements_cfg.keys())
        aggregations = list(struct_cfg.get("aggregations", ["last", "mean", "min", "max", "count"]))
        feature_stems = build_feature_stem_list(measurements_cfg)

        config_version = str(preproc_cfg["version"])
        task_outputs: dict[str, Any] = {}

        # Process ONE endpoint at a time and release memory cleanly before starting the next
        for task_name in target_tasks:
            task_data: GatekeptTaskData = gov[task_name]
            adm_base = task_data.features_admissions.copy().reset_index(drop=True)
            valid_hadms = set(adm_base["hadm_id"].astype(int))
            index_lookup_map = dict(
                zip(
                    adm_base["hadm_id"].astype(int),
                    pd.to_datetime(adm_base["index_time"], utc=True),
                )
            )
            valid_stay_ids = (
                set(split_bundle.icustays["stay_id"].dropna().astype(int))
                if not split_bundle.icustays.empty
                else None
            )

            jsonl_path = stage_logs_dir / f"transformations_{task_name}.jsonl"
            with TransformationAuditLogger(
                config_version=config_version,
                stream_path=jsonl_path,
                buffer_in_memory=False,
            ) as audit_logger:
                # 1. Stream clinical notes FIRST (strictly < index_time, aligned NPZ + CSV.GZ shards)
                note_chunks_iter = iter_event_table_chunks(
                    split_bundle,
                    "clinical_notes",
                    cohort_hadm_ids=valid_hadms,
                )
                notes_sharded = stream_preprocess_clinical_notes_sharded(
                    task_name=task_name,
                    admissions_base=adm_base,
                    note_chunks_iter=note_chunks_iter,
                    notes_cfg=preproc_cfg["clinical_notes"],
                    processed_dir=stage_proc_dir,
                    artifacts_dir=stage_art_dir,
                    splits=target_splits,
                    max_chunks_per_shard=max_chunks_per_shard,
                    shard_size_rows=shard_size_rows,
                    audit_logger=audit_logger,
                )
                note_count_by_hadm: dict[int, int] = notes_sharded.pop("note_count_by_hadm")

                # 2. Stream chartevents & labevents chunk-by-chunk -> accumulate compact stats ONLY
                acc = MeasurementFeatureAccumulator(
                    feature_stems=feature_stems,
                    aggregations=aggregations,
                )
                for ev_table in ("chartevents", "labevents"):
                    for chunk in iter_event_table_chunks(
                        split_bundle,
                        ev_table,
                        cohort_hadm_ids=valid_hadms,
                        allowed_itemids=allowed_itemids,
                    ):
                        if chunk.empty:
                            continue
                        sub = chunk[chunk["hadm_id"].notna() & chunk["hadm_id"].isin(valid_hadms)]
                        if ev_table == "chartevents" and valid_stay_ids is not None and not sub.empty:
                            sub = sub[sub["stay_id"].isna() | sub["stay_id"].isin(valid_stay_ids)]
                        if sub.empty:
                            continue
                        ts = pd.to_datetime(sub["charttime"], utc=True, errors="coerce")
                        idx_ts = sub["hadm_id"].astype(int).map(index_lookup_map)
                        strict_pre = sub.loc[ts.notna() & (ts < idx_ts)]
                        if strict_pre.empty:
                            continue
                        if ev_table == "chartevents":
                            std_chunk = standardize_and_flag_measurements(
                                strict_pre,
                                pd.DataFrame(),
                                measurements_cfg=measurements_cfg,
                                audit_logger=audit_logger,
                            )
                        else:
                            std_chunk = standardize_and_flag_measurements(
                                pd.DataFrame(),
                                strict_pre,
                                measurements_cfg=measurements_cfg,
                                audit_logger=audit_logger,
                            )
                        acc.ingest_standardized_chunk(std_chunk)
                        del strict_pre, std_chunk

                # 2.5. Stream medications chunk-by-chunk (strictly < index_time) -> sharded csv.gz + compact counts
                adm_index_tuple_map = {
                    int(row.hadm_id): (pd.to_datetime(row.index_time, utc=True), str(row.split_group))
                    for row in adm_base.itertuples(index=False)
                }
                rx_chunks_iter = iter_event_table_chunks(
                    split_bundle,
                    "prescriptions",
                    cohort_hadm_ids=valid_hadms,
                )
                saved_meds = stream_normalize_and_save_medications_sharded(
                    task_name=task_name,
                    rx_chunks_iter=rx_chunks_iter,
                    adm_index_lookup=adm_index_tuple_map,
                    vocab_lookup=vocab_lookup,
                    provenance=ref_provenance,
                    strip_tokens=strip_tokens,
                    processed_dir=stage_proc_dir,
                    artifacts_dir=stage_art_dir,
                    splits=target_splits,
                    shard_size_rows=shard_size_rows,
                    batch_rows=admission_batch_size,
                    audit_logger=audit_logger,
                )
                rx_count_by_hadm: dict[int, int] = saved_meds.pop("rx_count_by_hadm")
                rx_hist_count_by_hadm: dict[int, int] = saved_meds.pop("rx_hist_count_by_hadm")

                # 2.6. Stream diagnoses chunk-by-chunk -> keep strictly compact eligible pre-index ICD rows
                include_prior_dx = bool(
                    pipeline_cfg.get("cohort", {}).get("include_prior_admission_diagnoses", False)
                )
                cohort_subjects = {int(s) for s in adm_base["subject_id"].dropna().tolist()}
                dx_parts: list[pd.DataFrame] = []
                for dx_chunk in iter_event_table_chunks(
                    split_bundle,
                    "diagnoses",
                    cohort_hadm_ids=None if include_prior_dx else valid_hadms,
                    cohort_subject_ids=cohort_subjects if include_prior_dx else None,
                ):
                    if dx_chunk.empty:
                        continue
                    if not include_prior_dx:
                        sub_dx = dx_chunk[
                            dx_chunk["hadm_id"].isin(valid_hadms) & (~dx_chunk["is_billing_code"].astype(bool))
                        ]
                        if sub_dx.empty:
                            continue
                        dx_ts = pd.to_datetime(sub_dx["recorded_time"], utc=True, errors="coerce")
                        idx_dx = sub_dx["hadm_id"].astype(int).map(index_lookup_map)
                        eligible_dx = sub_dx.loc[
                            dx_ts.notna() & (dx_ts < idx_dx), ["subject_id", "hadm_id", "icd_code"]
                        ].copy()
                        if not eligible_dx.empty:
                            dx_parts.append(eligible_dx)
                    else:
                        dx_parts.append(
                            dx_chunk[
                                [
                                    "subject_id",
                                    "hadm_id",
                                    "seq_num",
                                    "icd_code",
                                    "icd_version",
                                    "recorded_time",
                                    "is_billing_code",
                                    "is_synthetic",
                                ]
                            ].copy()
                        )
                if not include_prior_dx:
                    compact_dx = (
                        pd.concat(dx_parts, ignore_index=True)
                        if dx_parts
                        else pd.DataFrame(columns=["subject_id", "hadm_id", "icd_code"])
                    )
                else:
                    raw_dx_scoped = (
                        pd.concat(dx_parts, ignore_index=True)
                        if dx_parts
                        else pd.DataFrame(
                            columns=[
                                "subject_id",
                                "hadm_id",
                                "seq_num",
                                "icd_code",
                                "icd_version",
                                "recorded_time",
                                "is_billing_code",
                                "is_synthetic",
                            ]
                        )
                    )
                    if raw_dx_scoped.empty:
                        compact_dx = pd.DataFrame(columns=["subject_id", "hadm_id", "icd_code"])
                    else:
                        curr = raw_dx_scoped[
                            raw_dx_scoped["hadm_id"].isin(valid_hadms)
                            & (~raw_dx_scoped["is_billing_code"].astype(bool))
                        ].copy()
                        cts = pd.to_datetime(curr["recorded_time"], utc=True, errors="coerce")
                        cidx = curr["hadm_id"].astype(int).map(index_lookup_map)
                        curr_ok = curr.loc[cts.notna() & (cts < cidx), ["subject_id", "hadm_id", "icd_code"]].copy()
                        prior_dx, _ = _extract_prior_admission_diagnoses(
                            split_bundle.admissions,
                            raw_dx_scoped,
                            valid_hadms=valid_hadms,
                        )
                        prior_ok = (
                            prior_dx[["subject_id", "hadm_id", "icd_code"]].copy()
                            if not prior_dx.empty
                            else pd.DataFrame(columns=["subject_id", "hadm_id", "icd_code"])
                        )
                        compact_dx = pd.concat([curr_ok, prior_ok], ignore_index=True)
                    del raw_dx_scoped
                del dx_parts

                # 3. Extract compact structured features in admission_batch_size batches
                train_adm = adm_base[adm_base["split_group"] == "train"].reset_index(drop=True)
                train_raw_batches: list[pd.DataFrame] = []
                cont_cols: list[str] = []
                ind_cols: list[str] = []

                if "train" in target_splits:
                    for b_start in range(0, len(train_adm), admission_batch_size):
                        batch_adm = train_adm.iloc[b_start : b_start + admission_batch_size]
                        b_raw, cont_cols, ind_cols = build_admission_context_and_features(
                            admissions_slice=batch_adm,
                            patients_df=split_bundle.patients,
                            icustays_df=split_bundle.icustays,
                            meas_accumulator=acc,
                            note_count_by_hadm=note_count_by_hadm,
                            clinical_notes_df=pd.DataFrame(),
                            diagnoses_df=compact_dx,
                            prescriptions_df=pd.DataFrame(),
                            preproc_cfg=preproc_cfg,
                            rx_count_by_hadm=rx_count_by_hadm,
                            rx_hist_count_by_hadm=rx_hist_count_by_hadm,
                        )
                        train_raw_batches.append(b_raw)

                    train_raw_full = (
                        train_raw_batches[0]
                        if len(train_raw_batches) == 1
                        else pd.concat(train_raw_batches, ignore_index=True)
                    )
                    del train_raw_batches
                    fitted = fit_structured_transformers(
                        train_df=train_raw_full,
                        task_name=task_name,
                        continuous_columns=cont_cols,
                        indicator_columns=ind_cols,
                        preproc_cfg=preproc_cfg,
                        audit_logger=audit_logger,
                    )
                    saved_struct_artifacts = save_structured_artifacts(fitted, stage_art_dir)
                    del train_raw_full
                else:
                    fitted = load_structured_artifacts(out_artifacts_dir / task_name)
                    saved_struct_artifacts = {
                        "imputer_joblib": str(out_artifacts_dir / task_name / "imputer.joblib"),
                        "scaler_joblib": str(out_artifacts_dir / task_name / "scaler.joblib"),
                        "metadata_json": str(out_artifacts_dir / task_name / "structured_metadata.json"),
                    }

                # 4. Stream transformed structured features & labels directly into ShardedCsvGzWriter
                saved_split_files: dict[str, Any] = {}
                for split_name in target_splits:
                    sp_adm = adm_base[adm_base["split_group"] == split_name].reset_index(drop=True)
                    sp_lbl = task_data.labels[task_data.labels["split_group"] == split_name].reset_index(
                        drop=True
                    )
                    lbl_writer = ShardedCsvGzWriter(
                        stage_proc_dir / task_name / "labels" / split_name,
                        relative_root=stage_proc_dir,
                        columns=list(sp_lbl.columns),
                        shard_size_rows=shard_size_rows,
                    )
                    feat_writer: ShardedCsvGzWriter | None = None

                    for b_start in range(0, len(sp_adm), admission_batch_size):
                        batch_adm = sp_adm.iloc[b_start : b_start + admission_batch_size]
                        b_raw, _, _ = build_admission_context_and_features(
                            admissions_slice=batch_adm,
                            patients_df=split_bundle.patients,
                            icustays_df=split_bundle.icustays,
                            meas_accumulator=acc,
                            note_count_by_hadm=note_count_by_hadm,
                            clinical_notes_df=pd.DataFrame(),
                            diagnoses_df=compact_dx,
                            prescriptions_df=pd.DataFrame(),
                            preproc_cfg=preproc_cfg,
                            rx_count_by_hadm=rx_count_by_hadm,
                            rx_hist_count_by_hadm=rx_hist_count_by_hadm,
                        )
                        b_trans = transform_structured_split(b_raw, fitted)
                        if feat_writer is None:
                            feat_writer = ShardedCsvGzWriter(
                                stage_proc_dir / task_name / "features" / split_name,
                                relative_root=stage_proc_dir,
                                columns=list(b_trans.columns),
                                shard_size_rows=shard_size_rows,
                            )
                        feat_writer.write(b_trans)
                        del b_raw, b_trans

                    if feat_writer is None:
                        empty_trans = transform_structured_split(
                            build_admission_context_and_features(
                                admissions_slice=sp_adm,
                                patients_df=split_bundle.patients,
                                icustays_df=split_bundle.icustays,
                                meas_accumulator=acc,
                                note_count_by_hadm=note_count_by_hadm,
                                clinical_notes_df=pd.DataFrame(),
                                diagnoses_df=compact_dx,
                                prescriptions_df=pd.DataFrame(),
                                preproc_cfg=preproc_cfg,
                                rx_count_by_hadm=rx_count_by_hadm,
                                rx_hist_count_by_hadm=rx_hist_count_by_hadm,
                            )[0],
                            fitted,
                        )
                        feat_writer = ShardedCsvGzWriter(
                            stage_proc_dir / task_name / "features" / split_name,
                            relative_root=stage_proc_dir,
                            columns=list(empty_trans.columns),
                            shard_size_rows=shard_size_rows,
                        )
                    feat_shards = feat_writer.finalize()

                    for b_start in range(0, len(sp_lbl), admission_batch_size):
                        lbl_writer.write(sp_lbl.iloc[b_start : b_start + admission_batch_size])
                    lbl_shards = lbl_writer.finalize()

                    saved_split_files[split_name] = {
                        "storage_format": "csv_gz",
                        "row_count": int(feat_writer.total_rows),
                        "feature_count": int(len(fitted.feature_columns)),
                        "shard_count": int(len(feat_shards)),
                        "shards": feat_shards,
                        "label_row_count": int(lbl_writer.total_rows),
                        "label_shard_count": int(len(lbl_shards)),
                        "label_shards": lbl_shards,
                    }

                audit_logger.flush()
                total_audit_events = int(audit_logger.total_events)
                counts_by_tx = dict(audit_logger.counts_by_transformation)

            schema_hash = compute_feature_schema_hash(fitted.feature_columns)
            task_outputs[task_name] = {
                "schema_hash": schema_hash,
                "feature_count": int(len(fitted.feature_columns)),
                "feature_columns": list(fitted.feature_columns),
                "structured_splits": saved_split_files,
                "structured_artifacts": {
                    "imputer_joblib": str(out_artifacts_dir / task_name / "imputer.joblib"),
                    "scaler_joblib": str(out_artifacts_dir / task_name / "scaler.joblib"),
                    "metadata_json": str(out_artifacts_dir / task_name / "structured_metadata.json"),
                },
                "notes": {
                    "stats": notes_sharded["stats"],
                    "gatekeeper_audit": notes_sharded["gatekeeper_audit"],
                    "artifacts": {
                        "splits": notes_sharded["splits"],
                        "metadata_json": str(out_artifacts_dir / task_name / "notes_preprocessing_metadata.json"),
                    },
                },
                "medications": {
                    "summary": saved_meds["summary"],
                    "artifacts": {
                        "splits": saved_meds["splits"],
                        "summary_json": str(out_artifacts_dir / task_name / "medication_mapping_summary.json"),
                    },
                },
                "transformation_log": {
                    "jsonl_path": str(out_logs_dir / jsonl_path.name),
                    "total_events": total_audit_events,
                    "counts_by_transformation": counts_by_tx,
                },
            }
            del acc, note_count_by_hadm, compact_dx, rx_count_by_hadm, rx_hist_count_by_hadm, task_data
            gov[task_name] = None
            gc.collect()

        if fail_before_commit:
            raise RuntimeError("Simulated preprocessing failure prior to atomic commit.")

        manifest = {
            "manifest_version": SCHEMA_VERSION_PARTITIONED_12B3,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "phase": "12B3_partitioned_feature_store",
            "run_id": run_id,
            "config_version": config_version,
            "storage_format": "csv_gz",
            "partitioned": True,
            "random_seed": int(pipeline_cfg.get("random_seed", 42)),
            "partitioning": {
                "storage_format": "csv_gz",
                "shard_size_rows": int(shard_size_rows),
                "admission_batch_size": int(admission_batch_size),
                "max_chunks_per_shard": int(max_chunks_per_shard),
            },
            "data_source": data_source,
            "is_synthetic": bool(split_bundle.metadata.get("is_synthetic", False)),
            "splits_processed": list(target_splits),
            "tasks_processed": list(target_tasks),
            "split_manifest": split_manifest_info,
            "reference_provenance": ref_provenance,
            "tasks": task_outputs,
        }

        stage_manifest_in_art = stage_art_dir / "feature_store_manifest.json"
        stage_manifest_in_proc = stage_proc_dir / "feature_store_manifest.json"
        atomic_write_json(stage_manifest_in_art, manifest)
        atomic_write_json(stage_manifest_in_proc, manifest)

        stage_summary_log = stage_logs_dir / "transformation_summary.json"
        atomic_write_json(
            stage_summary_log,
            {
                "generated_at_utc": manifest["generated_at_utc"],
                "manifest_version": SCHEMA_VERSION_PARTITIONED_12B3,
                "config_version": config_version,
                "tasks": {t: task_outputs[t]["transformation_log"] for t in target_tasks},
            },
        )

        # Atomic commit: publish staged outputs into target destinations
        _commit_staged_dir(stage_proc_dir, out_processed_dir)
        _commit_staged_dir(stage_art_dir, out_artifacts_dir)
        _commit_staged_dir(stage_logs_dir, out_logs_dir)
        if governance_audit_path is not None and stage_gov_audit.exists():
            governance_audit_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage_gov_audit, governance_audit_path)
        shutil.rmtree(stage_root, ignore_errors=True)

        # Update final pointer ONLY AFTER all artifacts + manifest have committed safely
        if active_pointer_path is not None:
            atomic_write_json(
                active_pointer_path,
                {
                    "active_version": run_id,
                    "manifest_version": SCHEMA_VERSION_PARTITIONED_12B3,
                    "processed_dir": str(out_processed_dir),
                    "artifacts_dir": str(out_artifacts_dir),
                    "logs_dir": str(out_logs_dir),
                    "manifest_path": str(out_processed_dir / "feature_store_manifest.json"),
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )

        return {
            "manifest": manifest,
            "manifest_path": str(out_artifacts_dir / "feature_store_manifest.json"),
            "processed_manifest_path": str(out_processed_dir / "feature_store_manifest.json"),
            "transformation_summary_path": str(out_logs_dir / "transformation_summary.json"),
            "run_id": run_id,
            "processed_dir": str(out_processed_dir),
            "artifacts_dir": str(out_artifacts_dir),
            "logs_dir": str(out_logs_dir),
        }
    except Exception:
        shutil.rmtree(stage_root, ignore_errors=True)
        shutil.rmtree(stage_art_dir, ignore_errors=True)
        shutil.rmtree(stage_logs_dir, ignore_errors=True)
        if governance_audit_path is not None and stage_gov_audit.exists():
            stage_gov_audit.unlink(missing_ok=True)
        raise


def run_partitioned_preprocessing(
    *,
    split: str = "all",
    task: str = "all",
    data_source: str = "synthetic",
    source_dir: Path | None = None,
    note_dir: Path | None = None,
    pipeline_config_path: Path = DEFAULT_CONFIG_PATH,
    preproc_config_path: Path = DEFAULT_PREPROCESSING_CONFIG_PATH,
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    logs_dir: Path | None = None,
    governance_audit_path: Path | None = None,
    shard_size_rows: int | None = None,
    admission_batch_size: int | None = None,
    max_chunks_per_shard: int | None = None,
    versioned_root: Path | None = None,
    active_pointer_path: Path | None = None,
    version_id: str | None = None,
    chunk_size: int | None = None,
    _fail_before_commit: bool = False,
) -> dict[str, Any]:
    """Run memory-bounded Phase 12B.3 partitioned csv_gz preprocessing with atomic staging."""
    target_splits = _resolve_splits(split)
    target_tasks = _resolve_tasks(task)
    pipeline_cfg = load_pipeline_config(pipeline_config_path)
    preproc_cfg = load_preprocessing_config(preproc_config_path)
    part_cfg = pipeline_cfg.get("partitioning") or preproc_cfg.get("partitioning") or {}

    eff_shard = int(shard_size_rows or part_cfg.get("shard_size_rows", 10_000))
    eff_batch = int(admission_batch_size or part_cfg.get("admission_batch_size", 5_000))
    eff_note_shard = int(max_chunks_per_shard or part_cfg.get("max_chunks_per_shard", 5_000))

    run_tag = version_id or (
        f"{SCHEMA_VERSION_PARTITIONED_12B3}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    )

    if processed_dir is None:
        base_ver = (
            Path(versioned_root)
            if versioned_root is not None
            else PROJECT_ROOT / str(part_cfg.get("versioned_output_root", "data/processed_versions"))
        )
        out_processed_dir = base_ver / run_tag
        if active_pointer_path is None:
            active_pointer_path = base_ver / "active_version.json"
    else:
        out_processed_dir = Path(processed_dir)

    if artifacts_dir is None:
        base_art_ver = PROJECT_ROOT / str(
            part_cfg.get("artifacts_versioned_root", "ml_artifacts/preprocessing_versions")
        )
        out_artifacts_dir = base_art_ver / run_tag
    else:
        out_artifacts_dir = Path(artifacts_dir)

    if logs_dir is None:
        out_logs_dir = out_artifacts_dir / "transformation_logs"
    else:
        out_logs_dir = Path(logs_dir)

    return _run_partitioned_csv_gz(
        target_splits=target_splits,
        target_tasks=target_tasks,
        data_source=data_source,
        source_dir=source_dir,
        note_dir=note_dir,
        pipeline_config_path=pipeline_config_path,
        preproc_cfg=preproc_cfg,
        pipeline_cfg=pipeline_cfg,
        out_processed_dir=out_processed_dir,
        out_artifacts_dir=out_artifacts_dir,
        out_logs_dir=out_logs_dir,
        governance_audit_path=governance_audit_path,
        shard_size_rows=eff_shard,
        admission_batch_size=eff_batch,
        max_chunks_per_shard=eff_note_shard,
        active_pointer_path=active_pointer_path,
        version_id=run_tag,
        chunk_size=chunk_size,
        fail_before_commit=_fail_before_commit,
    )


def run_phase5c_preprocessing(
    *,
    split: str = "all",
    task: str = "all",
    data_source: str = "synthetic",
    source_dir: Path | None = None,
    note_dir: Path | None = None,
    pipeline_config_path: Path = DEFAULT_CONFIG_PATH,
    preproc_config_path: Path = DEFAULT_PREPROCESSING_CONFIG_PATH,
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    logs_dir: Path | None = None,
    governance_audit_path: Path | None = None,
    storage_format: str = "csv",
    shard_size_rows: int | None = None,
    admission_batch_size: int | None = None,
    max_chunks_per_shard: int | None = None,
    active_pointer_path: Path | None = None,
    chunk_size: int | None = None,
    _fail_before_commit: bool = False,
) -> dict[str, Any]:
    """Run Phase 5C/12B.3 preprocessing across structured EHR, clinical notes, and medications."""
    fmt = storage_format.strip().lower()
    if fmt not in SUPPORTED_STORAGE_FORMATS:
        raise ValueError(f"Unsupported storage_format={storage_format!r}. Use {SUPPORTED_STORAGE_FORMATS}.")

    if fmt == "csv_gz":
        return run_partitioned_preprocessing(
            split=split,
            task=task,
            data_source=data_source,
            source_dir=source_dir,
            note_dir=note_dir,
            pipeline_config_path=pipeline_config_path,
            preproc_config_path=preproc_config_path,
            processed_dir=processed_dir,
            artifacts_dir=artifacts_dir,
            logs_dir=logs_dir,
            governance_audit_path=governance_audit_path,
            shard_size_rows=shard_size_rows,
            admission_batch_size=admission_batch_size,
            max_chunks_per_shard=max_chunks_per_shard,
            active_pointer_path=active_pointer_path,
            chunk_size=chunk_size,
            _fail_before_commit=_fail_before_commit,
        )

    target_splits = _resolve_splits(split)
    target_tasks = _resolve_tasks(task)

    preproc_cfg = load_preprocessing_config(preproc_config_path)
    cfg_paths = preproc_cfg["paths"]
    out_processed_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else PROJECT_ROOT / cfg_paths["processed_dir"]
    )
    out_artifacts_dir = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else PROJECT_ROOT / cfg_paths["preprocessing_artifacts_dir"]
    )
    out_logs_dir = (
        Path(logs_dir)
        if logs_dir is not None
        else PROJECT_ROOT / cfg_paths["transformation_logs_dir"]
    )

    out_processed_dir.mkdir(parents=True, exist_ok=True)
    out_artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_logs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load governed Phase 5B data (creating/updating split manifest if --split all)
    if "train" not in target_splits:
        manifest_file = out_processed_dir / "patient_splits.csv"
        if not manifest_file.is_file():
            raise FileNotFoundError(
                f"Cannot run '--split {split}' before split manifest exists at {manifest_file}. "
                "Run '--split all' or '--split train' first."
            )

    gov = run_phase5b_governance_pipeline(
        data_source=data_source,
        source_dir=source_dir,
        note_dir=note_dir,
        config_path=pipeline_config_path,
        split_output_dir=out_processed_dir,
        audit_output_path=governance_audit_path,
    )
    split_bundle = gov["bundle"]
    split_manifest_info = _verify_split_manifest(out_processed_dir, split_bundle.patients)

    # 2. Load medication reference vocabulary
    drugbank_ref_path = PROJECT_ROOT / cfg_paths["drugbank_reference_path"]
    contra_ref_path = PROJECT_ROOT / cfg_paths["contraindications_reference_path"]
    strip_tokens = set(preproc_cfg.get("medications", {}).get("strip_tokens", []))
    vocab_lookup, ref_provenance = load_reference_ingredient_vocabulary(
        drugbank_reference_path=drugbank_ref_path,
        contraindications_reference_path=contra_ref_path,
        strip_tokens=strip_tokens,
    )

    task_outputs: dict[str, Any] = {}
    config_version = str(preproc_cfg["version"])

    for task_name in target_tasks:
        task_data: GatekeptTaskData = gov[task_name]
        audit_logger = TransformationAuditLogger(config_version=config_version)

        # A. Structured Clinical Preprocessing (fit ONLY on train split)
        raw_struct_df, cont_cols, ind_cols = extract_structured_feature_table(
            bundle=split_bundle,
            task_data=task_data,
            preproc_cfg=preproc_cfg,
            audit_logger=audit_logger,
        )

        if "train" in target_splits:
            train_raw_df = raw_struct_df[raw_struct_df["split_group"] == "train"].copy()
            fitted = fit_structured_transformers(
                train_df=train_raw_df,
                task_name=task_name,
                continuous_columns=cont_cols,
                indicator_columns=ind_cols,
                preproc_cfg=preproc_cfg,
                audit_logger=audit_logger,
            )
            saved_struct_artifacts = save_structured_artifacts(fitted, out_artifacts_dir)
        else:
            fitted = load_structured_artifacts(out_artifacts_dir / task_name)
            saved_struct_artifacts = {
                "imputer_joblib": str(out_artifacts_dir / task_name / "imputer.joblib"),
                "scaler_joblib": str(out_artifacts_dir / task_name / "scaler.joblib"),
                "metadata_json": str(out_artifacts_dir / task_name / "structured_metadata.json"),
            }

        task_proc_dir = out_processed_dir / task_name
        task_proc_dir.mkdir(parents=True, exist_ok=True)
        saved_split_files: dict[str, Any] = {}

        for split_name in target_splits:
            split_raw = raw_struct_df[raw_struct_df["split_group"] == split_name].copy()
            transformed_df = transform_structured_split(split_raw, fitted)
            labels_df = task_data.labels[
                task_data.labels["split_group"] == split_name
            ].reset_index(drop=True)

            feat_path = task_proc_dir / f"features_{split_name}.csv"
            lbl_path = task_proc_dir / f"labels_{split_name}.csv"
            transformed_df.to_csv(feat_path, index=False)
            labels_df.to_csv(lbl_path, index=False)

            saved_split_files[split_name] = {
                "features_csv": str(feat_path),
                "labels_csv": str(lbl_path),
                "row_count": int(len(transformed_df)),
                "feature_count": len(fitted.feature_columns),
            }

        # B. Clinical Notes Preprocessing & 512-token Chunking
        notes_result = preprocess_clinical_notes(
            task_data=task_data,
            notes_cfg=preproc_cfg["clinical_notes"],
            audit_logger=audit_logger,
        )
        saved_notes = save_tokenized_notes_artifacts(
            notes_result,
            processed_dir=out_processed_dir,
            artifacts_dir=out_artifacts_dir,
            splits=target_splits,
        )

        # C. Medication Normalization
        mapped_meds_df, med_summary = normalize_medications(
            task_data=task_data,
            vocab_lookup=vocab_lookup,
            strip_tokens=strip_tokens,
            audit_logger=audit_logger,
        )
        saved_meds = save_medication_artifacts(
            mapped_df=mapped_meds_df,
            summary=med_summary,
            provenance=ref_provenance,
            task_name=task_name,
            processed_dir=out_processed_dir,
            artifacts_dir=out_artifacts_dir,
            splits=target_splits,
        )

        # D. Transformation Audit Log
        jsonl_path = out_logs_dir / f"transformations_{task_name}.jsonl"
        audit_logger.write_jsonl(jsonl_path)

        task_outputs[task_name] = {
            "schema_hash": compute_feature_schema_hash(fitted.feature_columns),
            "feature_count": int(len(fitted.feature_columns)),
            "structured_splits": saved_split_files,
            "structured_artifacts": saved_struct_artifacts,
            "notes": {"stats": notes_result.stats, "artifacts": saved_notes},
            "medications": {"summary": med_summary, "artifacts": saved_meds},
            "transformation_log": {
                "jsonl_path": str(jsonl_path),
                "total_events": int(audit_logger.total_events),
                "counts_by_transformation": audit_logger.counts_by_transformation,
            },
        }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "5C_modality_preprocessing_and_feature_store",
        "config_version": config_version,
        "data_source": data_source,
        "is_synthetic": bool(split_bundle.metadata.get("is_synthetic", False)),
        "splits_processed": list(target_splits),
        "tasks_processed": list(target_tasks),
        "split_manifest": split_manifest_info,
        "reference_provenance": ref_provenance,
        "tasks": task_outputs,
    }
    manifest_path = out_artifacts_dir / "feature_store_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    summary_log_path = out_logs_dir / "transformation_summary.json"
    with summary_log_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "generated_at_utc": manifest["generated_at_utc"],
                "config_version": config_version,
                "tasks": {
                    t: task_outputs[t]["transformation_log"] for t in target_tasks
                },
            },
            handle,
            indent=2,
        )

    return {
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "transformation_summary_path": str(summary_log_path),
    }


def main() -> None:
    """CLI entry point: python -m ml.data_pipeline.preprocess --split all."""
    parser = argparse.ArgumentParser(
        description="Run MediCortex AI Phase 5C modality-specific preprocessing."
    )
    parser.add_argument(
        "--split",
        default="all",
        choices=["all", "train", "val", "test"],
        help="Dataset split(s) to transform.",
    )
    parser.add_argument(
        "--task",
        default="all",
        choices=["all", "mortality", "readmission_30d"],
        help="Prediction task(s) to preprocess.",
    )
    parser.add_argument(
        "--data-source",
        default="synthetic",
        choices=["synthetic", "mimic_iv"],
        help="Governed source dataset adapter.",
    )
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--note-dir", type=Path, default=None)
    parser.add_argument("--pipeline-config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--preproc-config", type=Path, default=DEFAULT_PREPROCESSING_CONFIG_PATH)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--logs-dir", type=Path, default=None)
    parser.add_argument(
        "--storage-format",
        default="csv_gz",
        choices=["csv_gz", "csv"],
        help="Feature store output format (default: csv_gz partitioned shards).",
    )
    parser.add_argument("--shard-size-rows", type=int, default=None)
    parser.add_argument("--admission-batch-size", type=int, default=None)
    args = parser.parse_args()

    result = run_phase5c_preprocessing(
        split=args.split,
        task=args.task,
        data_source=args.data_source,
        source_dir=args.source_dir,
        note_dir=args.note_dir,
        pipeline_config_path=args.pipeline_config,
        preproc_config_path=args.preproc_config,
        processed_dir=args.processed_dir,
        artifacts_dir=args.artifacts_dir,
        logs_dir=args.logs_dir,
        storage_format=args.storage_format,
        shard_size_rows=args.shard_size_rows,
        admission_batch_size=args.admission_batch_size,
    )
    manifest = result["manifest"]
    print(f"MediCortex AI Phase 5C Preprocessing Complete (source={manifest['data_source']}, synthetic={manifest['is_synthetic']})")
    for task_name, tdata in manifest["tasks"].items():
        splits_summary = ", ".join(
            f"{sp}:{info['row_count']}x{info['feature_count']}"
            for sp, info in tdata["structured_splits"].items()
        )
        print(
            f"  [{task_name}] structured=({splits_summary}) | "
            f"note_chunks={tdata['notes']['stats']['total_chunks_generated']} | "
            f"meds_mapped={tdata['medications']['summary']['mapped_count']}/"
            f"{tdata['medications']['summary']['total_prescriptions']} | "
            f"audit_events={tdata['transformation_log']['total_events']}"
        )
    print(f"  Manifest: {result['manifest_path']}")


if __name__ == "__main__":
    main()
