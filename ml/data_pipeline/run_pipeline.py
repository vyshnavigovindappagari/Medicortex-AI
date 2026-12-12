"""Phase 5D end-to-end clinical data pipeline orchestrator and CLI."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from .feature_store_reader import (
    load_manifest,
    read_medications_split,
    read_notes_split,
    read_structured_split,
    resolve_active_feature_store,
    resolve_manifest_version,
    validate_source_isolation,
)
from .ingestion import build_ingestion_config, ingest_clinical_data
from .partitioning import SUPPORTED_STORAGE_FORMATS
from .preprocess import run_phase5c_preprocessing
from .synthetic_generator import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    generate_synthetic_mimic_dataset,
    load_pipeline_config,
)
from .temporal_gatekeeper import run_phase5b_governance_pipeline
from .transformation_logger import (
    DEFAULT_PREPROCESSING_CONFIG_PATH,
    load_preprocessing_config,
)

PIPELINE_VERSION = "5D.1.0"
SUPPORTED_SOURCES = ("synthetic", "mimic_iv")
ENDPOINTS = ("mortality", "readmission_30d")
SPLITS = ("train", "val", "test")

logger = logging.getLogger("medicortex.data_pipeline")


class PipelineExecutionError(RuntimeError):
    """Raised when any required Phase 5D pipeline stage fails."""

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(f"[{stage}] {message}")


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of an artifact file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write text via temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=path.suffix, dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write pretty-printed JSON."""
    _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _rel_path(path: Path, base_dir: Path) -> str:
    """Return POSIX relative path when inside base_dir, else string path."""
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return str(path)


def _find_mimic_iv_table(mimic_dir: Path, *stems: str) -> Path | None:
    for stem in stems:
        for suffix in (".csv", ".csv.gz"):
            candidate = mimic_dir / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
    return None


def resolve_pipeline_storage_format(
    source: str,
    explicit_format: str | None,
    pipeline_cfg: dict[str, Any],
) -> str:
    """Resolve effective storage format: explicit arg, config csv_gz for mimic_iv, or Phase 5D csv compat."""
    if explicit_format is not None:
        fmt = explicit_format.strip().lower()
        if fmt not in SUPPORTED_STORAGE_FORMATS:
            raise PipelineExecutionError(
                "config_validation",
                f"Unsupported --storage-format {explicit_format!r}. Supported: {list(SUPPORTED_STORAGE_FORMATS)}.",
            )
        return fmt
    if source == "mimic_iv":
        part_cfg = pipeline_cfg.get("partitioning", {})
        fmt = str(part_cfg.get("storage_format", "csv_gz")).strip().lower()
        if fmt not in SUPPORTED_STORAGE_FORMATS:
            raise PipelineExecutionError(
                "config_validation",
                f"Invalid partitioning.storage_format={fmt!r} in pipeline_config.yaml.",
            )
        return fmt
    return "csv"


def _assert_not_protected_synthetic_dir(label: str, candidate: Path) -> None:
    """Block mimic_iv runs from overwriting Phase 5C-9 synthetic directories."""
    protected = (
        PROJECT_ROOT / "data/processed",
        PROJECT_ROOT / "data/raw/synthetic",
        PROJECT_ROOT / "ml_artifacts/preprocessing",
        PROJECT_ROOT / "ml_artifacts/branch_a",
        PROJECT_ROOT / "ml_artifacts/branch_b",
        PROJECT_ROOT / "ml_artifacts/explainability",
        PROJECT_ROOT / "ml_artifacts/governance",
        PROJECT_ROOT / "ml_artifacts/transformation_logs",
    )
    resolved = candidate.resolve()
    for prot in protected:
        prot_res = prot.resolve()
        if resolved == prot_res or prot_res in resolved.parents:
            raise PipelineExecutionError(
                "config_validation",
                f"Refusing to point mimic_iv '{label}' ({candidate}) at protected synthetic asset path {prot}. "
                "Use an isolated versioned path such as data/processed_versions/.",
            )


def _validate_configuration(
    *,
    source: str,
    validate_only: bool,
    source_dir: Path | None,
    note_dir: Path | None,
    pipeline_config_path: Path,
    preproc_config_path: Path,
    processed_dir: Path | None,
    artifacts_dir: Path | None,
    logs_dir: Path | None,
    governance_audit_path: Path | None,
    runs_dir: Path | None,
    storage_format: str | None = None,
) -> dict[str, Any]:
    """Step 1: Validate pipeline/preprocessing configs, source selection, and paths."""
    norm_source = source.strip().lower()
    if norm_source not in SUPPORTED_SOURCES:
        raise PipelineExecutionError(
            "config_validation",
            f"Unsupported --source {source!r}. Supported values: {list(SUPPORTED_SOURCES)}.",
        )

    if not pipeline_config_path.is_file():
        raise PipelineExecutionError(
            "config_validation", f"Pipeline config not found: {pipeline_config_path}"
        )
    if not preproc_config_path.is_file():
        raise PipelineExecutionError(
            "config_validation", f"Preprocessing config not found: {preproc_config_path}"
        )

    pipeline_cfg = load_pipeline_config(pipeline_config_path)
    preproc_cfg = load_preprocessing_config(preproc_config_path)

    splits_cfg = pipeline_cfg.get("splits", {})
    ratio_sum = (
        float(splits_cfg.get("train_ratio", 0.0))
        + float(splits_cfg.get("val_ratio", 0.0))
        + float(splits_cfg.get("test_ratio", 0.0))
    )
    if splits_cfg.get("level") != "subject_id" or abs(ratio_sum - 1.0) > 1e-6:
        raise PipelineExecutionError(
            "config_validation",
            "Invalid splits configuration: requires level='subject_id' and ratios summing to 1.0.",
        )

    if int(pipeline_cfg.get("cohort", {}).get("min_age_years", 0)) < 18:
        raise PipelineExecutionError(
            "config_validation", "cohort.min_age_years must be >= 18."
        )

    task_indices = pipeline_cfg.get("task_indices", {})
    for ep in ENDPOINTS:
        if ep not in task_indices:
            raise PipelineExecutionError(
                "config_validation", f"Missing configured endpoint {ep!r} in pipeline_config.yaml."
            )

    dataset_cfg = pipeline_cfg.get("dataset", {})
    preproc_paths = preproc_cfg.get("paths", {})
    part_cfg = pipeline_cfg.get("partitioning", {})
    eff_storage_format = resolve_pipeline_storage_format(norm_source, storage_format, pipeline_cfg)
    run_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    resolved_source_dir = (
        Path(source_dir)
        if source_dir is not None
        else PROJECT_ROOT
        / (
            dataset_cfg.get("synthetic_dir", "data/raw/synthetic")
            if norm_source == "synthetic"
            else dataset_cfg.get("mimic_iv_raw_dir", "data/raw/mimic_iv")
        )
    )
    resolved_note_dir = (
        Path(note_dir)
        if note_dir is not None
        else (
            PROJECT_ROOT / dataset_cfg.get("mimic_iv_note_dir", "data/raw/mimic_iv_note")
            if norm_source == "mimic_iv"
            else None
        )
    )

    active_pointer_path: Path | None = None
    if norm_source == "mimic_iv":
        ver_root = PROJECT_ROOT / str(part_cfg.get("versioned_output_root", "data/processed_versions"))
        mimic_root = PROJECT_ROOT / "ml_artifacts" / "mimic_iv"
        resolved_processed_dir = (
            Path(processed_dir)
            if processed_dir is not None
            else (
                ver_root
                if validate_only and (ver_root / "active_version.json").is_file()
                else ver_root / f"mimic_iv_{run_tag}"
            )
        )
        if processed_dir is None and not validate_only:
            active_pointer_path = ver_root / "active_version.json"
        resolved_artifacts_dir = (
            Path(artifacts_dir)
            if artifacts_dir is not None
            else mimic_root / "preprocessing_versions" / f"mimic_iv_{run_tag}"
        )
        resolved_logs_dir = (
            Path(logs_dir)
            if logs_dir is not None
            else mimic_root / "transformation_logs" / f"mimic_iv_{run_tag}"
        )
        resolved_gov_audit = (
            Path(governance_audit_path)
            if governance_audit_path is not None
            else mimic_root / "governance" / "governance_audit.json"
        )
        resolved_runs_dir = (
            Path(runs_dir) if runs_dir is not None else mimic_root / "pipeline_runs"
        )
        if not validate_only:
            _assert_not_protected_synthetic_dir("processed_dir", resolved_processed_dir)
            _assert_not_protected_synthetic_dir("artifacts_dir", resolved_artifacts_dir)
            _assert_not_protected_synthetic_dir("logs_dir", resolved_logs_dir)
            _assert_not_protected_synthetic_dir("governance_audit_path", resolved_gov_audit)
    else:
        if eff_storage_format == "csv_gz" and processed_dir is None:
            ver_root = PROJECT_ROOT / str(
                part_cfg.get("versioned_output_root", "data/processed_versions")
            )
            art_ver_root = PROJECT_ROOT / str(
                part_cfg.get("artifacts_versioned_root", "ml_artifacts/preprocessing_versions")
            )
            resolved_processed_dir = ver_root / f"synthetic_{run_tag}"
            active_pointer_path = ver_root / "active_version.json"
            resolved_artifacts_dir = (
                Path(artifacts_dir)
                if artifacts_dir is not None
                else art_ver_root / f"synthetic_{run_tag}"
            )
            resolved_logs_dir = (
                Path(logs_dir)
                if logs_dir is not None
                else resolved_artifacts_dir / "transformation_logs"
            )
            resolved_gov_audit = (
                Path(governance_audit_path)
                if governance_audit_path is not None
                else resolved_artifacts_dir / "governance_audit.json"
            )
        else:
            resolved_processed_dir = (
                Path(processed_dir)
                if processed_dir is not None
                else PROJECT_ROOT / preproc_paths.get("processed_dir", "data/processed")
            )
            resolved_artifacts_dir = (
                Path(artifacts_dir)
                if artifacts_dir is not None
                else PROJECT_ROOT
                / preproc_paths.get("preprocessing_artifacts_dir", "ml_artifacts/preprocessing")
            )
            resolved_logs_dir = (
                Path(logs_dir)
                if logs_dir is not None
                else PROJECT_ROOT
                / preproc_paths.get("transformation_logs_dir", "ml_artifacts/transformation_logs")
            )
            resolved_gov_audit = (
                Path(governance_audit_path)
                if governance_audit_path is not None
                else PROJECT_ROOT
                / dataset_cfg.get("governance_output_dir", "ml_artifacts/governance")
                / "governance_audit.json"
            )
        resolved_runs_dir = (
            Path(runs_dir)
            if runs_dir is not None
            else PROJECT_ROOT / "ml_artifacts" / "pipeline_runs"
        )

    if validate_only and (
        resolved_processed_dir.name == "active_version.json"
        or (resolved_processed_dir / "active_version.json").is_file()
    ):
        resolved_processed_dir, resolved_artifacts_dir = resolve_active_feature_store(
            resolved_processed_dir, resolved_artifacts_dir if artifacts_dir is not None else None
        )

    drugbank_ref = PROJECT_ROOT / preproc_paths.get(
        "drugbank_reference_path", "data/reference/drugbank_ddi_sample.csv"
    )
    if not drugbank_ref.is_file():
        raise PipelineExecutionError(
            "config_validation", f"Drug reference CSV missing: {drugbank_ref}"
        )

    if not validate_only and norm_source == "mimic_iv":
        if not resolved_source_dir.is_dir():
            raise PipelineExecutionError(
                "config_validation",
                f"MIMIC-IV directory not found at {resolved_source_dir}. "
                "Authorized PhysioNet MIMIC-IV CSVs must be placed locally before running '--source mimic_iv'. "
                "Never falling back silently to synthetic data.",
            )
        p_path = _find_mimic_iv_table(resolved_source_dir, "hosp/patients", "patients")
        a_path = _find_mimic_iv_table(resolved_source_dir, "hosp/admissions", "admissions")
        if p_path is None or a_path is None:
            raise PipelineExecutionError(
                "config_validation",
                f"Missing mandatory MIMIC-IV files (hosp/patients, hosp/admissions) in {resolved_source_dir}. "
                "Obtain authorized PhysioNet MIMIC-IV files; automatic download and synthetic fallback are disabled.",
            )

    if validate_only:
        for label, req_path in (
            ("processed_dir", resolved_processed_dir),
            ("artifacts_dir", resolved_artifacts_dir),
            ("logs_dir", resolved_logs_dir),
            ("governance_audit", resolved_gov_audit),
        ):
            if not req_path.exists():
                raise PipelineExecutionError(
                    "config_validation",
                    f"--validate-only failed: required {label} does not exist at {req_path}.",
                )

    return {
        "source": norm_source,
        "storage_format": eff_storage_format,
        "random_seed": int(pipeline_cfg["random_seed"]),
        "pipeline_config_version": "5B",
        "preproc_config_version": str(preproc_cfg["version"]),
        "pipeline_cfg": pipeline_cfg,
        "preproc_cfg": preproc_cfg,
        "source_dir": resolved_source_dir,
        "note_dir": resolved_note_dir,
        "processed_dir": resolved_processed_dir,
        "artifacts_dir": resolved_artifacts_dir,
        "logs_dir": resolved_logs_dir,
        "governance_audit_path": resolved_gov_audit,
        "runs_dir": resolved_runs_dir,
        "active_pointer_path": active_pointer_path,
    }


def _prepare_dataset(ctx: dict[str, Any]) -> dict[str, Any]:
    """Step 2: Generate synthetic data or verify MIMIC-IV native files."""
    source = ctx["source"]
    source_dir = ctx["source_dir"]

    if source == "synthetic":
        try:
            row_counts = generate_synthetic_mimic_dataset(
                output_dir=source_dir,
                config_path=ctx["pipeline_config_path"],
                seed=ctx["random_seed"],
            )
        except Exception as exc:
            raise PipelineExecutionError("dataset_preparation", f"Synthetic generation failed: {exc}") from exc
        return {
            "source": "synthetic",
            "is_synthetic": True,
            "source_dir": str(source_dir),
            "generated_row_counts": row_counts,
        }

    # source == "mimic_iv"
    ing_cfg = build_ingestion_config(
        ctx["pipeline_cfg"],
        chunk_size_override=ctx.get("chunk_size"),
    )
    try:
        bundle = ingest_clinical_data(
            data_source="mimic_iv",
            source_dir=source_dir,
            note_dir=ctx["note_dir"],
            age_cap=int(ctx["pipeline_cfg"]["cohort"].get("mimic_iv_age_cap", 89)),
            ingestion_config=ing_cfg,
            stream_heavy_events=(ctx["storage_format"] == "csv_gz"),
        )
    except Exception as exc:
        raise PipelineExecutionError("dataset_preparation", f"MIMIC-IV ingestion check failed: {exc}") from exc

    if bundle.metadata.get("is_synthetic", False):
        raise PipelineExecutionError(
            "dataset_preparation",
            "Provenance violation: synthetic records detected while source='mimic_iv'.",
        )

    return {
        "source": "mimic_iv",
        "is_synthetic": False,
        "source_dir": str(source_dir),
        "raw_row_counts": bundle.metadata.get("raw_row_counts", {}),
        "present_tables": bundle.metadata.get("present_tables", []),
    }


def _validate_governance_outputs(
    *,
    source: str,
    processed_dir: Path,
    governance_audit_path: Path,
) -> dict[str, Any]:
    """Step 3: Verify Phase 5B governance audit, patient splits, and leakage rules."""
    if not governance_audit_path.is_file():
        raise PipelineExecutionError(
            "governance_validation", f"Governance audit not found: {governance_audit_path}"
        )
    try:
        gov_audit = json.loads(governance_audit_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PipelineExecutionError(
            "governance_validation", f"Corrupted governance audit JSON: {exc}"
        ) from exc

    if gov_audit.get("dataset_source") != source:
        raise PipelineExecutionError(
            "governance_validation",
            f"Provenance mismatch: governance audit has dataset_source={gov_audit.get('dataset_source')!r}, expected {source!r}.",
        )
    expected_synthetic = source == "synthetic"
    if bool(gov_audit.get("provenance", {}).get("is_synthetic")) != expected_synthetic:
        raise PipelineExecutionError(
            "governance_validation",
            "Provenance mismatch: is_synthetic flag conflicts with selected dataset source.",
        )

    overlap_info = gov_audit.get("patient_overlap_verification", {})
    if not (
        overlap_info.get("zero_patient_overlap_verified")
        and overlap_info.get("zero_admission_overlap_verified")
    ):
        raise PipelineExecutionError(
            "governance_validation", "Zero patient/admission overlap check failed."
        )

    splits_csv = processed_dir / "patient_splits.csv"
    split_summary_json = processed_dir / "split_summary.json"
    if not splits_csv.is_file() or not split_summary_json.is_file():
        raise PipelineExecutionError(
            "governance_validation",
            f"Missing patient split manifest under {processed_dir}.",
        )
    splits_df = pd.read_csv(splits_csv)
    if splits_df.empty or not {"subject_id", "split_group"}.issubset(splits_df.columns):
        raise PipelineExecutionError("governance_validation", "Invalid patient_splits.csv schema.")
    if splits_df["subject_id"].duplicated().any():
        raise PipelineExecutionError(
            "governance_validation", "Duplicate subject_id found in patient_splits.csv."
        )
    if not splits_df["split_group"].isin(SPLITS).all():
        raise PipelineExecutionError(
            "governance_validation", "Unexpected split_group values in patient_splits.csv."
        )

    return {
        "verified": True,
        "dataset_source": source,
        "is_synthetic": expected_synthetic,
        "unique_patients": gov_audit.get("unique_patients"),
        "admissions_count": gov_audit.get("admissions_count"),
        "split_counts": gov_audit.get("split_counts", {}),
        "competing_death_exclusions": gov_audit.get("competing_death_exclusions", {}),
        "discharge_summary_exclusions": gov_audit.get("discharge_summary_exclusions", {}),
        "billing_code_exclusions": gov_audit.get("billing_code_exclusions", {}),
    }


def _validate_artifacts_and_logs(
    *,
    source: str,
    processed_dir: Path,
    artifacts_dir: Path,
    logs_dir: Path,
    governance_audit_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Step 5: Validate all endpoint artifacts, manifests, and transformation JSONL logs."""
    manifest_path = artifacts_dir / "feature_store_manifest.json"
    if not manifest_path.is_file():
        raise PipelineExecutionError(
            "artifact_validation", f"Missing feature store manifest: {manifest_path}"
        )
    try:
        manifest = load_manifest(manifest_path)
        manifest_version = resolve_manifest_version(manifest)
        validate_source_isolation(
            manifest,
            expected_source=source,
            expected_synthetic=(source == "synthetic"),
        )
    except json.JSONDecodeError as exc:
        raise PipelineExecutionError(
            "artifact_validation", f"Corrupted feature store manifest JSON ({manifest_path}): {exc}"
        ) from exc
    except Exception as exc:
        raise PipelineExecutionError(
            "artifact_validation", f"Invalid feature store manifest ({manifest_path}): {exc}"
        ) from exc
    expected_synthetic = source == "synthetic"

    manifest_tasks = manifest.get("tasks", {})
    for ep in ENDPOINTS:
        if ep not in manifest_tasks:
            raise PipelineExecutionError(
                "artifact_validation", f"Manifest missing endpoint {ep!r}."
            )

    splits_df = pd.read_csv(processed_dir / "patient_splits.csv")
    patient_split_map = splits_df.set_index("subject_id")["split_group"].to_dict()

    artifact_entries: list[dict[str, Any]] = []
    endpoint_validation: dict[str, Any] = {}
    base_rel = PROJECT_ROOT

    def _register(
        path: Path,
        artifact_type: str,
        endpoint: str,
        split: str | None = None,
        rows: int | None = None,
        cols: int | None = None,
    ) -> None:
        artifact_entries.append(
            {
                "relative_path": _rel_path(path, base_rel),
                "artifact_type": artifact_type,
                "endpoint": endpoint,
                "split": split,
                "row_count": rows,
                "column_count": cols,
                "file_size_bytes": int(path.stat().st_size),
                "sha256": _sha256_file(path),
                "provenance": {
                    "data_source": source,
                    "is_synthetic": expected_synthetic,
                },
                "validation_status": "valid",
            }
        )

    _register(governance_audit_path, "governance_audit", "shared")
    _register(processed_dir / "patient_splits.csv", "patient_splits", "shared", rows=len(splits_df), cols=len(splits_df.columns))
    _register(processed_dir / "split_summary.json", "split_summary", "shared")
    _register(manifest_path, "feature_store_manifest", "shared")

    for ep in ENDPOINTS:
        ep_proc = processed_dir / ep
        ep_art = artifacts_dir / ep

        # Check fitted preprocessing artifacts
        meta_path = ep_art / "structured_metadata.json"
        imp_path = ep_art / "imputer.joblib"
        scl_path = ep_art / "scaler.joblib"
        notes_meta_path = ep_art / "notes_preprocessing_metadata.json"
        med_summary_path = ep_art / "medication_mapping_summary.json"
        for req in (meta_path, imp_path, scl_path, notes_meta_path, med_summary_path):
            if not req.is_file():
                raise PipelineExecutionError(
                    "artifact_validation", f"Missing {ep} artifact: {req}"
                )

        try:
            struct_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            notes_meta = json.loads(notes_meta_path.read_text(encoding="utf-8"))
            med_meta = json.loads(med_summary_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise PipelineExecutionError(
                "artifact_validation", f"Corrupted metadata JSON for {ep}: {exc}"
            ) from exc

        if struct_meta.get("fit_split") != "train":
            raise PipelineExecutionError(
                "artifact_validation", f"{ep} structured_metadata fit_split is not 'train'."
            )
        feature_cols: list[str] = list(struct_meta.get("feature_columns", []))
        if not feature_cols:
            raise PipelineExecutionError(
                "artifact_validation", f"{ep} structured_metadata has empty feature_columns."
            )

        _register(meta_path, "structured_metadata", ep)
        _register(imp_path, "fitted_imputer", ep)
        _register(scl_path, "fitted_scaler", ep)
        _register(notes_meta_path, "notes_metadata", ep)
        _register(med_summary_path, "medication_summary", ep)

        ep_split_stats: dict[str, Any] = {}
        split_subjects_seen: dict[str, set[int]] = {}
        reference_cols: list[str] | None = None

        for sp in SPLITS:
            try:
                struct_res = read_structured_split(
                    processed_dir=processed_dir,
                    manifest=manifest,
                    endpoint=ep,
                    split=sp,
                    verify_checksums=True,
                )
                notes_res = read_notes_split(
                    processed_dir=processed_dir,
                    manifest=manifest,
                    endpoint=ep,
                    split=sp,
                    load_tensors=True,
                    verify_checksums=True,
                )
                meds_res = read_medications_split(
                    processed_dir=processed_dir,
                    manifest=manifest,
                    endpoint=ep,
                    split=sp,
                    verify_checksums=True,
                )
            except Exception as exc:
                raise PipelineExecutionError(
                    "artifact_validation", f"Validation failed for {ep}/{sp}: {exc}"
                ) from exc

            feat_df = struct_res["features"]
            lbl_df = struct_res["labels"]
            if feat_df.empty or lbl_df.empty:
                raise PipelineExecutionError(
                    "artifact_validation", f"Empty features or labels for {ep}/{sp}."
                )

            # Check split consistency against patient_splits.csv
            subs = set(feat_df["subject_id"].astype(int))
            for sid in subs:
                if patient_split_map.get(sid) != sp:
                    raise PipelineExecutionError(
                        "artifact_validation",
                        f"Patient {sid} in {ep}/{sp} disagrees with patient_splits.csv ({patient_split_map.get(sid)}).",
                    )
            if not feat_df.empty and not feat_df["subject_id"].equals(lbl_df["subject_id"]):
                raise PipelineExecutionError(
                    "artifact_validation", f"subject_id alignment mismatch for {ep}/{sp}."
                )
            split_subjects_seen[sp] = subs

            # Check manifest row/feature counts agree with disk
            man_sp = manifest_tasks[ep]["structured_splits"].get(sp, {})
            if man_sp.get("row_count") != len(feat_df) or man_sp.get("feature_count") != len(feature_cols):
                raise PipelineExecutionError(
                    "artifact_validation",
                    f"Feature store manifest mismatch for {ep}/{sp}.",
                )

            # Column consistency across splits
            missing_feat_cols = [c for c in feature_cols if c not in feat_df.columns]
            if missing_feat_cols:
                raise PipelineExecutionError(
                    "artifact_validation",
                    f"{ep}/{sp} missing expected feature columns: {missing_feat_cols[:5]}",
                )
            if reference_cols is None:
                reference_cols = list(feat_df.columns)
            elif list(feat_df.columns) != reference_cols:
                raise PipelineExecutionError(
                    "artifact_validation",
                    f"Column order/set mismatch in {ep}/{sp} relative to train.",
                )

            # Zero NaN or Inf in model-ready feature columns
            mat = feat_df[feature_cols].to_numpy(dtype=float)
            if np.isnan(mat).any() or np.isinf(mat).any():
                raise PipelineExecutionError(
                    "artifact_validation",
                    f"Unexpected NaN or Inf found in {ep}/{sp} structured features.",
                )

            chunks_df = notes_res["chunks_metadata"]
            adm_note_df = notes_res["admission_note_summary"]
            input_ids = notes_res["input_ids"]
            med_df = meds_res["medications"]

            for entry in struct_res["feature_entries"]:
                _register(Path(entry["path"]), "structured_features", ep, split=sp, rows=entry["row_count"], cols=entry["col_count"])
            for entry in struct_res["label_entries"]:
                _register(Path(entry["path"]), "task_labels", ep, split=sp, rows=entry["row_count"], cols=entry["col_count"])
            for entry in notes_res["npz_entries"]:
                _register(Path(entry["path"]), "tokenized_notes_npz", ep, split=sp, rows=entry["row_count"], cols=512)
            for entry in notes_res["chunk_entries"]:
                _register(Path(entry["path"]), "note_chunks_csv", ep, split=sp, rows=entry["row_count"], cols=entry["col_count"])
            for entry in notes_res["adm_entries"]:
                _register(Path(entry["path"]), "admission_note_summary", ep, split=sp, rows=entry["row_count"], cols=entry["col_count"])
            for entry in meds_res["entries"]:
                _register(Path(entry["path"]), "normalized_medications", ep, split=sp, rows=entry["row_count"], cols=entry["col_count"])

            ep_split_stats[sp] = {
                "rows": int(len(feat_df)),
                "feature_columns": len(feature_cols),
                "note_chunks": int(input_ids.shape[0]),
                "medication_rows": int(len(med_df)),
                "manifest_version": manifest_version,
            }

        # Zero patient overlap in final saved CSVs
        if not (
            split_subjects_seen["train"].isdisjoint(split_subjects_seen["val"])
            and split_subjects_seen["train"].isdisjoint(split_subjects_seen["test"])
            and split_subjects_seen["val"].isdisjoint(split_subjects_seen["test"])
        ):
            raise PipelineExecutionError(
                "artifact_validation", f"Patient overlap detected in saved {ep} splits."
            )

        # Transformation audit log validation
        jsonl_path = logs_dir / f"transformations_{ep}.jsonl"
        if not jsonl_path.is_file():
            raise PipelineExecutionError(
                "artifact_validation", f"Missing transformation audit log: {jsonl_path}"
            )
        raw_lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not raw_lines:
            raise PipelineExecutionError(
                "artifact_validation", f"Empty transformation audit log: {jsonl_path}"
            )
        for idx, ln in enumerate(raw_lines):
            try:
                ev = json.loads(ln)
            except Exception as exc:
                raise PipelineExecutionError(
                    "artifact_validation",
                    f"Malformed JSONL at {jsonl_path}:{idx + 1}: {exc}",
                ) from exc
            if not {"transformation_name", "input_source", "record_id", "timestamp_utc", "config_version"}.issubset(ev.keys()):
                raise PipelineExecutionError(
                    "artifact_validation",
                    f"Audit log record missing required keys at {jsonl_path}:{idx + 1}.",
                )
        _register(jsonl_path, "transformation_audit_jsonl", ep, rows=len(raw_lines))

        endpoint_validation[ep] = {
            "status": "valid",
            "feature_count": len(feature_cols),
            "splits": ep_split_stats,
            "tokenizer_backend": notes_meta.get("tokenizer_backend"),
            "medications_summary": med_meta.get("summary", {}),
            "transformation_events": len(raw_lines),
        }

    summary_log_path = logs_dir / "transformation_summary.json"
    if not summary_log_path.is_file():
        raise PipelineExecutionError(
            "artifact_validation", f"Missing transformation summary: {summary_log_path}"
        )
    _register(summary_log_path, "transformation_summary", "shared")

    return {
        "status": "valid",
        "config_version": manifest.get("config_version"),
        "endpoints": endpoint_validation,
        "total_artifacts_validated": len(artifact_entries),
    }, artifact_entries


def _build_markdown_report(report: dict[str, Any]) -> str:
    """Render concise human-readable pipeline execution report without raw clinical data."""
    prov = report["provenance"]
    gov = report["stages"]["governance_validation"]
    art_val = report["stages"]["artifact_validation"]
    lines = [
        "# MediCortex AI — Phase 5D Pipeline Execution Report",
        "",
        f"- **Run ID:** `{report['run_id']}`",
        f"- **Execution Timestamp (UTC):** `{report['executed_at_utc']}`",
        f"- **Pipeline Version:** `{report['pipeline_version']}`",
        f"- **Preprocessing Config Version:** `{report['configuration_version']}`",
        f"- **Mode:** `{'validate-only' if report['validate_only'] else 'full-execution'}`",
        f"- **Dataset Source:** `{prov['dataset_source']}` (`{prov['dataset_type']}`)",
        f"- **Status:** `{report['status']}`",
        "",
    ]
    if prov["is_synthetic"]:
        lines.extend(
            [
                "> **Development/Testing Notice:** This run processed **synthetic development/testing fixtures** (`SYNTHETIC_TEST_ONLY`). These results must **not** be presented as real clinical research findings.",
                "",
            ]
        )

    lines.extend(
        [
            "## Governance & Split Summary",
            f"- **Unique Adult Patients:** {gov.get('unique_patients')}",
            f"- **Validated Admissions:** {gov.get('admissions_count')}",
            f"- **Patient Split Counts:** `{gov.get('split_counts', {}).get('patients')}`",
            f"- **Admission Split Counts:** `{gov.get('split_counts', {}).get('admissions')}`",
            f"- **Readmission Competing-Death Exclusions:** `{gov.get('competing_death_exclusions', {}).get('readmission_30d')}`",
            "",
            "## Endpoint Artifact Validation",
        ]
    )
    for ep, info in art_val.get("endpoints", {}).items():
        lines.append(
            f"- **`{ep}`** (`{info['status']}`): {info['feature_count']} structured features | "
            f"splits={info['splits']} | tokenizer=`{info['tokenizer_backend']}` | "
            f"audit_events={info['transformation_events']}"
        )
    lines.extend(
        [
            "",
            "## Tokenizer Limitation Note",
            "- When `emilyalsentzer/Bio_ClinicalBERT` weights/tokenizer are not cached locally, Phase 5C uses `deterministic_offline_fallback` for 512-token chunking.",
            "",
            f"## Artifact Manifest",
            f"- Total validated artifacts with SHA-256 checksums: **{art_val.get('total_artifacts_validated')}**",
        ]
    )
    return "\n".join(lines) + "\n"


def run_end_to_end_pipeline(
    *,
    source: str = "synthetic",
    validate_only: bool = False,
    source_dir: Path | None = None,
    note_dir: Path | None = None,
    pipeline_config_path: Path = DEFAULT_CONFIG_PATH,
    preproc_config_path: Path = DEFAULT_PREPROCESSING_CONFIG_PATH,
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    logs_dir: Path | None = None,
    governance_audit_path: Path | None = None,
    runs_dir: Path | None = None,
    chunk_size: int | None = None,
    storage_format: str | None = None,
    shard_size_rows: int | None = None,
    admission_batch_size: int | None = None,
) -> dict[str, Any]:
    """Execute the full Phase 5D/12C pipeline (or --validate-only) cleanly in order."""
    # Step 1: Configuration validation
    ctx = _validate_configuration(
        source=source,
        validate_only=validate_only,
        source_dir=source_dir,
        note_dir=note_dir,
        pipeline_config_path=pipeline_config_path,
        preproc_config_path=preproc_config_path,
        processed_dir=processed_dir,
        artifacts_dir=artifacts_dir,
        logs_dir=logs_dir,
        governance_audit_path=governance_audit_path,
        runs_dir=runs_dir,
        storage_format=storage_format,
    )
    ctx["pipeline_config_path"] = pipeline_config_path
    ctx["preproc_config_path"] = preproc_config_path
    ctx["chunk_size"] = chunk_size
    logger.info(
        "Step 1 config_validation passed for source=%s (storage_format=%s)",
        ctx["source"],
        ctx["storage_format"],
    )

    # Step 2 & Step 4 (skipped cleanly in --validate-only mode)
    if validate_only:
        prep_summary: dict[str, Any] = {
            "status": "skipped_validate_only",
            "source": ctx["source"],
            "is_synthetic": ctx["source"] == "synthetic",
        }
        preproc_summary: dict[str, Any] = {"status": "skipped_validate_only"}
    else:
        prep_summary = _prepare_dataset(ctx)
        logger.info("Step 2 dataset_preparation passed for source=%s", ctx["source"])

        try:
            preproc_res = run_phase5c_preprocessing(
                split="all",
                task="all",
                data_source=ctx["source"],
                source_dir=ctx["source_dir"],
                note_dir=ctx["note_dir"],
                pipeline_config_path=pipeline_config_path,
                preproc_config_path=preproc_config_path,
                processed_dir=ctx["processed_dir"],
                artifacts_dir=ctx["artifacts_dir"],
                logs_dir=ctx["logs_dir"],
                governance_audit_path=ctx["governance_audit_path"],
                storage_format=ctx["storage_format"],
                shard_size_rows=shard_size_rows,
                admission_batch_size=admission_batch_size,
                active_pointer_path=ctx.get("active_pointer_path"),
                chunk_size=chunk_size,
            )
        except Exception as exc:
            raise PipelineExecutionError(
                "modality_preprocessing", f"Phase 5B/5C preprocessing failed: {exc}"
            ) from exc
        preproc_summary = {
            "status": "completed",
            "manifest_path": preproc_res["manifest_path"],
            "transformation_summary_path": preproc_res["transformation_summary_path"],
        }
        logger.info("Step 4 modality_preprocessing completed for both endpoints")

    # Step 3: Governance validation
    gov_validation = _validate_governance_outputs(
        source=ctx["source"],
        processed_dir=ctx["processed_dir"],
        governance_audit_path=ctx["governance_audit_path"],
    )
    logger.info("Step 3 governance_validation passed")

    # Step 5: Artifact validation & SHA-256 manifest
    artifact_validation, artifact_entries = _validate_artifacts_and_logs(
        source=ctx["source"],
        processed_dir=ctx["processed_dir"],
        artifacts_dir=ctx["artifacts_dir"],
        logs_dir=ctx["logs_dir"],
        governance_audit_path=ctx["governance_audit_path"],
    )
    logger.info("Step 5 artifact_validation passed (%d artifacts)", len(artifact_entries))

    # Step 6: Create unique run folder and write final reports atomically
    now_utc = datetime.now(timezone.utc)
    base_run_id = f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}_{ctx['source']}"
    run_dir = ctx["runs_dir"] / base_run_id
    suffix = 1
    while run_dir.exists():
        run_dir = ctx["runs_dir"] / f"{base_run_id}_{suffix}"
        suffix += 1
    run_id = run_dir.name

    is_synthetic = ctx["source"] == "synthetic"
    provenance = {
        "dataset_source": ctx["source"],
        "dataset_type": "synthetic_development_testing" if is_synthetic else "mimic_iv_research",
        "is_synthetic": is_synthetic,
        "disclaimer": (
            "Synthetic development/testing data only; not real clinical findings."
            if is_synthetic
            else "Authorized MIMIC-IV research dataset."
        ),
    }

    pipeline_report = {
        "run_id": run_id,
        "executed_at_utc": now_utc.isoformat(),
        "pipeline_version": PIPELINE_VERSION,
        "configuration_version": ctx["preproc_config_version"],
        "storage_format": ctx["storage_format"],
        "random_seed": ctx["random_seed"],
        "validate_only": validate_only,
        "status": "success",
        "endpoints": list(ENDPOINTS),
        "provenance": provenance,
        "split_counts": gov_validation.get("split_counts", {}),
        "artifact_locations": {
            "processed_dir": str(ctx["processed_dir"]),
            "preprocessing_artifacts_dir": str(ctx["artifacts_dir"]),
            "transformation_logs_dir": str(ctx["logs_dir"]),
            "governance_audit_path": str(ctx["governance_audit_path"]),
            "run_dir": str(run_dir),
        },
        "stages": {
            "config_validation": {"status": "passed"},
            "dataset_preparation": prep_summary,
            "governance_validation": gov_validation,
            "modality_preprocessing": preproc_summary,
            "artifact_validation": artifact_validation,
        },
        "warnings": [],
        "errors": [],
    }

    artifact_manifest = {
        "run_id": run_id,
        "generated_at_utc": now_utc.isoformat(),
        "pipeline_version": PIPELINE_VERSION,
        "provenance": provenance,
        "artifact_count": len(artifact_entries),
        "artifacts": artifact_entries,
    }

    validation_report = {
        "run_id": run_id,
        "generated_at_utc": now_utc.isoformat(),
        "provenance": provenance,
        "governance_validation": gov_validation,
        "artifact_validation": artifact_validation,
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(run_dir / "validation_report.json", validation_report)
    _atomic_write_json(run_dir / "artifact_manifest.json", artifact_manifest)
    _atomic_write_json(run_dir / "pipeline_report.json", pipeline_report)
    _atomic_write_text(run_dir / "pipeline_report.md", _build_markdown_report(pipeline_report))

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "pipeline_report": pipeline_report,
        "artifact_manifest": artifact_manifest,
        "validation_report": validation_report,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase 5D end-to-end pipeline orchestration."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="MediCortex AI Phase 5D End-to-End Clinical Data Pipeline Orchestrator."
    )
    parser.add_argument(
        "--source",
        default="synthetic",
        choices=list(SUPPORTED_SOURCES),
        help="Dataset source to process ('synthetic' for testing, 'mimic_iv' for authorized MIMIC-IV).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate existing governance, feature store, and audit artifacts without regenerating them.",
    )
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--note-dir", type=Path, default=None)
    parser.add_argument("--pipeline-config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--preproc-config", type=Path, default=DEFAULT_PREPROCESSING_CONFIG_PATH)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--logs-dir", type=Path, default=None)
    parser.add_argument("--governance-audit-path", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Optional override for CSV/CSV.GZ streaming chunk size.",
    )
    parser.add_argument(
        "--storage-format",
        default=None,
        choices=["csv", "csv_gz"],
        help="Feature store storage format (defaults to csv_gz from pipeline_config.yaml for mimic_iv, or csv for synthetic legacy compatibility).",
    )
    parser.add_argument("--shard-size-rows", type=int, default=None)
    parser.add_argument("--admission-batch-size", type=int, default=None)
    args = parser.parse_args(argv)

    try:
        result = run_end_to_end_pipeline(
            source=args.source,
            validate_only=args.validate_only,
            source_dir=args.source_dir,
            note_dir=args.note_dir,
            pipeline_config_path=args.pipeline_config,
            preproc_config_path=args.preproc_config,
            processed_dir=args.processed_dir,
            artifacts_dir=args.artifacts_dir,
            logs_dir=args.logs_dir,
            governance_audit_path=args.governance_audit_path,
            runs_dir=args.runs_dir,
            chunk_size=args.chunk_size,
            storage_format=args.storage_format,
            shard_size_rows=args.shard_size_rows,
            admission_batch_size=args.admission_batch_size,
        )
    except Exception as exc:
        logger.error("Pipeline execution failed: %s", exc)
        print(f"ERROR: Pipeline failed: {exc}", file=sys.stderr)
        return 1

    rep = result["pipeline_report"]
    print(
        f"MediCortex AI Phase 5D Pipeline Complete | run_id={result['run_id']} | "
        f"source={rep['provenance']['dataset_source']} | synthetic={rep['provenance']['is_synthetic']} | "
        f"artifacts_validated={rep['stages']['artifact_validation']['total_artifacts_validated']}"
    )
    for ep, info in rep["stages"]["artifact_validation"]["endpoints"].items():
        print(
            f"  [{ep}] status={info['status']} | features={info['feature_count']} | "
            f"splits={info['splits']}"
        )
    print(f"  Run Report Dir: {result['run_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
