"""Validated dataset loader for Branch A mortality and 30-day readmission endpoints."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.data_pipeline.feature_store_reader import (
    load_manifest,
    read_notes_split,
    read_structured_split,
    resolve_active_feature_store,
    validate_source_isolation,
)
from ml.data_pipeline.ingestion import ingest_clinical_data
from ml.data_pipeline.splitter import assign_patient_splits
from ml.data_pipeline.synthetic_generator import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_pipeline_config
from ml.data_pipeline.temporal_gatekeeper import gatekeep_mortality, gatekeep_readmission
from ml.data_pipeline.text_preprocessor import clean_clinical_note
from ml.data_pipeline.validation import validate_and_build_cohort

from .config import (
    ENDPOINTS,
    GOVERNANCE_AUDIT_PATH,
    PREPROCESSING_ARTIFACTS_DIR,
    PROCESSED_DIR,
)

FORBIDDEN_FEATURE_COLUMNS: set[str] = {
    "subject_id",
    "hadm_id",
    "stay_id",
    "split_group",
    "admittime",
    "dischtime",
    "deathtime",
    "index_time",
    "mortality_index_time",
    "target_label",
    "mortality_label",
    "readmission_30d_label",
    "competing_death_flag",
    "hospital_expire_flag",
    "is_synthetic",
    "source_dataset",
}


@dataclass
class EndpointSplitData:
    """Validated split arrays and admission-aligned cleaned notes for one split."""

    split_name: str
    subject_ids: np.ndarray
    hadm_ids: np.ndarray
    x_s: np.ndarray
    y: np.ndarray
    missing_note_flag: np.ndarray
    cleaned_notes: pd.DataFrame
    admission_note_summary: pd.DataFrame
    metadata_df: pd.DataFrame


@dataclass
class EndpointDataset:
    """Complete validated Branch A dataset across train, val, and test splits."""

    task_name: str
    feature_columns: list[str]
    feature_schema_hash: str
    data_source: str
    is_synthetic: bool
    train: EndpointSplitData
    val: EndpointSplitData
    test: EndpointSplitData
    manifest: dict[str, Any]


def compute_feature_schema_hash(feature_columns: list[str]) -> str:
    """Return deterministic SHA-256 hash of the ordered feature column names."""
    payload = "\n".join(feature_columns).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _recover_governed_cleaned_notes(
    *,
    task_name: str,
    data_source: str,
    source_dir: Path | None,
    note_dir: Path | None,
    pipeline_config_path: Path = DEFAULT_CONFIG_PATH,
) -> pd.DataFrame:
    """Recover temporally eligible, cleaned notes via Phase 5B gatekeeper without writing artifacts."""
    cfg = load_pipeline_config(pipeline_config_path)
    dataset_cfg = cfg.get("dataset", {})
    norm_source = data_source.strip().lower()

    if source_dir is None:
        if norm_source == "mimic_iv":
            source_dir = PROJECT_ROOT / dataset_cfg.get("mimic_iv_raw_dir", "data/raw/mimic_iv")
        else:
            source_dir = PROJECT_ROOT / dataset_cfg.get("synthetic_dir", "data/raw/synthetic")
    if note_dir is None and norm_source == "mimic_iv":
        note_dir = PROJECT_ROOT / dataset_cfg.get("mimic_iv_note_dir", "data/raw/mimic_iv_note")

    raw_bundle = ingest_clinical_data(
        data_source=norm_source,
        source_dir=source_dir,
        note_dir=note_dir,
        age_cap=int(cfg["cohort"].get("mimic_iv_age_cap", 89)),
    )
    validated_bundle, _ = validate_and_build_cohort(
        raw_bundle,
        min_age_years=int(cfg["cohort"]["min_age_years"]),
        age_cap=int(cfg["cohort"].get("mimic_iv_age_cap", 89)),
        readmission_window_days=int(cfg["task_indices"]["readmission_30d"]["window_days"]),
    )
    split_bundle, _ = assign_patient_splits(
        validated_bundle,
        train_ratio=float(cfg["splits"]["train_ratio"]),
        val_ratio=float(cfg["splits"]["val_ratio"]),
        test_ratio=float(cfg["splits"]["test_ratio"]),
        random_seed=int(cfg["random_seed"]),
        save_artifacts=False,
    )
    task_data = (
        gatekeep_mortality(split_bundle)
        if task_name == "mortality"
        else gatekeep_readmission(split_bundle)
    )
    notes = task_data.clinical_notes.copy()
    if notes.empty:
        return pd.DataFrame(
            columns=["note_id", "subject_id", "hadm_id", "split_group", "charttime", "cleaned_text"]
        )
    notes["cleaned_text"] = notes["text"].map(clean_clinical_note)
    notes = notes[notes["cleaned_text"] != ""].drop_duplicates(
        subset=["hadm_id", "charttime", "cleaned_text"], keep="first"
    )
    return notes[["note_id", "subject_id", "hadm_id", "split_group", "charttime", "cleaned_text"]].reset_index(
        drop=True
    )


def load_endpoint_dataset(
    task_name: str,
    *,
    processed_dir: Path = PROCESSED_DIR,
    artifacts_dir: Path = PREPROCESSING_ARTIFACTS_DIR,
    governance_audit_path: Path = GOVERNANCE_AUDIT_PATH,
    source_dir: Path | None = None,
    note_dir: Path | None = None,
    pipeline_config_path: Path = DEFAULT_CONFIG_PATH,
) -> EndpointDataset:
    """Load and validate Phase 5C/5D outputs for one Branch A endpoint."""
    if task_name not in ENDPOINTS:
        raise ValueError(f"Unsupported task_name: {task_name!r}. Expected one of {ENDPOINTS}.")

    processed_dir, artifacts_dir = resolve_active_feature_store(processed_dir, artifacts_dir)
    manifest_path = artifacts_dir / "feature_store_manifest.json"
    manifest = load_manifest(manifest_path)
    validate_source_isolation(manifest)
    if task_name not in manifest.get("tasks", {}):
        raise ValueError(f"Endpoint {task_name!r} missing from manifest: {manifest_path}")

    if governance_audit_path.is_file():
        gov_audit = json.loads(governance_audit_path.read_text(encoding="utf-8"))
        if gov_audit.get("dataset_source") != manifest.get("data_source"):
            raise ValueError(
                f"Governance audit dataset_source ({gov_audit.get('dataset_source')}) "
                f"does not match feature store manifest ({manifest.get('data_source')})."
            )

    data_source = str(manifest["data_source"])
    is_synthetic = bool(manifest["is_synthetic"])

    struct_meta_path = artifacts_dir / task_name / "structured_metadata.json"
    if not struct_meta_path.is_file():
        raise FileNotFoundError(f"Missing structured metadata: {struct_meta_path}")
    struct_meta = json.loads(struct_meta_path.read_text(encoding="utf-8"))
    if struct_meta.get("fit_split") != "train":
        raise ValueError(f"{task_name} preprocessing fit_split must be 'train', got {struct_meta.get('fit_split')!r}.")

    feature_columns: list[str] = list(struct_meta["feature_columns"])
    overlap_forbidden = FORBIDDEN_FEATURE_COLUMNS & set(feature_columns)
    if overlap_forbidden:
        raise ValueError(f"Forbidden identifier/outcome columns found in feature_columns: {sorted(overlap_forbidden)}")

    splits_csv = processed_dir / "patient_splits.csv"
    if not splits_csv.is_file():
        raise FileNotFoundError(f"Missing patient split manifest: {splits_csv}")
    patient_split_map = (
        pd.read_csv(splits_csv).set_index("subject_id")["split_group"].to_dict()
    )

    recovered_notes = _recover_governed_cleaned_notes(
        task_name=task_name,
        data_source=data_source,
        source_dir=source_dir,
        note_dir=note_dir,
        pipeline_config_path=pipeline_config_path,
    )

    split_objects: dict[str, EndpointSplitData] = {}
    split_subjects: dict[str, set[int]] = {}

    for split_name in ("train", "val", "test"):
        struct_res = read_structured_split(
            processed_dir=processed_dir,
            manifest=manifest,
            endpoint=task_name,
            split=split_name,
            verify_checksums=True,
        )
        notes_res = read_notes_split(
            processed_dir=processed_dir,
            manifest=manifest,
            endpoint=task_name,
            split=split_name,
            load_tensors=False,
            verify_checksums=True,
        )
        feat_df = struct_res["features"]
        lbl_df = struct_res["labels"]
        adm_note_df = notes_res["admission_note_summary"]

        missing_cols = [c for c in feature_columns if c not in feat_df.columns]
        if missing_cols:
            raise ValueError(f"Missing feature columns in {task_name}/{split_name}: {missing_cols[:5]}")

        subs = set(feat_df["subject_id"].astype(int))
        for sid in subs:
            if patient_split_map.get(sid) != split_name:
                raise ValueError(
                    f"Patient {sid} in {task_name}/{split_name} disagrees with patient_splits.csv."
                )
        if not feat_df.empty and not feat_df["subject_id"].equals(lbl_df["subject_id"]):
            raise ValueError(f"Feature/label identifier misalignment in {task_name}/{split_name}.")
        split_subjects[split_name] = subs

        x_s = feat_df[feature_columns].to_numpy(dtype=np.float64)
        if np.isnan(x_s).any() or np.isinf(x_s).any():
            raise ValueError(f"NaN or Inf values detected in {task_name}/{split_name} features.")

        if lbl_df["target_label"].isna().any():
            raise ValueError(f"Missing target_label values in {task_name}/{split_name}.")
        y = lbl_df["target_label"].astype(np.int64).to_numpy()
        if not set(np.unique(y)).issubset({0, 1}):
            raise ValueError(f"Non-binary target_label values found in {task_name}/{split_name}.")

        # Explicit admission-aligned note lookup (never assuming CSV row order)
        adm_note_indexed = adm_note_df.set_index("hadm_id")
        aligned_missing = (
            feat_df["hadm_id"].map(adm_note_indexed["clinical_note_missing"]).astype(np.int64).to_numpy()
        )
        split_hadms = set(feat_df["hadm_id"].astype(int))
        split_notes = recovered_notes[recovered_notes["hadm_id"].astype(int).isin(split_hadms)].copy()

        meta_cols = [
            c
            for c in (
                "subject_id",
                "hadm_id",
                "stay_id",
                "split_group",
                "index_time",
                "gender_is_female",
                "is_age_89_plus_flag",
                "has_icu_stay",
                "clinical_note_missing",
            )
            if c in feat_df.columns
        ]

        split_objects[split_name] = EndpointSplitData(
            split_name=split_name,
            subject_ids=feat_df["subject_id"].astype(np.int64).to_numpy(),
            hadm_ids=feat_df["hadm_id"].astype(np.int64).to_numpy(),
            x_s=x_s,
            y=y,
            missing_note_flag=aligned_missing,
            cleaned_notes=split_notes.reset_index(drop=True),
            admission_note_summary=adm_note_df,
            metadata_df=feat_df[meta_cols].copy(),
        )

    if not (
        split_subjects["train"].isdisjoint(split_subjects["val"])
        and split_subjects["train"].isdisjoint(split_subjects["test"])
        and split_subjects["val"].isdisjoint(split_subjects["test"])
    ):
        raise ValueError(f"Patient overlap detected across splits for {task_name}.")

    return EndpointDataset(
        task_name=task_name,
        feature_columns=feature_columns,
        feature_schema_hash=compute_feature_schema_hash(feature_columns),
        data_source=data_source,
        is_synthetic=is_synthetic,
        train=split_objects["train"],
        val=split_objects["val"],
        test=split_objects["test"],
        manifest=manifest,
    )
