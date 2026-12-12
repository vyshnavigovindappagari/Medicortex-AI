"""Layer 1 Temporal Gatekeeper and Governance Audit Logging for MediCortex AI."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .ingestion import (
    ClinicalBundle,
    IngestionConfig,
    build_ingestion_config,
    ingest_clinical_data,
)
from .splitter import assign_patient_splits
from .synthetic_generator import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_pipeline_config
from .validation import validate_and_build_cohort

FEATURE_ADMISSION_COLUMNS: list[str] = [
    "subject_id",
    "hadm_id",
    "split_group",
    "admission_type",
    "age_at_admission",
    "is_age_89_plus",
    "admittime",
    "index_time",
    "is_synthetic",
]

LABEL_COLUMNS: list[str] = [
    "subject_id",
    "hadm_id",
    "split_group",
    "index_time",
    "target_label",
    "mortality_label",
    "readmission_30d_label",
    "competing_death_flag",
]


@dataclass
class GatekeptTaskData:
    """Strictly pre-index, leakage-checked tables with features separated from labels."""

    task_name: str
    features_admissions: pd.DataFrame
    labels: pd.DataFrame
    admissions: pd.DataFrame
    chartevents: pd.DataFrame
    labevents: pd.DataFrame
    clinical_notes: pd.DataFrame
    diagnoses: pd.DataFrame
    prescriptions: pd.DataFrame
    audit: dict[str, Any]


def _extract_prior_admission_diagnoses(
    all_admissions: pd.DataFrame,
    diagnoses: pd.DataFrame,
    *,
    valid_hadms: set[int],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Extract leakage-free prior-admission ICD history using strict prior.dischtime < current.admittime.

    NOTE: MIMIC-IV hosp/diagnoses_icd typically lacks event-level recorded_time and represents
    discharge-assigned codes (is_billing_code=True). Such codes are ONLY safe as comorbidity
    history for strictly subsequent hospitalizations (prior.dischtime < current.admittime).
    Because prior.dischtime is a hospitalization boundary rather than an intra-admission event time,
    derived_available_time records prior.dischtime explicitly while preserving recorded_time intact.
    """
    counters = {
        "prior_admission_diagnoses_attached": 0,
        "prior_admission_dx_excluded_concurrent_or_future": 0,
        "prior_admission_dx_excluded_missing_dischtime": 0,
    }
    if diagnoses.empty or all_admissions.empty or not valid_hadms:
        return pd.DataFrame(columns=list(diagnoses.columns)), counters

    adm_req = {"subject_id", "hadm_id", "admittime", "dischtime"}
    if not adm_req.issubset(all_admissions.columns):
        return pd.DataFrame(columns=list(diagnoses.columns)), counters

    target_cols = ["subject_id", "hadm_id", "admittime"]
    if "split_group" in all_admissions.columns:
        target_cols.append("split_group")
    targets = (
        all_admissions[all_admissions["hadm_id"].isin(valid_hadms)][target_cols]
        .dropna(subset=["subject_id", "hadm_id"])
        .drop_duplicates(subset=["hadm_id"])
        .rename(
            columns={
                "hadm_id": "target_hadm_id",
                "admittime": "target_admittime",
                "split_group": "target_split_group",
            }
        )
    )
    if targets.empty:
        return pd.DataFrame(columns=list(diagnoses.columns)), counters

    priors = (
        all_admissions[["subject_id", "hadm_id", "dischtime"]]
        .dropna(subset=["subject_id", "hadm_id"])
        .drop_duplicates(subset=["hadm_id"])
        .rename(
            columns={
                "subject_id": "prior_subject_id",
                "hadm_id": "source_hadm_id",
                "dischtime": "prior_dischtime",
            }
        )
    )

    dx = diagnoses.copy()
    dx = dx.dropna(subset=["subject_id", "hadm_id"])
    dx["icd_code_clean"] = dx["icd_code"].fillna("").astype(str).str.strip()
    dx = dx[dx["icd_code_clean"] != ""].copy()
    if dx.empty:
        return pd.DataFrame(columns=list(diagnoses.columns)), counters

    dx = dx.merge(
        priors,
        left_on="hadm_id",
        right_on="source_hadm_id",
        how="inner",
    )
    # Require patient consistency inside source admission metadata
    dx = dx[dx["subject_id"].astype("Int64") == dx["prior_subject_id"].astype("Int64")].copy()
    if dx.empty:
        return pd.DataFrame(columns=list(diagnoses.columns)), counters

    # Join each prior diagnosis against eligible target admissions of the SAME subject_id
    candidates = dx.merge(targets, on="subject_id", how="inner")
    candidates = candidates[
        candidates["source_hadm_id"].astype(int) != candidates["target_hadm_id"].astype(int)
    ].copy()
    if candidates.empty:
        return pd.DataFrame(columns=list(diagnoses.columns)), counters

    prior_disch = pd.to_datetime(candidates["prior_dischtime"], utc=True, errors="coerce")
    target_admit = pd.to_datetime(candidates["target_admittime"], utc=True, errors="coerce")

    missing_disch_mask = prior_disch.isna() | target_admit.isna()
    counters["prior_admission_dx_excluded_missing_dischtime"] = int(missing_disch_mask.sum())

    non_missing = candidates[~missing_disch_mask].copy()
    if non_missing.empty:
        return pd.DataFrame(columns=list(diagnoses.columns)), counters

    non_missing_prior_disch = pd.to_datetime(non_missing["prior_dischtime"], utc=True, errors="coerce")
    non_missing_target_admit = pd.to_datetime(non_missing["target_admittime"], utc=True, errors="coerce")
    valid_prior_mask = non_missing_prior_disch < non_missing_target_admit
    counters["prior_admission_dx_excluded_concurrent_or_future"] = int((~valid_prior_mask).sum())

    eligible = non_missing[valid_prior_mask].copy()
    if eligible.empty:
        return pd.DataFrame(columns=list(diagnoses.columns)), counters

    eligible["hadm_id"] = eligible["target_hadm_id"].astype("Int64")
    if "target_split_group" in eligible.columns:
        eligible["split_group"] = eligible["target_split_group"]
    eligible["derived_available_time"] = pd.to_datetime(eligible["prior_dischtime"], utc=True, errors="coerce")
    eligible["diagnosis_source"] = "prior_admission_history"
    eligible["icd_code"] = eligible["icd_code_clean"]
    if "icd_version" not in eligible.columns:
        eligible["icd_version"] = 10

    eligible = eligible.sort_values(
        by=["hadm_id", "derived_available_time", "source_hadm_id", "seq_num", "icd_code"],
        kind="mergesort",
    )
    eligible = eligible.drop_duplicates(
        subset=["hadm_id", "icd_code", "icd_version"],
        keep="first",
    ).reset_index(drop=True)

    keep_cols = list(diagnoses.columns)
    for extra in ("diagnosis_source", "source_hadm_id", "derived_available_time"):
        if extra not in keep_cols:
            keep_cols.append(extra)
    counters["prior_admission_diagnoses_attached"] = int(len(eligible))
    return eligible[keep_cols].copy(), counters


def _apply_task_rules(
    bundle: ClinicalBundle,
    task_name: str,
    *,
    include_prior_admission_diagnoses: bool = False,
) -> GatekeptTaskData:
    """Enforce strict < index_time cutoff, missing-timestamp rejection, and feature/label separation."""
    if task_name not in ("mortality", "readmission_30d"):
        raise ValueError(f"Unsupported task_name: {task_name!r}")

    admissions = bundle.admissions.copy()
    excluded_competing_deaths = 0
    excluded_missing_index = 0

    if task_name == "mortality":
        admissions["index_time"] = admissions["mortality_index_time"]
        missing_idx_mask = admissions["index_time"].isna()
        excluded_missing_index = int(missing_idx_mask.sum())
        admissions = admissions[~missing_idx_mask].copy()
        target_series = admissions["mortality_label"].astype("Int64")
    else:
        # 30-day readmission excludes in-hospital deaths (competing risk) and missing dischtime
        death_mask = admissions["competing_death_flag"].astype(bool)
        excluded_competing_deaths = int(death_mask.sum())
        admissions = admissions[~death_mask].copy()

        missing_disch_mask = admissions["dischtime"].isna()
        excluded_missing_index = int(missing_disch_mask.sum())
        admissions = admissions[~missing_disch_mask].copy()
        admissions["index_time"] = admissions["dischtime"]
        target_series = admissions["readmission_30d_label"].astype("Int64")

    admissions = admissions.reset_index(drop=True)
    index_lookup = admissions[["hadm_id", "index_time"]]
    valid_hadms = set(admissions["hadm_id"].astype(int))

    # Separate prediction features from outcome labels (no outcome/post-index cols in features)
    features_admissions = admissions[FEATURE_ADMISSION_COLUMNS].copy()
    labels = pd.DataFrame(
        {
            "subject_id": admissions["subject_id"],
            "hadm_id": admissions["hadm_id"],
            "split_group": admissions["split_group"],
            "index_time": admissions["index_time"],
            "target_label": target_series.reset_index(drop=True),
            "mortality_label": admissions["mortality_label"].astype("Int64"),
            "readmission_30d_label": admissions["readmission_30d_label"].astype("Int64"),
            "competing_death_flag": admissions["competing_death_flag"].astype(bool),
        }
    )

    def _filter_strict_pre_index(
        df: pd.DataFrame, time_col: str
    ) -> tuple[pd.DataFrame, int, int, int]:
        if df.empty:
            return df.copy(), 0, 0, 0
        scoped = df[df["hadm_id"].isin(valid_hadms)].copy()
        dropped_cohort = int(len(df) - len(scoped))
        merged = scoped.merge(index_lookup, on="hadm_id", how="inner")

        missing_ts_mask = merged[time_col].isna()
        missing_ts_count = int(missing_ts_mask.sum())

        post_or_at_mask = (~missing_ts_mask) & (merged[time_col] >= merged["index_time"])
        post_or_at_count = int(post_or_at_mask.sum())

        eligible_mask = (~missing_ts_mask) & (merged[time_col] < merged["index_time"])
        filtered = merged.loc[eligible_mask].drop(columns=["index_time"]).reset_index(drop=True)
        return filtered, dropped_cohort, missing_ts_count, post_or_at_count

    chartevents, chart_cohort_drop, chart_missing_ts, chart_post_blocked = (
        _filter_strict_pre_index(bundle.chartevents, "charttime")
    )
    labevents, lab_cohort_drop, lab_missing_ts, lab_post_blocked = (
        _filter_strict_pre_index(bundle.labevents, "charttime")
    )
    prescriptions, rx_cohort_drop, rx_missing_ts, rx_post_blocked = (
        _filter_strict_pre_index(bundle.prescriptions, "starttime")
    )

    # Clinical notes: exclude discharge summaries AND enforce strict charttime < index_time
    notes_df = bundle.clinical_notes
    blocked_discharge_summaries = 0
    note_cohort_drop = 0
    note_missing_ts = 0
    note_post_blocked = 0
    if notes_df.empty:
        clinical_notes = notes_df.copy()
    else:
        scoped_notes = notes_df[notes_df["hadm_id"].isin(valid_hadms)].copy()
        note_cohort_drop = int(len(notes_df) - len(scoped_notes))

        disch_mask = scoped_notes["is_discharge_summary"].astype(bool)
        blocked_discharge_summaries = int(disch_mask.sum())
        scoped_notes = scoped_notes[~disch_mask].copy()

        clinical_notes, _, note_missing_ts, note_post_blocked = _filter_strict_pre_index(
            scoped_notes, "charttime"
        )

    # Diagnoses: exclude billing-related codes AND enforce strict recorded_time < index_time
    diag_df = bundle.diagnoses
    blocked_billing_codes = 0
    diag_cohort_drop = 0
    diag_missing_ts = 0
    diag_post_blocked = 0
    prior_diag_counters = {
        "prior_admission_diagnoses_attached": 0,
        "prior_admission_dx_excluded_concurrent_or_future": 0,
        "prior_admission_dx_excluded_missing_dischtime": 0,
    }
    if diag_df.empty:
        diagnoses = diag_df.copy()
    else:
        scoped_diag = diag_df[diag_df["hadm_id"].isin(valid_hadms)].copy()
        diag_cohort_drop = int(len(diag_df) - len(scoped_diag))

        billing_mask = scoped_diag["is_billing_code"].astype(bool)
        blocked_billing_codes = int(billing_mask.sum())
        scoped_diag = scoped_diag[~billing_mask].copy()

        diagnoses, _, diag_missing_ts, diag_post_blocked = _filter_strict_pre_index(
            scoped_diag, "recorded_time"
        )
        if not diagnoses.empty:
            diagnoses = diagnoses.copy()
            diagnoses["diagnosis_source"] = "current_pre_index"
            diagnoses["source_hadm_id"] = diagnoses["hadm_id"]
            diagnoses["derived_available_time"] = pd.NaT

        if include_prior_admission_diagnoses:
            prior_diag_df, prior_diag_counters = _extract_prior_admission_diagnoses(
                bundle.admissions,
                diag_df,
                valid_hadms=valid_hadms,
            )
            if not prior_diag_df.empty:
                if diagnoses.empty:
                    diagnoses = prior_diag_df.reset_index(drop=True)
                else:
                    diagnoses = pd.concat([diagnoses, prior_diag_df], ignore_index=True)

    accepted_rows = {
        "chartevents": int(len(chartevents)),
        "labevents": int(len(labevents)),
        "clinical_notes": int(len(clinical_notes)),
        "diagnoses": int(len(diagnoses)),
        "prescriptions": int(len(prescriptions)),
    }
    rejected_post_index = {
        "chartevents": chart_post_blocked,
        "labevents": lab_post_blocked,
        "clinical_notes": note_post_blocked,
        "diagnoses": diag_post_blocked,
        "prescriptions": rx_post_blocked,
    }
    missing_ts_exclusions = {
        "admissions_missing_index_time": excluded_missing_index,
        "chartevents": chart_missing_ts,
        "labevents": lab_missing_ts,
        "clinical_notes": note_missing_ts,
        "diagnoses": diag_missing_ts,
        "prescriptions": rx_missing_ts,
    }

    audit = {
        "task_name": task_name,
        "index_definition": "admittime + 24h" if task_name == "mortality" else "dischtime",
        "strict_operator": "<",
        "include_prior_admission_diagnoses": bool(include_prior_admission_diagnoses),
        "cohort_admissions": int(len(admissions)),
        "feature_columns": list(features_admissions.columns),
        "outcome_columns_excluded_from_features": True,
        "excluded_competing_death_admissions": excluded_competing_deaths,
        "excluded_missing_index_admissions": excluded_missing_index,
        "accepted_rows": accepted_rows,
        "rejected_post_or_at_index_rows": rejected_post_index,
        "missing_timestamp_exclusions": missing_ts_exclusions,
        "blocked_discharge_summaries": blocked_discharge_summaries,
        "blocked_billing_diagnoses": blocked_billing_codes,
        "prior_admission_diagnoses_attached": prior_diag_counters["prior_admission_diagnoses_attached"],
        "prior_admission_dx_excluded_concurrent_or_future": prior_diag_counters[
            "prior_admission_dx_excluded_concurrent_or_future"
        ],
        "prior_admission_dx_excluded_missing_dischtime": prior_diag_counters[
            "prior_admission_dx_excluded_missing_dischtime"
        ],
        "dropped_excluded_cohort_rows": {
            "chartevents": chart_cohort_drop,
            "labevents": lab_cohort_drop,
            "clinical_notes": note_cohort_drop,
            "diagnoses": diag_cohort_drop,
            "prescriptions": rx_cohort_drop,
        },
    }

    return GatekeptTaskData(
        task_name=task_name,
        features_admissions=features_admissions,
        labels=labels,
        admissions=admissions,
        chartevents=chartevents,
        labevents=labevents,
        clinical_notes=clinical_notes,
        diagnoses=diagnoses,
        prescriptions=prescriptions,
        audit=audit,
    )


def gatekeep_mortality(
    bundle: ClinicalBundle,
    *,
    include_prior_admission_diagnoses: bool = False,
) -> GatekeptTaskData:
    """Enforce strict pre-24h temporal eligibility for In-Hospital Mortality prediction."""
    return _apply_task_rules(
        bundle,
        "mortality",
        include_prior_admission_diagnoses=include_prior_admission_diagnoses,
    )


def gatekeep_readmission(
    bundle: ClinicalBundle,
    *,
    include_prior_admission_diagnoses: bool = False,
) -> GatekeptTaskData:
    """Enforce strict pre-discharge eligibility and competing-death exclusion for 30-Day Readmission."""
    return _apply_task_rules(
        bundle,
        "readmission_30d",
        include_prior_admission_diagnoses=include_prior_admission_diagnoses,
    )


def apply_temporal_gatekeeper(
    bundle: ClinicalBundle,
    task_name: str,
    *,
    include_prior_admission_diagnoses: bool = False,
) -> GatekeptTaskData:
    """Dispatch task-specific temporal gatekeeper."""
    return _apply_task_rules(
        bundle,
        task_name,
        include_prior_admission_diagnoses=include_prior_admission_diagnoses,
    )


def run_phase5b_governance_pipeline(
    data_source: str = "synthetic",
    source_dir: Path | None = None,
    note_dir: Path | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    split_output_dir: Path | None = None,
    audit_output_path: Path | None = None,
    chunk_size: int | None = None,
    ingestion_config: IngestionConfig | None = None,
    stream_heavy_events: bool = False,
) -> dict[str, Any]:
    """Run Phase 5B ingestion, cohort validation, splitting, gatekeeping, and audit logging."""
    cfg = load_pipeline_config(config_path)
    dataset_cfg = cfg.get("dataset", {})
    effective_ing_cfg = ingestion_config or build_ingestion_config(
        cfg, chunk_size_override=chunk_size
    )

    normalized_source = data_source.strip().lower()
    if source_dir is None:
        if normalized_source == "mimic_iv":
            source_dir = PROJECT_ROOT / dataset_cfg.get("mimic_iv_raw_dir", "data/raw/mimic_iv")
        elif normalized_source == "synthetic":
            source_dir = PROJECT_ROOT / dataset_cfg.get("synthetic_dir", "data/raw/synthetic")
        else:
            source_dir = PROJECT_ROOT / "data/raw/mimic_iii"

    if note_dir is None and normalized_source == "mimic_iv":
        note_dir = PROJECT_ROOT / dataset_cfg.get("mimic_iv_note_dir", "data/raw/mimic_iv_note")

    raw_bundle = ingest_clinical_data(
        data_source=normalized_source,
        source_dir=source_dir,
        note_dir=note_dir,
        age_cap=int(cfg["cohort"].get("mimic_iv_age_cap", 89)),
        ingestion_config=effective_ing_cfg,
        stream_heavy_events=stream_heavy_events,
    )
    validated_bundle, cohort_audit = validate_and_build_cohort(
        raw_bundle,
        min_age_years=int(cfg["cohort"]["min_age_years"]),
        age_cap=int(cfg["cohort"].get("mimic_iv_age_cap", 89)),
        readmission_window_days=int(cfg["task_indices"]["readmission_30d"]["window_days"]),
    )
    split_bundle, split_audit = assign_patient_splits(
        validated_bundle,
        train_ratio=float(cfg["splits"]["train_ratio"]),
        val_ratio=float(cfg["splits"]["val_ratio"]),
        test_ratio=float(cfg["splits"]["test_ratio"]),
        random_seed=int(cfg["random_seed"]),
        save_artifacts=True,
        output_dir=split_output_dir,
    )

    include_prior_dx = bool(
        cfg.get("cohort", {}).get("include_prior_admission_diagnoses", False)
    )
    mortality_task = gatekeep_mortality(
        split_bundle,
        include_prior_admission_diagnoses=include_prior_dx,
    )
    readmission_task = gatekeep_readmission(
        split_bundle,
        include_prior_admission_diagnoses=include_prior_dx,
    )

    audit_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "5B_governance_and_temporal_gatekeeper",
        "dataset_source": normalized_source,
        "provenance": {
            "source_dataset": split_bundle.metadata.get("source_dataset"),
            "is_synthetic": bool(split_bundle.metadata.get("is_synthetic", False)),
            "physionet_dua_required_for_real_data": True,
            "present_tables": split_bundle.metadata.get("present_tables", []),
            "missing_optional_tables": split_bundle.metadata.get("missing_optional_tables", []),
        },
        "pipeline_configuration": {
            "random_seed": int(cfg["random_seed"]),
            "splits": cfg["splits"],
            "cohort": cfg["cohort"],
            "task_indices": cfg["task_indices"],
        },
        "random_seed": int(cfg["random_seed"]),
        "split_ratios": split_audit["split_ratios"],
        "unique_patients": cohort_audit["total_patients_validated"],
        "admissions_count": cohort_audit["total_admissions_validated"],
        "adult_cohort_exclusions": {
            "underage_admissions_excluded": cohort_audit["underage_admissions_excluded"],
            "uncertain_or_missing_age_excluded": cohort_audit["reasons_for_exclusion"][
                "uncertain_or_missing_age_excluded"
            ],
            "age_89_plus_patients_retained": cohort_audit["age_89_plus_patients"],
        },
        "validation_failures_and_warnings": {
            "warning_count": cohort_audit["warning_counts"],
            "warnings": cohort_audit["warnings"],
            "malformed_values": split_bundle.metadata.get("malformed_values", {}),
            "reasons_for_exclusion": cohort_audit["reasons_for_exclusion"],
            "duplicates_detected": cohort_audit["duplicates_detected"],
            "missingness_summary": cohort_audit["missingness_summary"],
        },
        "temporal_rows_accepted_and_rejected": {
            "mortality": {
                "accepted": mortality_task.audit["accepted_rows"],
                "rejected_post_or_at_index": mortality_task.audit["rejected_post_or_at_index_rows"],
            },
            "readmission_30d": {
                "accepted": readmission_task.audit["accepted_rows"],
                "rejected_post_or_at_index": readmission_task.audit["rejected_post_or_at_index_rows"],
            },
        },
        "discharge_summary_exclusions": {
            "mortality": mortality_task.audit["blocked_discharge_summaries"],
            "readmission_30d": readmission_task.audit["blocked_discharge_summaries"],
        },
        "billing_code_exclusions": {
            "mortality": mortality_task.audit["blocked_billing_diagnoses"],
            "readmission_30d": readmission_task.audit["blocked_billing_diagnoses"],
        },
        "prior_admission_diagnosis_controls": {
            "enabled": include_prior_dx,
            "mortality": {
                "prior_admission_diagnoses_attached": mortality_task.audit[
                    "prior_admission_diagnoses_attached"
                ],
                "prior_admission_dx_excluded_concurrent_or_future": mortality_task.audit[
                    "prior_admission_dx_excluded_concurrent_or_future"
                ],
                "prior_admission_dx_excluded_missing_dischtime": mortality_task.audit[
                    "prior_admission_dx_excluded_missing_dischtime"
                ],
                "blocked_billing_diagnoses": mortality_task.audit["blocked_billing_diagnoses"],
            },
            "readmission_30d": {
                "prior_admission_diagnoses_attached": readmission_task.audit[
                    "prior_admission_diagnoses_attached"
                ],
                "prior_admission_dx_excluded_concurrent_or_future": readmission_task.audit[
                    "prior_admission_dx_excluded_concurrent_or_future"
                ],
                "prior_admission_dx_excluded_missing_dischtime": readmission_task.audit[
                    "prior_admission_dx_excluded_missing_dischtime"
                ],
                "blocked_billing_diagnoses": readmission_task.audit["blocked_billing_diagnoses"],
            },
        },
        "competing_death_exclusions": {
            "mortality": mortality_task.audit["excluded_competing_death_admissions"],
            "readmission_30d": readmission_task.audit["excluded_competing_death_admissions"],
        },
        "missing_timestamp_exclusions": {
            "mortality": mortality_task.audit["missing_timestamp_exclusions"],
            "readmission_30d": readmission_task.audit["missing_timestamp_exclusions"],
        },
        "split_counts": {
            "patients": split_audit["patient_counts"],
            "admissions": split_audit["admission_counts"],
            "saved_split_artifacts": split_audit.get("saved_artifacts", {}),
        },
        "patient_overlap_verification": {
            "zero_patient_overlap_verified": split_audit["zero_patient_overlap_verified"],
            "zero_admission_overlap_verified": split_audit["zero_admission_overlap_verified"],
        },
        "pipeline_execution_summary": {
            "status": "completed",
            "icustays_available": bool(split_bundle.metadata.get("icustays_available", False)),
            "chartevents_available": bool(split_bundle.metadata.get("chartevents_available", False)),
            "notes_available": bool(split_bundle.metadata.get("notes_available", False)),
            "admissions_with_icustays": cohort_audit["admissions_with_icustays"],
            "admissions_without_icustays": cohort_audit["admissions_without_icustays"],
            "admissions_with_chartevents": cohort_audit["admissions_with_chartevents"],
            "admissions_without_chartevents": cohort_audit["admissions_without_chartevents"],
            "mortality_admissions": mortality_task.audit["cohort_admissions"],
            "readmission_admissions": readmission_task.audit["cohort_admissions"],
            "chunking_summary": split_bundle.metadata.get("chunking_summary", {}),
        },
    }

    target_audit_path = (
        Path(audit_output_path)
        if audit_output_path is not None
        else PROJECT_ROOT
        / dataset_cfg.get("governance_output_dir", "ml_artifacts/governance")
        / "governance_audit.json"
    )
    target_audit_path.parent.mkdir(parents=True, exist_ok=True)
    with target_audit_path.open("w", encoding="utf-8") as handle:
        json.dump(audit_report, handle, indent=2)

    return {
        "bundle": split_bundle,
        "mortality": mortality_task,
        "readmission_30d": readmission_task,
        "audit": audit_report,
        "audit_path": target_audit_path,
    }
