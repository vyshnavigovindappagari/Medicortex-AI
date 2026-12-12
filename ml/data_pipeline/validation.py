"""Adult cohort validation, MIMIC-IV age policy, FK/duplicate checks, and competing risk."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .ingestion import CANONICAL_COLUMNS, ClinicalBundle


def _compute_admission_ages(
    merged: pd.DataFrame, age_cap: int = 89
) -> tuple[pd.Series, dict[str, int]]:
    """Compute admission ages using MIMIC-IV anchor_age/89+ rules or synthetic DOB."""
    ages = pd.Series(float("nan"), index=merged.index, dtype="float64")
    policy_counts = {"mimic_iv_uncapped": 0, "mimic_iv_89_plus_capped": 0, "synthetic_dob": 0}

    has_anchor = merged["anchor_age"].notna()
    if has_anchor.any():
        anchor_age = merged.loc[has_anchor, "anchor_age"].astype(float)
        capped = anchor_age >= float(age_cap)
        anchor_year = merged.loc[has_anchor, "anchor_year"]
        admit_year = merged.loc[has_anchor, "admittime"].dt.year

        computed = anchor_age.copy()
        uncapped_with_year = (~capped) & anchor_year.notna() & admit_year.notna()
        computed.loc[uncapped_with_year] = (
            anchor_age.loc[uncapped_with_year]
            + (
                admit_year.loc[uncapped_with_year].astype(float)
                - anchor_year.loc[uncapped_with_year].astype(float)
            )
        )
        # Age-89+ convention: keep capped >= age_cap without reconstructing exact age
        computed.loc[capped] = float(age_cap)
        ages.loc[has_anchor] = computed
        policy_counts["mimic_iv_89_plus_capped"] = int(capped.sum())
        policy_counts["mimic_iv_uncapped"] = int((~capped).sum())

    # Fallback ONLY for synthetic/MIMIC-III-compat rows without anchor_age
    has_dob_only = (~has_anchor) & merged["dob"].notna() & merged["admittime"].notna()
    if has_dob_only.any():
        delta_days = (
            merged.loc[has_dob_only, "admittime"].dt.tz_convert("UTC")
            - merged.loc[has_dob_only, "dob"].dt.tz_convert("UTC")
        ).dt.total_seconds() / 86400.0
        ages.loc[has_dob_only] = delta_days / 365.2425
        policy_counts["synthetic_dob"] = int(has_dob_only.sum())

    return ages, policy_counts


def _compute_missingness_summary(bundle: ClinicalBundle) -> dict[str, dict[str, int]]:
    """Summarize null/missing values across key clinical columns."""
    checks: dict[str, tuple[pd.DataFrame, tuple[str, ...]]] = {
        "patients": (bundle.patients, ("subject_id", "gender", "dod")),
        "admissions": (bundle.admissions, ("subject_id", "hadm_id", "admittime", "dischtime", "deathtime")),
        "icustays": (bundle.icustays, ("subject_id", "hadm_id", "stay_id", "intime", "outtime")),
        "chartevents": (bundle.chartevents, ("hadm_id", "stay_id", "charttime", "valuenum", "valueuom")),
        "labevents": (bundle.labevents, ("hadm_id", "charttime", "valuenum", "valueuom")),
        "clinical_notes": (bundle.clinical_notes, ("hadm_id", "charttime", "text")),
        "diagnoses": (bundle.diagnoses, ("hadm_id", "icd_code", "recorded_time")),
        "prescriptions": (bundle.prescriptions, ("hadm_id", "starttime", "stoptime", "drug")),
    }
    summary: dict[str, dict[str, int]] = {}
    for table_name, (df, cols) in checks.items():
        summary[table_name] = {
            col: int(df[col].isna().sum()) if col in df.columns else 0 for col in cols
        }
    return summary


def validate_and_build_cohort(
    bundle: ClinicalBundle,
    min_age_years: int = 18,
    age_cap: int = 89,
    readmission_window_days: int = 30,
) -> tuple[ClinicalBundle, dict[str, Any]]:
    """Validate schemas, keys, duplicates, adult cohort (>=18), and task labels."""
    for table_name, expected_cols in CANONICAL_COLUMNS.items():
        df = getattr(bundle, table_name)
        missing_cols = [c for c in expected_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Canonical table '{table_name}' missing required columns: {missing_cols}"
            )

    warnings: list[str] = list(bundle.metadata.get("warnings", []))
    reasons_for_exclusion: dict[str, int] = {}

    patients = bundle.patients.copy()
    admissions = bundle.admissions.copy()
    icustays = bundle.icustays.copy()

    raw_counts = {
        "patients": int(len(patients)),
        "admissions": int(len(admissions)),
        "icustays": int(len(icustays)),
        "chartevents": int(len(bundle.chartevents)),
        "labevents": int(len(bundle.labevents)),
        "clinical_notes": int(len(bundle.clinical_notes)),
        "diagnoses": int(len(bundle.diagnoses)),
        "prescriptions": int(len(bundle.prescriptions)),
    }

    # Provenance consistency check
    is_synth_source = bundle.metadata.get("data_source") == "synthetic"
    provenance_valid = True
    if is_synth_source and not patients.empty:
        if not bool(patients["is_synthetic"].all()):
            provenance_valid = False
            warnings.append("Synthetic source contains rows not flagged is_synthetic=True.")

    # Identifier & duplicate checks on patients and admissions
    invalid_pat_id_mask = patients["subject_id"].isna() | (patients["subject_id"] <= 0)
    reasons_for_exclusion["invalid_patient_subject_id"] = int(invalid_pat_id_mask.sum())
    patients = patients[~invalid_pat_id_mask].copy()

    dup_pat_mask = patients.duplicated(subset=["subject_id"], keep="first")
    dup_patients = int(dup_pat_mask.sum())
    if dup_patients > 0:
        warnings.append(f"Detected and deduplicated {dup_patients} duplicate patient subject_id rows.")
    reasons_for_exclusion["duplicate_patients"] = dup_patients
    patients = patients[~dup_pat_mask].copy()

    invalid_adm_id_mask = (
        admissions["subject_id"].isna()
        | (admissions["subject_id"] <= 0)
        | admissions["hadm_id"].isna()
        | (admissions["hadm_id"] <= 0)
        | admissions["admittime"].isna()
    )
    reasons_for_exclusion["invalid_admission_ids_or_admittime"] = int(invalid_adm_id_mask.sum())
    admissions = admissions[~invalid_adm_id_mask].copy()

    dup_adm_mask = admissions.duplicated(subset=["hadm_id"], keep="first")
    dup_admissions = int(dup_adm_mask.sum())
    if dup_admissions > 0:
        warnings.append(f"Detected and deduplicated {dup_admissions} duplicate admission hadm_id rows.")
    reasons_for_exclusion["duplicate_admissions"] = dup_admissions
    admissions = admissions[~dup_adm_mask].copy()

    # Patient foreign key check for admissions
    valid_patient_ids = set(patients["subject_id"].astype(int))
    orphan_adm_mask = ~admissions["subject_id"].astype(int).isin(valid_patient_ids)
    reasons_for_exclusion["orphan_admissions_missing_patient"] = int(orphan_adm_mask.sum())
    admissions = admissions[~orphan_adm_mask].copy()

    # Temporal consistency on admissions
    invalid_time_mask = (
        (admissions["dischtime"].notna() & (admissions["dischtime"] < admissions["admittime"]))
        | (admissions["deathtime"].notna() & (admissions["deathtime"] < admissions["admittime"]))
    )
    reasons_for_exclusion["invalid_admission_timestamps"] = int(invalid_time_mask.sum())
    admissions = admissions[~invalid_time_mask].copy()

    # Adult cohort policy check (MIMIC-IV anchor_age + 89+ cap, or synthetic DOB)
    merged = admissions.merge(
        patients[["subject_id", "anchor_age", "anchor_year", "is_age_89_plus", "dob"]],
        on="subject_id",
        how="left",
    )
    merged["age_at_admission"], age_policy_counts = _compute_admission_ages(
        merged, age_cap=age_cap
    )
    missing_age_mask = merged["age_at_admission"].isna()
    underage_mask = (~missing_age_mask) & (merged["age_at_admission"] < float(min_age_years))
    adult_mask = (~missing_age_mask) & (merged["age_at_admission"] >= float(min_age_years))

    reasons_for_exclusion["uncertain_or_missing_age_excluded"] = int(missing_age_mask.sum())
    reasons_for_exclusion["underage_admissions_excluded"] = int(underage_mask.sum())

    admissions = merged.loc[
        adult_mask,
        [
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "deathtime",
            "admission_type",
            "hospital_expire_flag",
            "is_synthetic",
            "age_at_admission",
            "is_age_89_plus",
        ],
    ].copy()

    # Mortality 24h landmark & competing-risk flag
    admissions["mortality_index_time"] = admissions["admittime"] + pd.Timedelta(hours=24)
    admissions["mortality_label"] = (
        (admissions["hospital_expire_flag"] == 1) | admissions["deathtime"].notna()
    ).astype(int)
    admissions["competing_death_flag"] = admissions["mortality_label"] == 1

    # 30-day readmission label computed strictly for alive-at-discharge admissions
    admissions = admissions.sort_values(["subject_id", "admittime", "hadm_id"]).reset_index(
        drop=True
    )
    admissions["next_admittime"] = admissions.groupby("subject_id")["admittime"].shift(-1)
    admissions["readmission_30d_label"] = pd.Series(
        pd.NA, index=admissions.index, dtype="Int64"
    )

    alive_disch_mask = (~admissions["competing_death_flag"]) & admissions["dischtime"].notna()
    gap_seconds = (
        admissions.loc[alive_disch_mask, "next_admittime"]
        - admissions.loc[alive_disch_mask, "dischtime"]
    ).dt.total_seconds()
    window_seconds = float(readmission_window_days) * 86400.0
    is_readmitted = gap_seconds.notna() & (gap_seconds > 0.0) & (gap_seconds <= window_seconds)
    admissions.loc[alive_disch_mask, "readmission_30d_label"] = is_readmitted.astype("Int64")
    admissions = admissions.drop(columns=["next_admittime"])

    # Filter patients and child tables to validated adult admissions
    cohort_subject_ids = set(admissions["subject_id"].astype(int))
    cohort_hadm_ids = set(admissions["hadm_id"].astype(int))
    patients_before_cohort = len(patients)
    patients = patients[patients["subject_id"].astype(int).isin(cohort_subject_ids)].copy()
    reasons_for_exclusion["patients_with_no_adult_admissions"] = int(
        patients_before_cohort - len(patients)
    )

    # ICU stay validation (subject_id <-> hadm_id match, duplicate stay_id, outtime >= intime)
    dup_icustays = 0
    invalid_icu_rel = 0
    invalid_icu_time = 0
    if not icustays.empty:
        dup_stay_mask = icustays.duplicated(subset=["stay_id"], keep="first")
        dup_icustays = int(dup_stay_mask.sum())
        icustays = icustays[~dup_stay_mask].copy()

        adm_sub_map = admissions.set_index("hadm_id")["subject_id"].to_dict()
        icu_hadm_ok = icustays["hadm_id"].notna() & icustays["hadm_id"].isin(cohort_hadm_ids)
        icu_sub_ok = icu_hadm_ok & (
            icustays["subject_id"].astype("Int64")
            == icustays["hadm_id"].map(adm_sub_map).astype("Int64")
        )
        invalid_icu_rel = int((~icu_sub_ok).sum())
        icustays = icustays[icu_sub_ok].copy()

        icu_time_bad = icustays["outtime"].notna() & (icustays["outtime"] < icustays["intime"])
        invalid_icu_time = int(icu_time_bad.sum())
        icustays = icustays[~icu_time_bad].copy()

    reasons_for_exclusion["duplicate_icustays"] = dup_icustays
    reasons_for_exclusion["invalid_icustay_admission_or_subject"] = invalid_icu_rel
    reasons_for_exclusion["invalid_icustay_timestamps"] = invalid_icu_time

    def _filter_by_hadm(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        if df.empty:
            return df.copy(), 0
        mask = df["hadm_id"].notna() & df["hadm_id"].isin(cohort_hadm_ids)
        return df[mask].copy(), int((~mask).sum())

    chartevents, orphan_charts = _filter_by_hadm(bundle.chartevents)
    labevents, orphan_labs = _filter_by_hadm(bundle.labevents)
    clinical_notes, orphan_notes = _filter_by_hadm(bundle.clinical_notes)
    diagnoses, orphan_diags = _filter_by_hadm(bundle.diagnoses)
    prescriptions, orphan_rxs = _filter_by_hadm(bundle.prescriptions)

    # Preserve stay_id relationship integrity when icustays are present
    invalid_stay_charts = 0
    if not icustays.empty and not chartevents.empty:
        valid_stay_ids = set(icustays["stay_id"].dropna().astype(int))
        stay_mask = chartevents["stay_id"].isna() | chartevents["stay_id"].isin(valid_stay_ids)
        invalid_stay_charts = int((~stay_mask).sum())
        if invalid_stay_charts > 0:
            warnings.append(
                f"Rejected {invalid_stay_charts} chartevents referencing unknown stay_id."
            )
        chartevents = chartevents[stay_mask].copy()

    reasons_for_exclusion["orphan_or_outpatient_chartevents"] = orphan_charts
    reasons_for_exclusion["orphan_or_outpatient_labevents"] = orphan_labs
    reasons_for_exclusion["orphan_clinical_notes"] = orphan_notes
    reasons_for_exclusion["orphan_diagnoses"] = orphan_diags
    reasons_for_exclusion["orphan_prescriptions"] = orphan_rxs
    reasons_for_exclusion["invalid_stay_id_chartevents"] = invalid_stay_charts

    hadms_with_icu = (
        set(icustays["hadm_id"].dropna().astype(int)) if not icustays.empty else set()
    )
    hadms_with_charts = (
        set(chartevents["hadm_id"].dropna().astype(int)) if not chartevents.empty else set()
    )

    validated_bundle = ClinicalBundle(
        patients=patients.reset_index(drop=True),
        admissions=admissions.reset_index(drop=True),
        icustays=icustays.reset_index(drop=True),
        chartevents=chartevents.reset_index(drop=True),
        labevents=labevents.reset_index(drop=True),
        clinical_notes=clinical_notes.reset_index(drop=True),
        diagnoses=diagnoses.reset_index(drop=True),
        prescriptions=prescriptions.reset_index(drop=True),
        d_items=bundle.d_items,
        d_labitems=bundle.d_labitems,
        d_icd_diagnoses=bundle.d_icd_diagnoses,
        metadata={
            **bundle.metadata,
            "cohort_validated": True,
            "provenance_valid": provenance_valid,
        },
    )

    accepted_counts = {
        "patients": int(len(validated_bundle.patients)),
        "admissions": int(len(validated_bundle.admissions)),
        "icustays": int(len(validated_bundle.icustays)),
        "chartevents": int(len(validated_bundle.chartevents)),
        "labevents": int(len(validated_bundle.labevents)),
        "clinical_notes": int(len(validated_bundle.clinical_notes)),
        "diagnoses": int(len(validated_bundle.diagnoses)),
        "prescriptions": int(len(validated_bundle.prescriptions)),
    }
    rejected_counts = {k: raw_counts[k] - accepted_counts[k] for k in raw_counts}

    audit = {
        "total_rows": raw_counts,
        "accepted_rows": accepted_counts,
        "rejected_rows": rejected_counts,
        "warning_counts": len(warnings),
        "warnings": warnings,
        "reasons_for_exclusion": reasons_for_exclusion,
        "duplicates_detected": {
            "patients": dup_patients,
            "admissions": dup_admissions,
            "icustays": dup_icustays,
        },
        "provenance_valid": provenance_valid,
        "adult_cohort_policy": {
            "min_age_years": min_age_years,
            "mimic_iv_age_cap": age_cap,
            "exact_age_from_shifted_dates_prohibited": True,
            "uncertain_age_excluded": True,
            "age_source_counts": age_policy_counts,
        },
        "missingness_summary": _compute_missingness_summary(validated_bundle),
        "total_patients_validated": accepted_counts["patients"],
        "age_89_plus_patients": int(validated_bundle.patients["is_age_89_plus"].sum())
        if not validated_bundle.patients.empty
        else 0,
        "total_admissions_validated": accepted_counts["admissions"],
        "underage_admissions_excluded": reasons_for_exclusion["underage_admissions_excluded"],
        "mortality_positive_admissions": int((admissions["mortality_label"] == 1).sum()),
        "in_hospital_deaths_excluded_from_readmission": int(
            admissions["competing_death_flag"].sum()
        ),
        "readmission_eligible_admissions": int(alive_disch_mask.sum()),
        "readmission_positive_admissions": int((admissions["readmission_30d_label"] == 1).sum()),
        "admissions_with_icustays": len(cohort_hadm_ids & hadms_with_icu),
        "admissions_without_icustays": len(cohort_hadm_ids - hadms_with_icu),
        "admissions_with_chartevents": len(cohort_hadm_ids & hadms_with_charts),
        "admissions_without_chartevents": len(cohort_hadm_ids - hadms_with_charts),
    }
    return validated_bundle, audit
