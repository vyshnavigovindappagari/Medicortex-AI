"""Unit tests for Phase 5B temporal gatekeeper, strict cutoffs, and leakage prevention."""

import pandas as pd

from ml.data_pipeline.ingestion import ClinicalBundle
from ml.data_pipeline.temporal_gatekeeper import gatekeep_mortality, gatekeep_readmission


def _build_leakage_bundle() -> ClinicalBundle:
    admit = pd.Timestamp("2150-01-01 08:00:00+00:00")
    index_24h = admit + pd.Timedelta(hours=24)  # 2150-01-02 08:00:00Z
    disch = admit + pd.Timedelta(days=4)        # 2150-01-05 08:00:00Z

    patients = pd.DataFrame(
        [
            {"subject_id": 1, "gender": "F", "anchor_age": 55, "anchor_year": 2150, "anchor_year_group": "2017", "is_age_89_plus": False, "dob": pd.NaT, "dod": pd.NaT, "is_synthetic": True, "source_dataset": "synthetic", "split_group": "train"},
            {"subject_id": 2, "gender": "M", "anchor_age": 70, "anchor_year": 2150, "anchor_year_group": "2017", "is_age_89_plus": False, "dob": pd.NaT, "dod": pd.NaT, "is_synthetic": True, "source_dataset": "synthetic", "split_group": "val"},
        ]
    )
    admissions = pd.DataFrame(
        [
            {"subject_id": 1, "hadm_id": 100, "admittime": admit, "dischtime": disch, "deathtime": pd.NaT, "admission_type": "EMERGENCY", "hospital_expire_flag": 0, "is_synthetic": True, "age_at_admission": 55.0, "is_age_89_plus": False, "mortality_index_time": index_24h, "mortality_label": 0, "competing_death_flag": False, "readmission_30d_label": 1, "split_group": "train"},
            {"subject_id": 2, "hadm_id": 200, "admittime": admit, "dischtime": disch, "deathtime": disch, "admission_type": "EMERGENCY", "hospital_expire_flag": 1, "is_synthetic": True, "age_at_admission": 70.0, "is_age_89_plus": False, "mortality_index_time": index_24h, "mortality_label": 1, "competing_death_flag": True, "readmission_30d_label": pd.NA, "split_group": "val"},
        ]
    )

    # Measurements: strictly pre-24h, EXACT boundary == 24h, post-24h pre-disch, == disch, missing timestamp
    chartevents = pd.DataFrame(
        [
            {"subject_id": 1, "hadm_id": 100, "stay_id": pd.NA, "itemid": 220045, "item_label": "HR", "charttime": index_24h - pd.Timedelta(seconds=1), "valuenum": 80, "valueuom": "bpm", "is_synthetic": True, "split_group": "train"},
            {"subject_id": 1, "hadm_id": 100, "stay_id": pd.NA, "itemid": 220045, "item_label": "HR", "charttime": index_24h, "valuenum": 85, "valueuom": "bpm", "is_synthetic": True, "split_group": "train"},
            {"subject_id": 1, "hadm_id": 100, "stay_id": pd.NA, "itemid": 220045, "item_label": "HR", "charttime": disch - pd.Timedelta(hours=1), "valuenum": 75, "valueuom": "bpm", "is_synthetic": True, "split_group": "train"},
            {"subject_id": 1, "hadm_id": 100, "stay_id": pd.NA, "itemid": 220045, "item_label": "HR", "charttime": disch, "valuenum": 72, "valueuom": "bpm", "is_synthetic": True, "split_group": "train"},
            {"subject_id": 1, "hadm_id": 100, "stay_id": pd.NA, "itemid": 220045, "item_label": "HR", "charttime": pd.NaT, "valuenum": 90, "valueuom": "bpm", "is_synthetic": True, "split_group": "train"},
        ]
    )
    labevents = pd.DataFrame(
        [
            {"labevent_id": 1, "subject_id": 1, "hadm_id": 100, "itemid": 50912, "item_label": "Cr", "charttime": admit + pd.Timedelta(hours=2), "valuenum": 1.0, "valueuom": "mg/dL", "flag": "", "is_synthetic": True, "split_group": "train"},
            {"labevent_id": 2, "subject_id": 1, "hadm_id": 100, "itemid": 50912, "item_label": "Cr", "charttime": disch + pd.Timedelta(hours=1), "valuenum": 1.2, "valueuom": "mg/dL", "flag": "", "is_synthetic": True, "split_group": "train"},
        ]
    )
    clinical_notes = pd.DataFrame(
        [
            {"note_id": "N_PRE", "subject_id": 1, "hadm_id": 100, "note_type": "Nursing", "charttime": admit + pd.Timedelta(hours=4), "text": "Pre-index note", "is_discharge_summary": False, "is_synthetic": True, "split_group": "train"},
            {"note_id": "N_DISCH", "subject_id": 1, "hadm_id": 100, "note_type": "DS", "charttime": disch - pd.Timedelta(hours=2), "text": "Discharge summary", "is_discharge_summary": True, "is_synthetic": True, "split_group": "train"},
        ]
    )
    diagnoses = pd.DataFrame(
        [
            {"subject_id": 1, "hadm_id": 100, "seq_num": 1, "icd_code": "4280", "icd_version": 9, "icd_title": "CHF", "recorded_time": admit + pd.Timedelta(hours=3), "is_billing_code": False, "is_synthetic": True, "split_group": "train"},
            {"subject_id": 1, "hadm_id": 100, "seq_num": 2, "icd_code": "4019", "icd_version": 9, "icd_title": "HTN", "recorded_time": disch - pd.Timedelta(hours=1), "is_billing_code": True, "is_synthetic": True, "split_group": "train"},
        ]
    )
    prescriptions = pd.DataFrame(
        [
            {"subject_id": 1, "hadm_id": 100, "starttime": admit + pd.Timedelta(hours=5), "stoptime": disch, "drug": "SynthAspirin", "dose_val_rx": "81", "dose_unit_rx": "mg", "route": "PO", "is_historical": False, "is_synthetic": True, "split_group": "train"},
            {"subject_id": 1, "hadm_id": 100, "starttime": index_24h, "stoptime": disch, "drug": "SynthLisinopril", "dose_val_rx": "10", "dose_unit_rx": "mg", "route": "PO", "is_historical": False, "is_synthetic": True, "split_group": "train"},
        ]
    )

    return ClinicalBundle(
        patients=patients,
        admissions=admissions,
        icustays=pd.DataFrame(columns=["subject_id", "hadm_id", "stay_id"]),
        chartevents=chartevents,
        labevents=labevents,
        clinical_notes=clinical_notes,
        diagnoses=diagnoses,
        prescriptions=prescriptions,
    )


def test_mortality_gatekeeper_strict_cutoff_and_exclusions() -> None:
    """Verify mortality enforces strict < 24h, drops missing timestamps, and separates labels."""
    bundle = _build_leakage_bundle()
    mort = gatekeep_mortality(bundle)

    # Strict < rejects exact == index_time, post-index, and NaT
    assert len(mort.chartevents) == 1
    assert mort.audit["rejected_post_or_at_index_rows"]["chartevents"] == 3
    assert mort.audit["missing_timestamp_exclusions"]["chartevents"] == 1
    assert mort.audit["blocked_discharge_summaries"] == 1
    assert mort.audit["blocked_billing_diagnoses"] == 1
    assert list(mort.clinical_notes["note_id"]) == ["N_PRE"]
    assert list(mort.diagnoses["icd_code"]) == ["4280"]
    assert list(mort.prescriptions["drug"]) == ["SynthAspirin"]

    # Features never contain outcome or post-index columns
    forbidden = {"mortality_label", "readmission_30d_label", "hospital_expire_flag", "deathtime", "dischtime", "competing_death_flag"}
    assert forbidden.isdisjoint(set(mort.features_admissions.columns))
    assert set(mort.labels["hadm_id"]) == {100, 200}


def test_readmission_gatekeeper_competing_death_and_discharge_cutoffs() -> None:
    """Verify readmission excludes competing deaths, discharge artifacts, and >= dischtime."""
    bundle = _build_leakage_bundle()
    readm = gatekeep_readmission(bundle)

    # Competing in-hospital death hadm 200 excluded
    assert list(readm.admissions["hadm_id"]) == [100]
    assert readm.audit["excluded_competing_death_admissions"] == 1

    # Strict < dischtime retains 2 pre-discharge chartevents, blocks == index_time (== dischtime) & NaT
    assert len(readm.chartevents) == 3  # -1s from 24h, == 24h (< disch), and disch - 1h
    assert readm.audit["rejected_post_or_at_index_rows"]["chartevents"] == 1
    assert readm.audit["missing_timestamp_exclusions"]["chartevents"] == 1

    # Discharge summaries & billing codes blocked from predictors
    assert readm.audit["blocked_discharge_summaries"] == 1
    assert readm.audit["blocked_billing_diagnoses"] == 1
    assert "readmission_30d_label" not in readm.features_admissions.columns
