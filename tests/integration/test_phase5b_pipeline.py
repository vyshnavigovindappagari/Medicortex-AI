"""End-to-end integration tests for Phase 5B (synthetic and MIMIC-IV-shaped pipelines)."""

import json
from pathlib import Path

import pandas as pd

from ml.data_pipeline.temporal_gatekeeper import run_phase5b_governance_pipeline


def test_phase5b_end_to_end_synthetic_and_governance_audit(tmp_path: Path) -> None:
    """Verify full Phase 5B run on Phase 5A synthetic fixtures using isolated temp outputs."""
    split_dir = tmp_path / "processed"
    audit_path = tmp_path / "governance" / "governance_audit.json"

    result = run_phase5b_governance_pipeline(
        data_source="synthetic",
        split_output_dir=split_dir,
        audit_output_path=audit_path,
    )
    audit = result["audit"]

    assert audit_path.exists()
    assert (split_dir / "patient_splits.csv").exists()
    assert (split_dir / "split_summary.json").exists()

    saved = json.loads(audit_path.read_text(encoding="utf-8"))
    required_keys = {
        "dataset_source",
        "provenance",
        "pipeline_configuration",
        "random_seed",
        "split_ratios",
        "unique_patients",
        "admissions_count",
        "adult_cohort_exclusions",
        "validation_failures_and_warnings",
        "temporal_rows_accepted_and_rejected",
        "discharge_summary_exclusions",
        "billing_code_exclusions",
        "competing_death_exclusions",
        "missing_timestamp_exclusions",
        "split_counts",
        "patient_overlap_verification",
        "pipeline_execution_summary",
    }
    assert required_keys.issubset(saved.keys())
    assert saved["provenance"]["is_synthetic"] is True
    assert saved["provenance"]["source_dataset"] == "synthetic_mimic_iii_compat"
    assert saved["patient_overlap_verification"]["zero_patient_overlap_verified"] is True
    assert saved["patient_overlap_verification"]["zero_admission_overlap_verified"] is True
    assert saved["adult_cohort_exclusions"]["underage_admissions_excluded"] > 0
    assert saved["competing_death_exclusions"]["readmission_30d"] > 0

    # Ensure raw clinical note text is never written to audit JSON
    audit_text = audit_path.read_text(encoding="utf-8")
    assert "[SYNTHETIC_CLINICAL_NOTE_FOR_TESTING]" not in audit_text
    assert "[SYNTHETIC_DISCHARGE_SUMMARY_FOR_TESTING]" not in audit_text


def test_phase5b_end_to_end_mimic_iv_shaped_fixtures(tmp_path: Path) -> None:
    """Verify full Phase 5B run on synthetic MIMIC-IV hosp/icu/note fixtures."""
    mimic_dir = tmp_path / "mimic_iv"
    hosp = mimic_dir / "hosp"
    icu = mimic_dir / "icu"
    note = tmp_path / "mimic_iv_note"
    hosp.mkdir(parents=True)
    icu.mkdir(parents=True)
    note.mkdir(parents=True)

    pd.DataFrame(
        [
            {"subject_id": 1, "gender": "M", "anchor_age": 35, "anchor_year": 2150, "anchor_year_group": "2014 - 2016", "dod": ""},
            {"subject_id": 2, "gender": "F", "anchor_age": 91, "anchor_year": 2170, "anchor_year_group": "2017 - 2019", "dod": "2170-03-04"},
            {"subject_id": 3, "gender": "M", "anchor_age": 62, "anchor_year": 2160, "anchor_year_group": "2017 - 2019", "dod": ""},
            {"subject_id": 4, "gender": "F", "anchor_age": 15, "anchor_year": 2155, "anchor_year_group": "2014 - 2016", "dod": ""},
        ]
    ).to_csv(hosp / "patients.csv", index=False)

    pd.DataFrame(
        [
            {"subject_id": 1, "hadm_id": 10, "admittime": "2150-01-01 08:00:00", "dischtime": "2150-01-04 12:00:00", "deathtime": "", "admission_type": "EW EMER.", "hospital_expire_flag": 0},
            {"subject_id": 1, "hadm_id": 11, "admittime": "2150-01-12 08:00:00", "dischtime": "2150-01-16 12:00:00", "deathtime": "", "admission_type": "EW EMER.", "hospital_expire_flag": 0},
            {"subject_id": 2, "hadm_id": 20, "admittime": "2170-03-01 06:00:00", "dischtime": "2170-03-04 14:00:00", "deathtime": "2170-03-04 14:00:00", "admission_type": "EW EMER.", "hospital_expire_flag": 1},
            {"subject_id": 3, "hadm_id": 30, "admittime": "2160-05-01 09:00:00", "dischtime": "2160-05-05 11:00:00", "deathtime": "", "admission_type": "ELECTIVE", "hospital_expire_flag": 0},
            {"subject_id": 4, "hadm_id": 40, "admittime": "2155-02-01 09:00:00", "dischtime": "2155-02-03 11:00:00", "deathtime": "", "admission_type": "ELECTIVE", "hospital_expire_flag": 0},
        ]
    ).to_csv(hosp / "admissions.csv", index=False)

    pd.DataFrame(
        [{"subject_id": 2, "hadm_id": 20, "stay_id": 200, "first_careunit": "MICU", "last_careunit": "MICU", "intime": "2170-03-01 07:00:00", "outtime": "2170-03-04 14:00:00", "los": 3.29}]
    ).to_csv(icu / "icustays.csv", index=False)

    pd.DataFrame(
        [{"subject_id": 2, "hadm_id": 20, "stay_id": 200, "itemid": 220045, "charttime": "2170-03-01 10:00:00", "valuenum": 102, "valueuom": "bpm"}]
    ).to_csv(icu / "chartevents.csv", index=False)

    pd.DataFrame(
        [{"labevent_id": 1, "subject_id": 1, "hadm_id": 10, "itemid": 50912, "charttime": "2150-01-01 12:00:00", "valuenum": 1.0, "valueuom": "mg/dL"}]
    ).to_csv(hosp / "labevents.csv", index=False)

    pd.DataFrame(
        [{"note_id": "R1", "subject_id": 2, "hadm_id": 20, "note_type": "RR", "charttime": "2170-03-01 11:00:00", "text": "Pre-index synthetic note"}]
    ).to_csv(note / "radiology.csv", index=False)

    split_dir = tmp_path / "processed"
    audit_path = tmp_path / "governance" / "governance_audit.json"

    res = run_phase5b_governance_pipeline(
        data_source="mimic_iv",
        source_dir=mimic_dir,
        note_dir=note,
        split_output_dir=split_dir,
        audit_output_path=audit_path,
    )
    audit = res["audit"]
    assert audit["dataset_source"] == "mimic_iv"
    assert audit["provenance"]["is_synthetic"] is False
    assert audit["unique_patients"] == 3
    assert audit["adult_cohort_exclusions"]["underage_admissions_excluded"] == 1
    assert audit["adult_cohort_exclusions"]["age_89_plus_patients_retained"] == 1
    assert audit["pipeline_execution_summary"]["admissions_with_icustays"] == 1
    assert audit["pipeline_execution_summary"]["admissions_without_icustays"] == 3
    assert audit["competing_death_exclusions"]["readmission_30d"] == 1
