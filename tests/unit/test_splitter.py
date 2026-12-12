"""Unit tests for Phase 5B deterministic patient-level 70/15/15 splitting."""

import json
from pathlib import Path

import pandas as pd

from ml.data_pipeline.ingestion import ClinicalBundle
from ml.data_pipeline.splitter import assign_patient_splits


def _make_bundle(n_patients: int = 20) -> ClinicalBundle:
    pat_rows = []
    adm_rows = []
    hadm_id = 1000
    for sid in range(1, n_patients + 1):
        pat_rows.append(
            {
                "subject_id": sid,
                "gender": "F" if sid % 2 == 0 else "M",
                "anchor_age": 50 + (sid % 30),
                "anchor_year": 2150,
                "anchor_year_group": "2017 - 2019",
                "is_age_89_plus": False,
                "dob": pd.NaT,
                "dod": pd.NaT,
                "is_synthetic": True,
                "source_dataset": "synthetic_test",
            }
        )
        n_adm = 2 if sid <= 5 else 1
        for k in range(n_adm):
            admit = pd.Timestamp("2150-01-01", tz="UTC") + pd.Timedelta(days=30 * k)
            adm_rows.append(
                {
                    "subject_id": sid,
                    "hadm_id": hadm_id,
                    "admittime": admit,
                    "dischtime": admit + pd.Timedelta(days=3),
                    "deathtime": pd.NaT,
                    "admission_type": "EMERGENCY",
                    "hospital_expire_flag": 1 if (sid % 5 == 0 and k == n_adm - 1) else 0,
                    "is_synthetic": True,
                    "age_at_admission": 50.0,
                    "is_age_89_plus": False,
                    "mortality_index_time": admit + pd.Timedelta(hours=24),
                    "mortality_label": 1 if (sid % 5 == 0 and k == n_adm - 1) else 0,
                    "competing_death_flag": (sid % 5 == 0 and k == n_adm - 1),
                    "readmission_30d_label": 0,
                }
            )
            hadm_id += 1

    empty = pd.DataFrame(columns=["subject_id", "hadm_id"])
    return ClinicalBundle(
        patients=pd.DataFrame(pat_rows),
        admissions=pd.DataFrame(adm_rows),
        icustays=empty.copy(),
        chartevents=empty.copy(),
        labevents=empty.copy(),
        clinical_notes=empty.copy(),
        diagnoses=empty.copy(),
        prescriptions=empty.copy(),
    )


def test_deterministic_patient_level_split_and_zero_overlap(tmp_path: Path) -> None:
    """Verify deterministic 70/15/15 split, multi-admission grouping, and saved artifacts."""
    bundle = _make_bundle(n_patients=20)
    out_a = tmp_path / "split_a"
    out_b = tmp_path / "split_b"

    split_a, audit_a = assign_patient_splits(bundle, random_seed=42, output_dir=out_a)
    split_b, _ = assign_patient_splits(bundle, random_seed=42, output_dir=out_b)

    pd.testing.assert_frame_equal(
        split_a.patients[["subject_id", "split_group"]],
        split_b.patients[["subject_id", "split_group"]],
    )
    assert audit_a["zero_patient_overlap_verified"] is True
    assert audit_a["zero_admission_overlap_verified"] is True
    assert sum(audit_a["patient_counts"].values()) == 20
    assert split_a.admissions.groupby("subject_id")["split_group"].nunique().max() == 1

    # Saved artifacts exist under output_dir
    assert (out_a / "patient_splits.csv").exists()
    summary = json.loads((out_a / "split_summary.json").read_text(encoding="utf-8"))
    assert summary["patient_counts"] == audit_a["patient_counts"]


def test_small_dataset_split_rounding_safety(tmp_path: Path) -> None:
    """Verify small cohorts assign every patient cleanly without losing rows."""
    small = _make_bundle(n_patients=4)
    split_bundle, audit = assign_patient_splits(
        small, random_seed=42, save_artifacts=False, output_dir=tmp_path
    )
    assert sum(audit["patient_counts"].values()) == 4
    assert split_bundle.patients["split_group"].isin(["train", "val", "test"]).all()
