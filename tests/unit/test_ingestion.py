"""Unit tests for Phase 5B clinical data ingestion (synthetic and MIMIC-IV adapters)."""

from pathlib import Path

import pandas as pd
import pytest

from ml.data_pipeline.ingestion import ingest_clinical_data
from ml.data_pipeline.synthetic_generator import PROJECT_ROOT


def _build_mimic_iv_dir(root: Path, include_optional: bool = True) -> Path:
    hosp = root / "hosp"
    icu = root / "icu"
    note = root / "note"
    hosp.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {"subject_id": 10, "gender": "F", "anchor_age": 48, "anchor_year": 2150, "anchor_year_group": "2014 - 2016", "dod": ""},
            {"subject_id": 11, "gender": "M", "anchor_age": 91, "anchor_year": 2170, "anchor_year_group": "2017 - 2019", "dod": ""},
        ]
    ).to_csv(hosp / "patients.csv", index=False)

    pd.DataFrame(
        [
            {"subject_id": 10, "hadm_id": 1001, "admittime": "2150-05-01 08:00:00", "dischtime": "2150-05-05 12:00:00", "deathtime": "", "admission_type": "EW EMER.", "hospital_expire_flag": 0},
            {"subject_id": 11, "hadm_id": 1002, "admittime": "2170-06-01 09:00:00", "dischtime": "2170-06-06 10:00:00", "deathtime": "", "admission_type": "URGENT", "hospital_expire_flag": 0},
        ]
    ).to_csv(hosp / "admissions.csv", index=False)

    if include_optional:
        icu.mkdir(parents=True, exist_ok=True)
        note.mkdir(parents=True, exist_ok=True)

        pd.DataFrame([{"itemid": 50912, "label": "Creatinine", "category": "Chemistry"}]).to_csv(
            hosp / "d_labitems.csv", index=False
        )
        pd.DataFrame(
            [{"icd_code": "I509", "icd_version": 10, "long_title": "Heart failure, unspecified"}]
        ).to_csv(hosp / "d_icd_diagnoses.csv", index=False)
        pd.DataFrame([{"itemid": 220045, "label": "Heart Rate", "category": "Routine Vital Signs"}]).to_csv(
            icu / "d_items.csv", index=False
        )
        pd.DataFrame(
            [{"labevent_id": 1, "subject_id": 10, "hadm_id": 1001, "itemid": 50912, "charttime": "2150-05-01 12:00:00", "valuenum": 1.1, "valueuom": "mg/dL", "flag": ""}]
        ).to_csv(hosp / "labevents.csv", index=False)
        pd.DataFrame(
            [{"subject_id": 10, "hadm_id": 1001, "seq_num": 1, "icd_code": "I509", "icd_version": 10}]
        ).to_csv(hosp / "diagnoses_icd.csv", index=False)
        pd.DataFrame(
            [{"subject_id": 10, "hadm_id": 1001, "starttime": "2150-05-01 13:00:00", "stoptime": "2150-05-04 12:00:00", "drug": "SynthLisinopril", "dose_val_rx": "10", "dose_unit_rx": "mg", "route": "PO"}]
        ).to_csv(hosp / "prescriptions.csv", index=False)
        pd.DataFrame(
            [{"subject_id": 11, "hadm_id": 1002, "stay_id": 5001, "first_careunit": "MICU", "last_careunit": "MICU", "intime": "2170-06-01 10:00:00", "outtime": "2170-06-04 12:00:00", "los": 3.08}]
        ).to_csv(icu / "icustays.csv", index=False)
        pd.DataFrame(
            [{"subject_id": 11, "hadm_id": 1002, "stay_id": 5001, "itemid": 220045, "charttime": "2170-06-01 11:00:00", "valuenum": 88, "valueuom": "bpm"}]
        ).to_csv(icu / "chartevents.csv", index=False)
        pd.DataFrame(
            [{"note_id": "N1", "subject_id": 10, "hadm_id": 1001, "note_type": "DS", "charttime": "2150-05-05 11:00:00", "text": "Synthetic discharge note"}]
        ).to_csv(note / "discharge.csv", index=False)

    return root


def test_synthetic_source_ingestion() -> None:
    """Verify Phase 5A synthetic CSV ingestion preserves provenance and canonical columns."""
    bundle = ingest_clinical_data(
        data_source="synthetic",
        source_dir=PROJECT_ROOT / "data" / "raw" / "synthetic",
    )
    assert bundle.metadata["data_source"] == "synthetic"
    assert bundle.metadata["source_dataset"] == "synthetic_mimic_iii_compat"
    assert bundle.metadata["is_synthetic"] is True
    assert bundle.metadata["timestamp_timezone"] == "UTC"
    assert len(bundle.patients) == 60
    assert len(bundle.admissions) == 70
    assert bundle.patients["is_synthetic"].all()


def test_mimic_iv_native_ingestion_and_dictionaries(tmp_path: Path) -> None:
    """Verify MIMIC-IV hosp/icu/note ingestion maps dictionaries and 89+ flags."""
    mimic_dir = _build_mimic_iv_dir(tmp_path / "mimic_iv", include_optional=True)
    bundle = ingest_clinical_data("mimic_iv", mimic_dir, note_dir=mimic_dir / "note")

    assert bundle.metadata["data_source"] == "mimic_iv"
    assert bundle.metadata["is_synthetic"] is False
    assert bundle.metadata["notes_available"] is True
    assert bundle.metadata["icustays_available"] is True
    assert bundle.metadata["chartevents_available"] is True
    assert bundle.chartevents.iloc[0]["item_label"] == "Heart Rate"
    assert bundle.labevents.iloc[0]["item_label"] == "Creatinine"
    assert bundle.diagnoses.iloc[0]["icd_title"] == "Heart failure, unspecified"

    p11 = bundle.patients.loc[bundle.patients["subject_id"] == 11].iloc[0]
    assert bool(p11["is_age_89_plus"]) is True
    assert pd.isna(p11["dob"])


def test_missing_optional_tables_and_required_column_validation(tmp_path: Path) -> None:
    """Verify optional tables degrade gracefully while missing mandatory columns fail clearly."""
    minimal_dir = _build_mimic_iv_dir(tmp_path / "minimal_mimic", include_optional=False)
    bundle = ingest_clinical_data("mimic_iv", minimal_dir, note_dir=tmp_path / "missing_notes")
    assert bundle.icustays.empty
    assert bundle.chartevents.empty
    assert bundle.clinical_notes.empty
    assert "icu/icustays" in bundle.metadata["missing_optional_tables"]
    assert "icu/chartevents" in bundle.metadata["missing_optional_tables"]

    # Missing required column in hosp/patients raises ValueError
    bad_dir = tmp_path / "bad_mimic"
    (bad_dir / "hosp").mkdir(parents=True)
    pd.DataFrame([{"subject_id": 1, "gender": "M"}]).to_csv(
        bad_dir / "hosp" / "patients.csv", index=False
    )
    pd.DataFrame([{"subject_id": 1, "hadm_id": 10, "admittime": "2150-01-01 00:00:00"}]).to_csv(
        bad_dir / "hosp" / "admissions.csv", index=False
    )
    with pytest.raises(ValueError, match="missing required columns"):
        ingest_clinical_data("mimic_iv", bad_dir)
