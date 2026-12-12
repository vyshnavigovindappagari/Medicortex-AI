"""Unit tests for Phase 5B cohort validation, FK checks, age-89+, and competing risks."""

from pathlib import Path

import pandas as pd

from ml.data_pipeline.ingestion import ingest_clinical_data
from ml.data_pipeline.validation import validate_and_build_cohort


def test_validation_fk_duplicates_age_89_and_competing_risk(tmp_path: Path) -> None:
    """Verify FK integrity, duplicate detection, adult/89+ policy, and competing deaths."""
    hosp = tmp_path / "hosp"
    icu = tmp_path / "icu"
    hosp.mkdir(parents=True)
    icu.mkdir(parents=True)

    # Patients: underage (17), adult (40), 89+ (91), duplicate subject_id (40), uncertain age (NA)
    pd.DataFrame(
        [
            {"subject_id": 1, "gender": "M", "anchor_age": 17, "anchor_year": 2150},
            {"subject_id": 2, "gender": "F", "anchor_age": 40, "anchor_year": 2150},
            {"subject_id": 2, "gender": "F", "anchor_age": 40, "anchor_year": 2150},
            {"subject_id": 3, "gender": "F", "anchor_age": 91, "anchor_year": 2180},
            {"subject_id": 4, "gender": "M", "anchor_age": "", "anchor_year": ""},
        ]
    ).to_csv(hosp / "patients.csv", index=False)

    # Admissions:
    # - hadm 101: underage patient 1 -> excluded
    # - hadm 102: adult patient 2 (no ICU stay!) -> alive, readmitted by 103
    # - hadm 103: adult patient 2 -> 10 days after 102
    # - hadm 104: age-89+ patient 3 -> in-hospital death (competing risk)
    # - hadm 105: orphan patient 999 -> rejected
    # - hadm 106: uncertain age patient 4 -> rejected
    pd.DataFrame(
        [
            {"subject_id": 1, "hadm_id": 101, "admittime": "2150-01-01 08:00:00", "dischtime": "2150-01-03 10:00:00", "deathtime": "", "hospital_expire_flag": 0},
            {"subject_id": 2, "hadm_id": 102, "admittime": "2150-02-01 08:00:00", "dischtime": "2150-02-05 10:00:00", "deathtime": "", "hospital_expire_flag": 0},
            {"subject_id": 2, "hadm_id": 103, "admittime": "2150-02-15 08:00:00", "dischtime": "2150-02-18 10:00:00", "deathtime": "", "hospital_expire_flag": 0},
            {"subject_id": 3, "hadm_id": 104, "admittime": "2180-03-01 06:00:00", "dischtime": "2180-03-05 14:00:00", "deathtime": "2180-03-05 14:00:00", "hospital_expire_flag": 1},
            {"subject_id": 999, "hadm_id": 105, "admittime": "2150-04-01 08:00:00", "dischtime": "2150-04-03 10:00:00", "deathtime": "", "hospital_expire_flag": 0},
            {"subject_id": 4, "hadm_id": 106, "admittime": "2150-05-01 08:00:00", "dischtime": "2150-05-03 10:00:00", "deathtime": "", "hospital_expire_flag": 0},
        ]
    ).to_csv(hosp / "admissions.csv", index=False)

    # Outpatient lab (no hadm_id) + missing valuenum lab
    pd.DataFrame(
        [
            {"labevent_id": 1, "subject_id": 2, "hadm_id": "", "itemid": 50912, "charttime": "2150-01-15 09:00:00", "valuenum": 0.9, "valueuom": "mg/dL"},
            {"labevent_id": 2, "subject_id": 2, "hadm_id": 102, "itemid": 50912, "charttime": "2150-02-01 12:00:00", "valuenum": "", "valueuom": "mg/dL"},
        ]
    ).to_csv(hosp / "labevents.csv", index=False)

    # ICU stay only for hadm 104 + chartevent referencing unknown stay_id 9999
    pd.DataFrame(
        [{"subject_id": 3, "hadm_id": 104, "stay_id": 7001, "intime": "2180-03-01 07:00:00", "outtime": "2180-03-05 14:00:00", "los": 4.29}]
    ).to_csv(icu / "icustays.csv", index=False)
    pd.DataFrame(
        [
            {"subject_id": 3, "hadm_id": 104, "stay_id": 7001, "itemid": 220045, "charttime": "2180-03-01 09:00:00", "valuenum": 95, "valueuom": "bpm"},
            {"subject_id": 3, "hadm_id": 104, "stay_id": 9999, "itemid": 220045, "charttime": "2180-03-01 10:00:00", "valuenum": 99, "valueuom": "bpm"},
        ]
    ).to_csv(icu / "chartevents.csv", index=False)

    bundle = ingest_clinical_data("mimic_iv", tmp_path)
    validated, audit = validate_and_build_cohort(bundle)

    assert audit["duplicates_detected"]["patients"] == 1
    assert audit["reasons_for_exclusion"]["orphan_admissions_missing_patient"] == 1
    assert audit["reasons_for_exclusion"]["uncertain_or_missing_age_excluded"] == 1
    assert audit["underage_admissions_excluded"] == 1
    assert audit["reasons_for_exclusion"]["invalid_stay_id_chartevents"] == 1
    assert audit["reasons_for_exclusion"]["orphan_or_outpatient_labevents"] == 1
    assert audit["admissions_with_icustays"] == 1
    assert audit["admissions_without_icustays"] == 2
    assert audit["missingness_summary"]["labevents"]["valuenum"] == 1

    # Age-89+ patient retained with capped age policy
    adm104 = validated.admissions.loc[validated.admissions["hadm_id"] == 104].iloc[0]
    assert bool(adm104["is_age_89_plus"]) is True
    assert float(adm104["age_at_admission"]) == 89.0
    assert bool(adm104["competing_death_flag"]) is True
    assert pd.isna(adm104["readmission_30d_label"])

    # Alive patient readmitted within 30 days
    adm102 = validated.admissions.loc[validated.admissions["hadm_id"] == 102].iloc[0]
    assert int(adm102["readmission_30d_label"]) == 1
