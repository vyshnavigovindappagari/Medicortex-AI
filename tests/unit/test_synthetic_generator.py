"""Unit tests for Phase 5A configuration, synthetic safety fixtures, and generator."""

from pathlib import Path

import pandas as pd

from ml.data_pipeline.synthetic_generator import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    generate_synthetic_mimic_dataset,
    load_pipeline_config,
)

REQUIRED_CSVS = (
    "PATIENTS.csv",
    "ADMISSIONS.csv",
    "CHARTEVENTS.csv",
    "LABEVENTS.csv",
    "NOTEEVENTS.csv",
    "DIAGNOSES_ICD.csv",
    "PRESCRIPTIONS.csv",
)


def test_pipeline_config_yaml_contains_required_rules() -> None:
    """Verify pipeline_config.yaml encodes governance, split, and unit rules."""
    cfg = load_pipeline_config(DEFAULT_CONFIG_PATH)
    assert cfg["random_seed"] == 42
    splits = cfg["splits"]
    assert splits["level"] == "subject_id"
    assert abs(splits["train_ratio"] + splits["val_ratio"] + splits["test_ratio"] - 1.0) < 1e-9
    assert cfg["cohort"]["min_age_years"] == 18
    assert cfg["task_indices"]["mortality"]["landmark_hours"] == 24
    assert cfg["task_indices"]["mortality"]["strict_pre_index_operator"] == "<"
    assert cfg["task_indices"]["readmission_30d"]["index_definition"] == "dischtime"
    assert 223761 in cfg["measurements"]["vitals"]
    assert "degF" in cfg["measurements"]["vitals"][223761]["unit_conversions"]
    assert 50912 in cfg["measurements"]["labs"]
    assert cfg["missing_value_handling"]["fit_on_split_only"] == "train"


def test_reference_safety_fixtures_marked_synthetic() -> None:
    """Verify DrugBank/contraindication fixtures are clearly synthetic."""
    ddi_path = PROJECT_ROOT / "data" / "reference" / "drugbank_ddi_sample.csv"
    contra_path = PROJECT_ROOT / "data" / "reference" / "contraindications_sample.csv"

    ddi_df = pd.read_csv(ddi_path)
    contra_df = pd.read_csv(contra_path)

    assert len(ddi_df) >= 5
    assert len(contra_df) >= 5
    assert ddi_df["is_synthetic"].all()
    assert contra_df["is_synthetic"].all()
    assert (ddi_df["source_version"] == "SYNTHETIC_TEST_FIXTURE_V1").all()
    assert ddi_df["fixture_notice"].str.contains("NOT GENUINE DRUGBANK").all()
    assert contra_df["fixture_notice"].str.contains("NOT GENUINE DRUGBANK").all()


def test_synthetic_generator_reproducibility_and_edge_cases(tmp_path: Path) -> None:
    """Verify deterministic output, FK integrity, synthetic flags, and edge cases."""
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    counts_a = generate_synthetic_mimic_dataset(output_dir=dir_a, seed=42, num_patients=25)
    counts_b = generate_synthetic_mimic_dataset(output_dir=dir_b, seed=42, num_patients=25)

    assert counts_a == counts_b
    for csv_name in REQUIRED_CSVS:
        path_a = dir_a / csv_name
        path_b = dir_b / csv_name
        assert path_a.exists()
        assert path_a.read_text(encoding="utf-8") == path_b.read_text(encoding="utf-8")

    patients = pd.read_csv(dir_a / "PATIENTS.csv")
    admissions = pd.read_csv(dir_a / "ADMISSIONS.csv")
    charts = pd.read_csv(dir_a / "CHARTEVENTS.csv")
    labs = pd.read_csv(dir_a / "LABEVENTS.csv")
    notes = pd.read_csv(dir_a / "NOTEEVENTS.csv")
    diagnoses = pd.read_csv(dir_a / "DIAGNOSES_ICD.csv")
    prescriptions = pd.read_csv(dir_a / "PRESCRIPTIONS.csv")

    # Required column checks
    assert {"SUBJECT_ID", "GENDER", "DOB", "DOD", "IS_SYNTHETIC", "DATA_ORIGIN"}.issubset(patients.columns)
    assert {"SUBJECT_ID", "HADM_ID", "ADMITTIME", "DISCHTIME", "DEATHTIME", "HOSPITAL_EXPIRE_FLAG"}.issubset(admissions.columns)
    assert {"HADM_ID", "ITEMID", "CHARTTIME", "VALUENUM", "VALUEUOM"}.issubset(charts.columns)
    assert {"HADM_ID", "ITEMID", "CHARTTIME", "VALUENUM", "VALUEUOM"}.issubset(labs.columns)
    assert {"HADM_ID", "CHARTTIME", "CATEGORY", "TEXT", "IS_DISCHARGE_SUMMARY"}.issubset(notes.columns)
    assert {"HADM_ID", "ICD9_CODE", "RECORDED_TIME", "IS_BILLING_CODE"}.issubset(diagnoses.columns)
    assert {"HADM_ID", "STARTDATE", "ENDDATE", "DRUG", "ROUTE", "IS_HISTORICAL"}.issubset(prescriptions.columns)

    # Foreign-key integrity
    patient_ids = set(patients["SUBJECT_ID"])
    hadm_ids = set(admissions["HADM_ID"])
    assert set(admissions["SUBJECT_ID"]).issubset(patient_ids)
    for df in (charts, labs, notes, diagnoses, prescriptions):
        assert set(df["HADM_ID"]).issubset(hadm_ids)

    # Synthetic labelling
    for df in (patients, admissions, charts, labs, notes, diagnoses, prescriptions):
        assert df["IS_SYNTHETIC"].all()
    assert (patients["DATA_ORIGIN"] == "SYNTHETIC_TEST_ONLY").all()
    assert notes["TEXT"].str.startswith("[SYNTHETIC_").all()

    # Edge case 1: both adult and underage patients
    merged = admissions.merge(patients[["SUBJECT_ID", "DOB"]], on="SUBJECT_ID")
    ages = (pd.to_datetime(merged["ADMITTIME"]) - pd.to_datetime(merged["DOB"])).dt.days / 365.25
    assert (ages < 18).any()
    assert (ages >= 18).any()

    # Edge case 2: multiple admissions for selected patients
    assert (admissions.groupby("SUBJECT_ID")["HADM_ID"].count() > 1).any()

    # Edge case 3: missing laboratory measurements
    assert labs["VALUENUM"].isna().any()

    # Edge case 4: mixed measurement units
    temp_units = set(charts.loc[charts["ITEMID"] == 223761, "VALUEUOM"].unique())
    assert {"degC", "degF"}.issubset(temp_units)
    creat_units = set(labs.loc[labs["ITEMID"] == 50912, "VALUEUOM"].unique())
    assert {"mg/dL", "umol/L"}.issubset(creat_units)

    # Edge case 5: measurements before and after 24h index time
    chart_adm = charts.merge(admissions[["HADM_ID", "ADMITTIME"]], on="HADM_ID")
    index_time = pd.to_datetime(chart_adm["ADMITTIME"]) + pd.Timedelta(hours=24)
    chart_time = pd.to_datetime(chart_adm["CHARTTIME"])
    assert (chart_time < index_time).any()
    assert (chart_time >= index_time).any()

    # Edge case 6: discharge summaries vs non-discharge notes
    assert (notes["IS_DISCHARGE_SUMMARY"] == 1).any()
    assert (notes["IS_DISCHARGE_SUMMARY"] == 0).any()

    # Edge case 7: billing codes vs pre-index diagnoses
    assert (diagnoses["IS_BILLING_CODE"] == 1).any()
    assert (diagnoses["IS_BILLING_CODE"] == 0).any()

    # Edge case 8: in-hospital deaths
    assert (admissions["HOSPITAL_EXPIRE_FLAG"] == 1).any()
    assert admissions.loc[admissions["HOSPITAL_EXPIRE_FLAG"] == 1, "DEATHTIME"].notna().all()
