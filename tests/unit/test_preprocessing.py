"""Comprehensive unit tests for Phase 5C modality-specific preprocessing & feature store."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.data_pipeline.medication_normalizer import (
    load_reference_ingredient_vocabulary,
    normalize_drug_name,
    normalize_medications,
)
from ml.data_pipeline.preprocess import run_phase5c_preprocessing
from ml.data_pipeline.structured_preprocessor import (
    extract_structured_feature_table,
    fit_structured_transformers,
    standardize_and_flag_measurements,
    transform_structured_split,
)
from ml.data_pipeline.synthetic_generator import PROJECT_ROOT
from ml.data_pipeline.temporal_gatekeeper import gatekeep_mortality
from ml.data_pipeline.ingestion import ClinicalBundle
from ml.data_pipeline.text_preprocessor import (
    DeterministicClinicalTokenizer,
    clean_clinical_note,
    preprocess_clinical_notes,
)
from ml.data_pipeline.transformation_logger import (
    DEFAULT_PREPROCESSING_CONFIG_PATH,
    TransformationAuditLogger,
    load_preprocessing_config,
)


def test_unit_standardization_unknown_units_and_plausibility_flags() -> None:
    """Verify known unit conversion, unknown-unit rejection, and plausibility flags."""
    cfg = load_preprocessing_config(DEFAULT_PREPROCESSING_CONFIG_PATH)
    meas_cfg = cfg["structured"]["measurements"]
    logger = TransformationAuditLogger(config_version=cfg["version"])

    admit = pd.Timestamp("2150-01-01 08:00:00+00:00")
    charts = pd.DataFrame(
        [
            # 98.6 degF -> 37.0 degC
            {"subject_id": 1, "hadm_id": 100, "stay_id": 1, "itemid": 223761, "charttime": admit + pd.Timedelta(hours=1), "valuenum": 98.6, "valueuom": "degF"},
            # Out-of-range heart rate (310 bpm > 240) preserved and flagged
            {"subject_id": 1, "hadm_id": 100, "stay_id": 1, "itemid": 220045, "charttime": admit + pd.Timedelta(hours=1), "valuenum": 310.0, "valueuom": "bpm"},
            # Unknown unit never silently guessed
            {"subject_id": 1, "hadm_id": 100, "stay_id": 1, "itemid": 220045, "charttime": admit + pd.Timedelta(hours=2), "valuenum": 80.0, "valueuom": "unknown_unit_x"},
        ]
    )
    labs = pd.DataFrame(
        [
            # 176.8 umol/L creatinine -> ~2.0 mg/dL
            {"subject_id": 1, "hadm_id": 100, "itemid": 50912, "charttime": admit + pd.Timedelta(hours=2), "valuenum": 176.8, "valueuom": "umol/L"},
            # Missing lab value
            {"subject_id": 1, "hadm_id": 100, "itemid": 50931, "charttime": admit + pd.Timedelta(hours=2), "valuenum": np.nan, "valueuom": "mg/dL"},
        ]
    )

    out = standardize_and_flag_measurements(charts, labs, meas_cfg, audit_logger=logger)

    temp_row = out.loc[out["itemid"] == 223761].iloc[0]
    assert temp_row["unit_status"] == "converted"
    assert abs(float(temp_row["standardized_value"]) - 37.0) < 1e-4
    assert float(temp_row["original_value"]) == 98.6
    assert temp_row["original_unit"] == "degF"
    assert temp_row["target_unit"] == "degC"

    hr_oor = out.loc[(out["itemid"] == 220045) & (out["original_value"] == 310.0)].iloc[0]
    assert bool(hr_oor["is_out_of_range"]) is True
    assert hr_oor["plausibility_status"] == "out_of_physiological_range"
    assert float(hr_oor["standardized_value"]) == 310.0

    hr_unk = out.loc[(out["itemid"] == 220045) & (out["original_unit"] == "unknown_unit_x")].iloc[0]
    assert hr_unk["unit_status"] == "unknown_unit"
    assert pd.isna(hr_unk["standardized_value"])

    cr_row = out.loc[out["itemid"] == 50912].iloc[0]
    assert cr_row["unit_status"] == "converted"
    assert abs(float(cr_row["standardized_value"]) - 2.0) < 0.01

    assert len(logger.records) >= 4


def test_train_only_imputation_and_scaling_unaffected_by_val_test() -> None:
    """Prove changing val/test values never changes fitted train imputer or scaler."""
    cfg = load_preprocessing_config(DEFAULT_PREPROCESSING_CONFIG_PATH)

    def _make_df(val_hr: float, test_hr: float) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"subject_id": 1, "hadm_id": 1, "split_group": "train", "age_at_admission": 40.0, "heart_rate_last": 60.0, "heart_rate_missing": 0},
                {"subject_id": 2, "hadm_id": 2, "split_group": "train", "age_at_admission": 60.0, "heart_rate_last": 80.0, "heart_rate_missing": 0},
                {"subject_id": 3, "hadm_id": 3, "split_group": "train", "age_at_admission": 50.0, "heart_rate_last": np.nan, "heart_rate_missing": 1},
                {"subject_id": 4, "hadm_id": 4, "split_group": "val", "age_at_admission": 55.0, "heart_rate_last": val_hr, "heart_rate_missing": 0},
                {"subject_id": 5, "hadm_id": 5, "split_group": "test", "age_at_admission": 70.0, "heart_rate_last": test_hr, "heart_rate_missing": 0},
            ]
        )

    df1 = _make_df(val_hr=90.0, test_hr=100.0)
    df2 = _make_df(val_hr=9999.0, test_hr=-5000.0)

    fit1 = fit_structured_transformers(
        df1[df1["split_group"] == "train"],
        "mortality",
        ["age_at_admission", "heart_rate_last"],
        ["heart_rate_missing"],
        cfg,
    )
    fit2 = fit_structured_transformers(
        df2[df2["split_group"] == "train"],
        "mortality",
        ["age_at_admission", "heart_rate_last"],
        ["heart_rate_missing"],
        cfg,
    )

    np.testing.assert_allclose(fit1.imputer.statistics_, fit2.imputer.statistics_)
    np.testing.assert_allclose(fit1.scaler.mean_, fit2.scaler.mean_)
    np.testing.assert_allclose(fit1.scaler.scale_, fit2.scaler.scale_)

    # Median of train heart_rate_last ([60, 80]) is 70.0; mean after imputation ([60, 80, 70]) is 70.0
    assert float(fit1.imputer.statistics_[1]) == 70.0
    assert float(fit1.scaler.mean_[1]) == 70.0

    # Transforming val does not alter missing indicator
    val_out = transform_structured_split(df1[df1["split_group"] == "val"], fit1)
    assert int(val_out["heart_rate_missing"].iloc[0]) == 0


def test_clinical_notes_negation_temporality_missing_and_512_chunking() -> None:
    """Verify conservative note cleaning, missing notes, and 512-token chunking."""
    original = "Patient has no fever, denies chest pain, and prior BP 120/80 since yesterday 24h."
    cleaned = clean_clinical_note(original)
    for required_term in ("no", "denies", "prior", "120/80", "yesterday", "24h"):
        assert required_term in cleaned

    admit = pd.Timestamp("2150-01-01 08:00:00+00:00")
    index_24h = admit + pd.Timedelta(hours=24)
    disch = admit + pd.Timedelta(days=4)

    long_text = " ".join(["No acute distress; denies fever; vitals stable 120/80."] * 140)
    bundle = ClinicalBundle(
        patients=pd.DataFrame(
            [
                {"subject_id": 1, "gender": "F", "anchor_age": 50, "anchor_year": 2150, "anchor_year_group": "2017", "is_age_89_plus": False, "dob": pd.NaT, "dod": pd.NaT, "is_synthetic": True, "source_dataset": "synthetic", "split_group": "train"},
                {"subject_id": 2, "gender": "M", "anchor_age": 60, "anchor_year": 2150, "anchor_year_group": "2017", "is_age_89_plus": False, "dob": pd.NaT, "dod": pd.NaT, "is_synthetic": True, "source_dataset": "synthetic", "split_group": "val"},
            ]
        ),
        admissions=pd.DataFrame(
            [
                {"subject_id": 1, "hadm_id": 100, "admittime": admit, "dischtime": disch, "deathtime": pd.NaT, "admission_type": "EMERGENCY", "hospital_expire_flag": 0, "is_synthetic": True, "age_at_admission": 50.0, "is_age_89_plus": False, "mortality_index_time": index_24h, "mortality_label": 0, "competing_death_flag": False, "readmission_30d_label": 0, "split_group": "train"},
                {"subject_id": 2, "hadm_id": 200, "admittime": admit, "dischtime": disch, "deathtime": pd.NaT, "admission_type": "EMERGENCY", "hospital_expire_flag": 0, "is_synthetic": True, "age_at_admission": 60.0, "is_age_89_plus": False, "mortality_index_time": index_24h, "mortality_label": 0, "competing_death_flag": False, "readmission_30d_label": 0, "split_group": "val"},
            ]
        ),
        icustays=pd.DataFrame(columns=["subject_id", "hadm_id", "stay_id"]),
        chartevents=pd.DataFrame(columns=["subject_id", "hadm_id", "stay_id", "itemid", "charttime", "valuenum", "valueuom"]),
        labevents=pd.DataFrame(columns=["subject_id", "hadm_id", "itemid", "charttime", "valuenum", "valueuom"]),
        clinical_notes=pd.DataFrame(
            [
                {"note_id": "N_LONG", "subject_id": 1, "hadm_id": 100, "note_type": "Nursing", "charttime": admit + pd.Timedelta(hours=4), "text": long_text, "is_discharge_summary": False, "is_synthetic": True, "split_group": "train"},
                {"note_id": "N_POST", "subject_id": 1, "hadm_id": 100, "note_type": "Nursing", "charttime": index_24h + pd.Timedelta(hours=1), "text": "Post-index note", "is_discharge_summary": False, "is_synthetic": True, "split_group": "train"},
                {"note_id": "N_DS", "subject_id": 2, "hadm_id": 200, "note_type": "DS", "charttime": admit + pd.Timedelta(hours=5), "text": "Discharge summary", "is_discharge_summary": True, "is_synthetic": True, "split_group": "val"},
            ]
        ),
        diagnoses=pd.DataFrame(columns=["subject_id", "hadm_id", "icd_code", "recorded_time", "is_billing_code"]),
        prescriptions=pd.DataFrame(columns=["subject_id", "hadm_id", "starttime", "drug", "is_historical"]),
    )

    mort_task = gatekeep_mortality(bundle)
    cfg = load_preprocessing_config(DEFAULT_PREPROCESSING_CONFIG_PATH)
    logger = TransformationAuditLogger(cfg["version"])
    tok_res = preprocess_clinical_notes(
        mort_task,
        cfg["clinical_notes"],
        tokenizer=DeterministicClinicalTokenizer(),
        audit_logger=logger,
    )

    # hadm 100 long note chunked into >1 chunks <= 512 tokens; post-index & DS excluded
    assert tok_res.input_ids.shape[1] == 512
    assert tok_res.attention_mask.shape == tok_res.input_ids.shape
    assert len(tok_res.chunks_metadata) > 1
    assert tok_res.chunks_metadata["truncation_applied"].all()
    assert (tok_res.chunks_metadata["token_count"] <= 512).all()
    assert set(tok_res.chunks_metadata["note_id"]) == {"N_LONG"}

    # hadm 200 had only DS (excluded) -> clinical_note_missing == 1
    adm200 = tok_res.admission_note_summary.loc[
        tok_res.admission_note_summary["hadm_id"] == 200
    ].iloc[0]
    assert int(adm200["clinical_note_missing"]) == 1

    # Verify raw note text is never stored in transformation audit log
    for rec in logger.records:
        assert "denies fever; vitals stable" not in json.dumps(rec)


def test_medication_normalization_mapped_unmapped_and_ambiguous() -> None:
    """Verify mapped, unmapped, and ambiguous medication ingredient handling."""
    cfg = load_preprocessing_config(DEFAULT_PREPROCESSING_CONFIG_PATH)
    strip_tokens = set(cfg["medications"]["strip_tokens"])
    vocab, prov = load_reference_ingredient_vocabulary(
        PROJECT_ROOT / "data" / "reference" / "drugbank_ddi_sample.csv",
        PROJECT_ROOT / "data" / "reference" / "contraindications_sample.csv",
        strip_tokens=strip_tokens,
    )
    assert prov["is_synthetic_reference_fixture"] is True
    assert normalize_drug_name("SynthWarfarin 5mg Tablet", strip_tokens) == "synthwarfarin"

    # Inject an ambiguous entry for test verification
    vocab["synthambig"] = [
        {"ingredient_id": 901, "ingredient_name": "synth_ambig_a", "drugbank_id": "SYNTH_A", "rxnorm_cui": "RX_A"},
        {"ingredient_id": 902, "ingredient_name": "synth_ambig_b", "drugbank_id": "SYNTH_B", "rxnorm_cui": "RX_B"},
    ]

    admit = pd.Timestamp("2150-01-01 08:00:00+00:00")
    rx_df = pd.DataFrame(
        [
            {"subject_id": 1, "hadm_id": 100, "split_group": "train", "starttime": admit, "stoptime": admit + pd.Timedelta(days=1), "drug": "SynthWarfarin 5mg Tablet", "is_historical": False},
            {"subject_id": 1, "hadm_id": 100, "split_group": "train", "starttime": admit, "stoptime": admit + pd.Timedelta(days=1), "drug": "SynthUnmappedCompound", "is_historical": False},
            {"subject_id": 1, "hadm_id": 100, "split_group": "train", "starttime": admit, "stoptime": admit + pd.Timedelta(days=1), "drug": "SynthAmbig 10mg", "is_historical": True},
        ]
    )

    class _DummyTask:
        task_name = "mortality"
        prescriptions = rx_df

    logger = TransformationAuditLogger(cfg["version"])
    mapped_df, summary = normalize_medications(_DummyTask(), vocab, strip_tokens, logger)  # type: ignore[arg-type]

    assert summary["mapped_count"] == 1
    assert summary["unmapped_count"] == 1
    assert summary["ambiguous_count"] == 1
    assert mapped_df.loc[0, "mapping_status"] == "mapped"
    assert int(mapped_df.loc[0, "ingredient_id"]) == 1
    assert mapped_df.loc[1, "mapping_status"] == "unmapped"
    assert pd.isna(mapped_df.loc[1, "ingredient_id"])
    assert mapped_df.loc[2, "mapping_status"] == "ambiguous"
    assert mapped_df.loc[2, "candidate_ingredient_ids"] == "901,902"


def test_end_to_end_phase5c_reproducibility_and_missingness(tmp_path: Path) -> None:
    """Verify full Phase 5C run produces reproducible split artifacts and audit logs."""
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    res1 = run_phase5c_preprocessing(
        split="all",
        task="all",
        data_source="synthetic",
        processed_dir=out1 / "processed",
        artifacts_dir=out1 / "artifacts",
        logs_dir=out1 / "logs",
        governance_audit_path=out1 / "gov_audit.json",
    )
    res2 = run_phase5c_preprocessing(
        split="all",
        task="all",
        data_source="synthetic",
        processed_dir=out2 / "processed",
        artifacts_dir=out2 / "artifacts",
        logs_dir=out2 / "logs",
        governance_audit_path=out2 / "gov_audit.json",
    )

    for task_name in ("mortality", "readmission_30d"):
        for split_name in ("train", "val", "test"):
            f1 = pd.read_csv(out1 / "processed" / task_name / f"features_{split_name}.csv")
            f2 = pd.read_csv(out2 / "processed" / task_name / f"features_{split_name}.csv")
            pd.testing.assert_frame_equal(f1, f2)
            assert not f1.empty
            for miss_col in ("heart_rate_missing", "temperature_missing", "creatinine_missing", "sodium_missing", "clinical_note_missing"):
                assert miss_col in f1.columns
            # Sodium is unmeasured in Phase 5A synthetic fixtures -> indicator == 1
            assert (f1["sodium_missing"] == 1).all()

        # Transformation JSONL log exists with valid JSON lines
        jsonl = out1 / "logs" / f"transformations_{task_name}.jsonl"
        assert jsonl.exists()
        lines = jsonl.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) > 0
        first_event = json.loads(lines[0])
        assert {
            "transformation_name",
            "input_source",
            "record_id",
            "config_version",
            "timestamp_utc",
        }.issubset(first_event.keys())

    # Single-split execution (--split val) reuses train-fitted artifacts cleanly
    val_only = run_phase5c_preprocessing(
        split="val",
        task="mortality",
        data_source="synthetic",
        processed_dir=out1 / "processed",
        artifacts_dir=out1 / "artifacts",
        logs_dir=out1 / "logs",
        governance_audit_path=out1 / "gov_audit.json",
    )
    assert val_only["manifest"]["splits_processed"] == ["val"]
    assert res1["manifest"]["tasks"]["mortality"]["structured_splits"]["train"]["row_count"] == 45
    assert res1["manifest"]["tasks"]["readmission_30d"]["structured_splits"]["train"]["row_count"] < 45
