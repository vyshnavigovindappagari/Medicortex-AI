"""Unit and integration tests for Phase 12B Part 2 clinical item mappings & unit normalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.data_pipeline.ingestion import IngestionConfig, build_ingestion_config, ingest_clinical_data
from ml.data_pipeline.item_mapping import (
    DEFAULT_CLINICAL_MAPPINGS_PATH,
    build_feature_stem_list,
    get_itemids_for_feature,
    load_clinical_mappings,
    validate_clinical_mappings,
)
from ml.data_pipeline.structured_preprocessor import (
    extract_structured_feature_table,
    standardize_and_flag_measurements,
)
from ml.data_pipeline.synthetic_generator import DEFAULT_CONFIG_PATH, load_pipeline_config
from ml.data_pipeline.temporal_gatekeeper import run_phase5b_governance_pipeline
from ml.data_pipeline.transformation_logger import (
    DEFAULT_PREPROCESSING_CONFIG_PATH,
    TransformationAuditLogger,
    load_preprocessing_config,
)


def test_centralized_mappings_include_audited_itemids_and_sync_across_configs() -> None:
    """Verify 220050, 223762, and 50983 exist and are synchronized across configs."""
    mappings = load_clinical_mappings(DEFAULT_CLINICAL_MAPPINGS_PATH)
    pipeline_cfg = load_pipeline_config(DEFAULT_CONFIG_PATH)
    preproc_cfg = load_preprocessing_config(DEFAULT_PREPROCESSING_CONFIG_PATH)

    assert 220050 in mappings["vitals"]
    assert 220179 in mappings["vitals"]
    assert 223762 in mappings["vitals"]
    assert 223761 in mappings["vitals"]
    assert 50983 in mappings["labs"]

    assert mappings["vitals"][220050]["name"] == "systolic_bp"
    assert mappings["vitals"][220050]["measurement_modality"] == "invasive_arterial_line"
    assert mappings["vitals"][220179]["measurement_modality"] == "non_invasive_cuff"
    assert mappings["vitals"][223762]["name"] == "temperature"
    assert mappings["vitals"][223762]["measurement_modality"] == "celsius_itemid"
    assert mappings["labs"][50983]["name"] == "sodium"

    # Both pipeline_config & preprocessing_config hydrate from centralized clinical_mappings.yaml
    assert pipeline_cfg["measurements"]["vitals"] == mappings["vitals"]
    assert pipeline_cfg["measurements"]["labs"] == mappings["labs"]
    assert preproc_cfg["structured"]["measurements"] == mappings["measurements"]

    # Unique stem list preserves exact 11 canonical features (no duplicates from 220050 / 223762)
    stems = build_feature_stem_list(mappings["measurements"])
    assert len(stems) == 11
    assert stems.count("systolic_bp") == 1
    assert stems.count("temperature") == 1
    assert stems.count("sodium") == 1

    assert get_itemids_for_feature("systolic_bp") == (220179, 220050)
    assert get_itemids_for_feature("creatinine") == (50912,)

    ing_cfg = build_ingestion_config(
        {
            **pipeline_cfg,
            "ingestion": {"default_chunk_size": 1000, "filter_to_configured_itemids": True},
        }
    )
    assert ing_cfg.allowed_itemids is not None
    assert {220050, 223762, 50983}.issubset(ing_cfg.allowed_itemids)


def test_duplicate_mapping_definitions_are_rejected(tmp_path: Path) -> None:
    """Detect duplicate itemids both inside a YAML file and across vitals/labs sections."""
    dup_yaml = tmp_path / "dup_mappings.yaml"
    dup_yaml.write_text(
        """
version: "test"
vitals:
  220045:
    name: "heart_rate"
    category: "vital"
    canonical_unit: "bpm"
    physiological_range: [20.0, 240.0]
    unit_conversions:
      bpm: { scale: 1.0, offset: 0.0 }
  220045:
    name: "heart_rate_dup"
    category: "vital"
    canonical_unit: "bpm"
    physiological_range: [20.0, 240.0]
    unit_conversions:
      bpm: { scale: 1.0, offset: 0.0 }
labs: {}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate mapping key"):
        load_clinical_mappings(dup_yaml)

    # Cross-category duplicate (same itemid in vitals and labs)
    cross_dup = {
        "vitals": {
            "220045": {
                "name": "heart_rate",
                "category": "vital",
                "canonical_unit": "bpm",
                "physiological_range": [20.0, 240.0],
                "unit_conversions": {"bpm": {"scale": 1.0, "offset": 0.0}},
            }
        },
        "labs": {
            220045: {
                "name": "heart_rate",
                "category": "lab",
                "canonical_unit": "bpm",
                "physiological_range": [20.0, 240.0],
                "unit_conversions": {"bpm": {"scale": 1.0, "offset": 0.0}},
            }
        },
    }
    with pytest.raises(ValueError, match="Duplicate itemid 220045"):
        validate_clinical_mappings(cross_dup)


def test_unit_conversions_unsupported_missing_units_and_invalid_numerics() -> None:
    """Verify supported conversions, quarantined unknown/missing units, and non-finite inputs."""
    cfg = load_preprocessing_config(DEFAULT_PREPROCESSING_CONFIG_PATH)
    meas_cfg = cfg["structured"]["measurements"]
    audit = TransformationAuditLogger(config_version=cfg["version"])
    ts = pd.Timestamp("2150-01-01 10:00:00+00:00")

    charts = pd.DataFrame(
        [
            # 220050 Arterial SBP (mmHg -> canonical, distinct modality preserved)
            {"subject_id": 1, "hadm_id": 100, "stay_id": 1, "itemid": 220050, "charttime": ts, "valuenum": 134.0, "valueuom": "mmHg"},
            # 223762 Temp Celsius using °C -> degC (converted cleanly)
            {"subject_id": 1, "hadm_id": 100, "stay_id": 1, "itemid": 223762, "charttime": ts, "valuenum": 37.2, "valueuom": "°C"},
            # 223762 Temp Celsius given degF -> must NOT convert inappropriately!
            {"subject_id": 1, "hadm_id": 100, "stay_id": 1, "itemid": 223762, "charttime": ts, "valuenum": 98.6, "valueuom": "degF"},
            # 220210 Resp Rate in MIMIC-IV insp/min -> canonical breaths/min
            {"subject_id": 1, "hadm_id": 100, "stay_id": 1, "itemid": 220210, "charttime": ts, "valuenum": 18.0, "valueuom": "insp/min"},
            # Missing unit -> quarantined as missing_unit
            {"subject_id": 1, "hadm_id": 100, "stay_id": 1, "itemid": 220045, "charttime": ts, "valuenum": 88.0, "valueuom": None},
            # Infinite numeric -> quarantined as missing_value
            {"subject_id": 1, "hadm_id": 100, "stay_id": 1, "itemid": 220045, "charttime": ts, "valuenum": np.inf, "valueuom": "bpm"},
            # Unconfigured itemid -> preserved with unconfigured_itemid
            {"subject_id": 1, "hadm_id": 100, "stay_id": 1, "itemid": 999888, "charttime": ts, "valuenum": 12.0, "valueuom": "units"},
        ]
    )
    labs = pd.DataFrame(
        [
            # 50983 Sodium in mmol/L -> 1:1 mEq/L
            {"subject_id": 1, "hadm_id": 100, "itemid": 50983, "charttime": ts, "valuenum": 139.0, "valueuom": "mmol/L"},
            # 50983 Sodium with unsupported unit mg/dL -> unknown_unit
            {"subject_id": 1, "hadm_id": 100, "itemid": 50983, "charttime": ts, "valuenum": 320.0, "valueuom": "mg/dL"},
            # 50931 Glucose in mmol/L -> mg/dL
            {"subject_id": 1, "hadm_id": 100, "itemid": 50931, "charttime": ts, "valuenum": 6.0, "valueuom": "mmol/L"},
        ]
    )

    out = standardize_and_flag_measurements(charts, labs, meas_cfg, audit_logger=audit)

    art_sbp = out.loc[out["itemid"] == 220050].iloc[0]
    assert art_sbp["feature_name"] == "systolic_bp"
    assert art_sbp["measurement_modality"] == "invasive_arterial_line"
    assert art_sbp["unit_status"] == "canonical"
    assert float(art_sbp["standardized_value"]) == 134.0

    temp_c = out.loc[(out["itemid"] == 223762) & (out["original_unit"] == "°C")].iloc[0]
    assert temp_c["unit_status"] == "converted"
    assert float(temp_c["standardized_value"]) == 37.2

    temp_mismatch = out.loc[(out["itemid"] == 223762) & (out["original_unit"] == "degF")].iloc[0]
    assert temp_mismatch["unit_status"] == "unknown_unit"
    assert pd.isna(temp_mismatch["standardized_value"])

    rr = out.loc[out["itemid"] == 220210].iloc[0]
    assert rr["unit_status"] == "converted"
    assert rr["target_unit"] == "breaths/min"
    assert float(rr["standardized_value"]) == 18.0

    hr_missing_u = out.loc[(out["itemid"] == 220045) & (out["original_value"] == 88.0)].iloc[0]
    assert hr_missing_u["unit_status"] == "missing_unit"
    assert pd.isna(hr_missing_u["standardized_value"])

    hr_inf = out.loc[(out["itemid"] == 220045) & (np.isinf(out["original_value"]))].iloc[0]
    assert hr_inf["unit_status"] == "missing_value"
    assert bool(hr_inf["is_missing_flag"]) is True
    assert pd.isna(hr_inf["standardized_value"])

    unconf = out.loc[out["itemid"] == 999888].iloc[0]
    assert unconf["unit_status"] == "unconfigured_itemid"
    assert pd.isna(unconf["standardized_value"])

    na_ok = out.loc[(out["itemid"] == 50983) & (out["original_unit"] == "mmol/L")].iloc[0]
    assert na_ok["unit_status"] == "converted"
    assert float(na_ok["standardized_value"]) == 139.0

    na_bad = out.loc[(out["itemid"] == 50983) & (out["original_unit"] == "mg/dL")].iloc[0]
    assert na_bad["unit_status"] == "unknown_unit"
    assert pd.isna(na_bad["standardized_value"])

    glu = out.loc[out["itemid"] == 50931].iloc[0]
    assert abs(float(glu["standardized_value"]) - 108.1092) < 1e-3

    # Audit logger recorded missing_unit & unknown_unit without guessing values
    statuses = {rec["mapping_status"] for rec in audit.records}
    assert {"converted", "missing_unit", "unknown_unit", "missing_value"}.issubset(statuses)


def test_chunked_ingestion_and_leakage_consistency_with_new_itemids(tmp_path: Path) -> None:
    """Verify 220050, 223762, and 50983 remain identical across chunk sizes and respect cutoffs."""
    mimic_dir = tmp_path / "mimic_map"
    hosp = mimic_dir / "hosp"
    icu = mimic_dir / "icu"
    hosp.mkdir(parents=True)
    icu.mkdir(parents=True)

    pd.DataFrame(
        [
            {"subject_id": 1, "gender": "M", "anchor_age": 55, "anchor_year": 2150},
            {"subject_id": 2, "gender": "F", "anchor_age": 62, "anchor_year": 2150},
        ]
    ).to_csv(hosp / "patients.csv.gz", index=False, compression="gzip")
    pd.DataFrame(
        [
            {"subject_id": 1, "hadm_id": 101, "admittime": "2150-01-01 08:00:00", "dischtime": "2150-01-05 08:00:00", "hospital_expire_flag": 0},
            {"subject_id": 2, "hadm_id": 102, "admittime": "2150-02-01 08:00:00", "dischtime": "2150-02-05 08:00:00", "hospital_expire_flag": 1, "deathtime": "2150-02-05 08:00:00"},
        ]
    ).to_csv(hosp / "admissions.csv.gz", index=False, compression="gzip")

    pd.DataFrame(
        [
            {"subject_id": 1, "hadm_id": 101, "stay_id": 501, "intime": "2150-01-01 09:00:00", "outtime": "2150-01-03 09:00:00", "los": 2.0},
            {"subject_id": 2, "hadm_id": 102, "stay_id": 502, "intime": "2150-02-01 09:00:00", "outtime": "2150-02-05 08:00:00", "los": 3.9},
        ]
    ).to_csv(icu / "icustays.csv.gz", index=False, compression="gzip")

    # Mix pre-index and post-index rows across 220050 and 223762
    pd.DataFrame(
        [
            {"subject_id": 1, "hadm_id": 101, "stay_id": 501, "itemid": 220050, "charttime": "2150-01-01 12:00:00", "valuenum": 118.0, "valueuom": "mmHg"},
            {"subject_id": 1, "hadm_id": 101, "stay_id": 501, "itemid": 223762, "charttime": "2150-01-01 14:00:00", "valuenum": 36.8, "valueuom": "°C"},
            # Post-24h mortality cutoff -> must be excluded from mortality
            {"subject_id": 1, "hadm_id": 101, "stay_id": 501, "itemid": 220050, "charttime": "2150-01-03 10:00:00", "valuenum": 160.0, "valueuom": "mmHg"},
            {"subject_id": 2, "hadm_id": 102, "stay_id": 502, "itemid": 220050, "charttime": "2150-02-01 15:00:00", "valuenum": 92.0, "valueuom": "mmHg"},
        ]
    ).to_csv(icu / "chartevents.csv.gz", index=False, compression="gzip")

    pd.DataFrame(
        [
            {"labevent_id": 1, "subject_id": 1, "hadm_id": 101, "itemid": 50983, "charttime": "2150-01-01 13:00:00", "valuenum": 141.0, "valueuom": "mmol/L"},
            {"labevent_id": 2, "subject_id": 1, "hadm_id": 101, "itemid": 50983, "charttime": "2150-01-04 10:00:00", "valuenum": 155.0, "valueuom": "mmol/L"},
            {"labevent_id": 3, "subject_id": 2, "hadm_id": 102, "itemid": 50983, "charttime": "2150-02-01 16:00:00", "valuenum": 134.0, "valueuom": "mEq/L"},
        ]
    ).to_csv(hosp / "labevents.csv.gz", index=False, compression="gzip")

    # Compare chunk_size=2 vs chunk_size=1000
    preproc_cfg = load_preprocessing_config(DEFAULT_PREPROCESSING_CONFIG_PATH)
    gov_small = run_phase5b_governance_pipeline(
        data_source="mimic_iv",
        source_dir=mimic_dir,
        split_output_dir=tmp_path / "split_small",
        audit_output_path=tmp_path / "audit_small.json",
        chunk_size=2,
    )
    gov_large = run_phase5b_governance_pipeline(
        data_source="mimic_iv",
        source_dir=mimic_dir,
        split_output_dir=tmp_path / "split_large",
        audit_output_path=tmp_path / "audit_large.json",
        chunk_size=1000,
    )
    assert gov_small["audit"]["patient_overlap_verification"]["zero_patient_overlap_verified"] is True

    raw_s, cont_s, ind_s = extract_structured_feature_table(
        gov_small["bundle"], gov_small["mortality"], preproc_cfg
    )
    raw_l, _, _ = extract_structured_feature_table(
        gov_large["bundle"], gov_large["mortality"], preproc_cfg
    )

    pd.testing.assert_frame_equal(raw_s, raw_l)
    # Exact 93 feature count preserved (220050 and 223762 do not create duplicate columns)
    assert len(cont_s) + len(ind_s) == 93

    # Post-index values (160.0 SBP & 155.0 Na) must NOT appear in mortality features
    row_101 = raw_s.loc[raw_s["hadm_id"] == 101].iloc[0]
    assert float(row_101["systolic_bp_max"]) == 118.0
    assert float(row_101["temperature_last"]) == 36.8
    assert float(row_101["sodium_max"]) == 141.0
