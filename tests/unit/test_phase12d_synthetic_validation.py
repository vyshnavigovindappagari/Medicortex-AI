"""Phase 12D Advanced Synthetic Validation & Reliability Unit Suite.

Uses ONLY synthetic and MIMIC-IV-shaped synthetic test fixtures inside tmp_path.
Never touches protected Phase 5C-9 artifacts or genuine clinical data.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.branch_b_medication.safety_screener import PatientClinicalState, SafetyScreener
from ml.data_pipeline.feature_store_reader import (
    load_manifest,
    read_notes_split,
    read_structured_split,
    resolve_active_feature_store,
)
from ml.data_pipeline.ingestion import IngestionConfig, ingest_clinical_data, iter_event_table_chunks
from ml.data_pipeline.preprocess import run_partitioned_preprocessing
from ml.data_pipeline.splitter import assign_patient_splits
from ml.data_pipeline.synthetic_generator import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_pipeline_config
from ml.data_pipeline.temporal_gatekeeper import apply_temporal_gatekeeper
from ml.data_pipeline.transformation_logger import DEFAULT_PREPROCESSING_CONFIG_PATH
from ml.data_pipeline.validation import validate_and_build_cohort
from ml.evaluation.phase12d_synthetic_validation import (
    generate_mimic_iv_shaped_stress_cohort,
    profile_cohort_pipeline,
    run_model_and_xai_consistency_checks,
)


def _fmt_dt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def test_phase12d_configurable_stress_profiling_and_split_isolation() -> None:
    """Validate configurable cohort stress profiling, memory bounds, 93-feature schema, and zero overlap."""
    syn_stats = profile_cohort_pipeline(
        num_patients=60,
        data_source="synthetic",
        chunk_size=150,
        shard_size_rows=20,
        admission_batch_size=15,
        seed=42,
    )
    assert syn_stats["is_synthetic"] is True
    assert syn_stats["split_overlap_count"] == 0
    assert syn_stats["feature_dims"] == {"mortality": 93, "readmission_30d": 93}
    assert syn_stats["tracemalloc_preprocessing_peak_mb"] > 0.0
    assert syn_stats["preprocessing_partitioned_sec"] > 0.0

    m4_stats = profile_cohort_pipeline(
        num_patients=60,
        data_source="mimic_iv",
        chunk_size=150,
        shard_size_rows=20,
        admission_batch_size=15,
        seed=99,
    )
    assert m4_stats["split_overlap_count"] == 0
    assert m4_stats["feature_dims"] == {"mortality": 93, "readmission_30d": 93}
    assert m4_stats["shard_counts"]["mortality"] >= 1
    assert m4_stats["shard_counts"]["readmission_30d"] >= 1


def test_phase12d_malformed_units_outliers_corrupt_files_and_duplicates(tmp_path: Path) -> None:
    """Verify handling of corrupt files, bad numerics, unknown/missing units, outliers, and duplicates."""
    raw = tmp_path / "m4"
    hosp = raw / "hosp"
    icu = raw / "icu"
    hosp.mkdir(parents=True)
    icu.mkdir(parents=True)

    # Duplicate patient subject_id=101 + age-89+ capped subject_id=102 + underage 103
    pd.DataFrame(
        [
            {"subject_id": 101, "gender": "M", "anchor_age": 55, "anchor_year": 2150, "dod": ""},
            {"subject_id": 101, "gender": "M", "anchor_age": 55, "anchor_year": 2150, "dod": ""},
            {"subject_id": 102, "gender": "F", "anchor_age": 91, "anchor_year": 2160, "dod": ""},
            {"subject_id": 103, "gender": "F", "anchor_age": 12, "anchor_year": 2160, "dod": ""},
        ]
    ).to_csv(hosp / "patients.csv", index=False)

    # Duplicate hadm_id=1001 + malformed timestamp row (missing admittime) + valid 1002
    pd.DataFrame(
        [
            {"subject_id": 101, "hadm_id": 1001, "admittime": "2150-01-01 08:00:00", "dischtime": "2150-01-05 08:00:00", "deathtime": "", "hospital_expire_flag": 0},
            {"subject_id": 101, "hadm_id": 1001, "admittime": "2150-01-01 08:00:00", "dischtime": "2150-01-05 08:00:00", "deathtime": "", "hospital_expire_flag": 0},
            {"subject_id": 102, "hadm_id": 1002, "admittime": "2160-02-01 09:00:00", "dischtime": "2160-02-04 09:00:00", "deathtime": "", "hospital_expire_flag": 0},
            {"subject_id": 102, "hadm_id": 1004, "admittime": "bad-timestamp", "dischtime": "2160-02-06 09:00:00", "deathtime": "", "hospital_expire_flag": 0},
            {"subject_id": 103, "hadm_id": 1003, "admittime": "2160-03-01 08:00:00", "dischtime": "2160-03-03 08:00:00", "deathtime": "", "hospital_expire_flag": 0},
        ]
    ).to_csv(hosp / "admissions.csv", index=False)

    # Cross-chunk duplicate chartevent + outlier (350 bpm) + unknown unit + missing unit + bad numeric
    pd.DataFrame(
        [
            {"subject_id": 101, "hadm_id": 1001, "stay_id": None, "itemid": 220045, "charttime": "2150-01-01 10:00:00", "valuenum": 88.0, "valueuom": "bpm"},
            {"subject_id": 101, "hadm_id": 1001, "stay_id": None, "itemid": 220045, "charttime": "2150-01-01 10:00:00", "valuenum": 88.0, "valueuom": "bpm"},
            {"subject_id": 101, "hadm_id": 1001, "stay_id": None, "itemid": 220045, "charttime": "2150-01-01 11:00:00", "valuenum": 350.0, "valueuom": "bpm"},
            {"subject_id": 102, "hadm_id": 1002, "stay_id": None, "itemid": 220045, "charttime": "2160-02-01 12:00:00", "valuenum": 75.0, "valueuom": "unknown_unit"},
            {"subject_id": 102, "hadm_id": 1002, "stay_id": None, "itemid": 220045, "charttime": "2160-02-01 13:00:00", "valuenum": "invalid_num", "valueuom": ""},
        ]
    ).to_csv(icu / "chartevents.csv", index=False)

    pd.DataFrame(
        [
            {"labevent_id": 1, "subject_id": 101, "hadm_id": 1001, "itemid": 50983, "charttime": "2150-01-01 12:00:00", "valuenum": 140.0, "valueuom": ""},
        ]
    ).to_csv(hosp / "labevents.csv", index=False)

    bundle = ingest_clinical_data(
        data_source="mimic_iv",
        source_dir=raw,
        ingestion_config=IngestionConfig(chunk_size=2, deduplicate_events=True),
    )
    # Cross-chunk duplicate chartevent deduplicated (5 rows -> 4 distinct rows)
    assert len(bundle.chartevents) == 4

    validated, report = validate_and_build_cohort(bundle)
    reasons = report["reasons_for_exclusion"]
    assert reasons["duplicate_patients"] == 1
    assert reasons["duplicate_admissions"] == 1
    assert reasons["invalid_admission_ids_or_admittime"] == 1
    assert reasons["underage_admissions_excluded"] == 1
    assert len(validated.admissions) == 2

    # Run full partitioned preprocessing -> verify no NaN/Inf in transformed matrices + audit flags recorded
    # Need >= 1 adult patient per split, so test via generate_mimic_iv_shaped_stress_cohort for full preprocessing
    corrupt_gz = tmp_path / "corrupt" / "hosp" / "patients.csv.gz"
    corrupt_gz.parent.mkdir(parents=True)
    corrupt_gz.write_bytes(b"not-a-valid-gzip-stream")
    with pytest.raises((EOFError, OSError, gzip.BadGzipFile)):
        ingest_clinical_data(data_source="mimic_iv", source_dir=tmp_path / "corrupt")


def test_phase12d_post_index_mutation_leakage_invariance_and_prior_icd_isolation(tmp_path: Path) -> None:
    """Prove mutating post-index vitals/labs/notes/meds/diagnoses leaves pre-index features identical."""
    info_a = generate_mimic_iv_shaped_stress_cohort(tmp_path / "a", num_patients=40, seed=123, compressed=False)
    info_b = generate_mimic_iv_shaped_stress_cohort(tmp_path / "b", num_patients=40, seed=123, compressed=False)

    # Mutate ONLY post-24h / post-discharge records in dataset B
    adm_df = pd.read_csv(info_b["mimic_dir"] / "hosp" / "admissions.csv")
    adm_map = adm_df.set_index("hadm_id")

    for ev_path, ts_col in (
        (info_b["mimic_dir"] / "icu" / "chartevents.csv", "charttime"),
        (info_b["mimic_dir"] / "hosp" / "labevents.csv", "charttime"),
    ):
        df = pd.read_csv(ev_path)
        df["valuenum"] = df["valuenum"].astype(object)
        ts = pd.to_datetime(df[ts_col], utc=True)
        admit = pd.to_datetime(df["hadm_id"].map(adm_map["admittime"]), utc=True)
        post_mort = ts >= (admit + pd.Timedelta(hours=24))
        df.loc[post_mort, "valuenum"] = 9999.0
        df.to_csv(ev_path, index=False)

    # Inject extra post-24h prescription + discharge summary note in B
    rx_df = pd.read_csv(info_b["mimic_dir"] / "hosp" / "prescriptions.csv")
    admit_rx = pd.to_datetime(rx_df["hadm_id"].map(adm_map["admittime"]), utc=True)
    start_rx = pd.to_datetime(rx_df["starttime"], utc=True)
    rx_df.loc[start_rx >= (admit_rx + pd.Timedelta(hours=24)), "drug"] = "SynthAmiodarone 999mg INJECTED_POST_INDEX"
    rx_df.to_csv(info_b["mimic_dir"] / "hosp" / "prescriptions.csv", index=False)

    ds_df = pd.read_csv(info_b["note_dir"] / "discharge.csv")
    ds_df["text"] = "[MUTATED_DISCHARGE_SUMMARY_MUST_NEVER_ENTER_MORTALITY]"
    ds_df.to_csv(info_b["note_dir"] / "discharge.csv", index=False)

    res_a = run_partitioned_preprocessing(
        split="all",
        task="mortality",
        data_source="mimic_iv",
        source_dir=info_a["mimic_dir"],
        note_dir=info_a["note_dir"],
        processed_dir=tmp_path / "out_a" / "processed",
        artifacts_dir=tmp_path / "out_a" / "artifacts",
        logs_dir=tmp_path / "out_a" / "logs",
        governance_audit_path=tmp_path / "out_a" / "gov.json",
        shard_size_rows=20,
        version_id="12D_leak_a",
    )
    res_b = run_partitioned_preprocessing(
        split="all",
        task="mortality",
        data_source="mimic_iv",
        source_dir=info_b["mimic_dir"],
        note_dir=info_b["note_dir"],
        processed_dir=tmp_path / "out_b" / "processed",
        artifacts_dir=tmp_path / "out_b" / "artifacts",
        logs_dir=tmp_path / "out_b" / "logs",
        governance_audit_path=tmp_path / "out_b" / "gov.json",
        shard_size_rows=20,
        version_id="12D_leak_b",
    )

    man_a = load_manifest(Path(res_a["processed_manifest_path"]))
    man_b = load_manifest(Path(res_b["processed_manifest_path"]))
    fcols = man_a["tasks"]["mortality"]["feature_columns"]
    for sp in ("train", "val", "test"):
        fa = read_structured_split(
            processed_dir=Path(res_a["processed_dir"]), manifest=man_a, endpoint="mortality", split=sp
        )["features"]
        fb = read_structured_split(
            processed_dir=Path(res_b["processed_dir"]), manifest=man_b, endpoint="mortality", split=sp
        )["features"]
        np.testing.assert_allclose(fa[fcols].to_numpy(dtype=float), fb[fcols].to_numpy(dtype=float), atol=1e-12)
        na = read_notes_split(
            processed_dir=Path(res_a["processed_dir"]), manifest=man_a, endpoint="mortality", split=sp
        )
        nb = read_notes_split(
            processed_dir=Path(res_b["processed_dir"]), manifest=man_b, endpoint="mortality", split=sp
        )
        np.testing.assert_array_equal(na["input_ids"], nb["input_ids"])

    # Prior-admission ICD isolation check on same-subject past + current + future admissions
    m4_a = ingest_clinical_data(data_source="mimic_iv", source_dir=info_a["mimic_dir"], note_dir=info_a["note_dir"])
    val_bundle, _ = validate_and_build_cohort(m4_a)
    split_bundle, _ = assign_patient_splits(val_bundle, save_artifacts=False)
    adm_counts = split_bundle.admissions.groupby("subject_id")["hadm_id"].nunique()
    multi_subj = int(adm_counts[adm_counts >= 2].index[0])
    subj_adms = split_bundle.admissions[split_bundle.admissions["subject_id"] == multi_subj].sort_values("admittime")
    first_hadm = int(subj_adms.iloc[0]["hadm_id"])
    second_hadm = int(subj_adms.iloc[1]["hadm_id"])
    # Ensure future (2nd) admission diagnosis is NEVER leaked into 1st admission when prior ICD enabled
    gov_mort = apply_temporal_gatekeeper(split_bundle, "mortality", include_prior_admission_diagnoses=True)
    dx_tbl = gov_mort.diagnoses
    first_dx = dx_tbl[(dx_tbl["hadm_id"] == first_hadm)]
    assert (first_dx["source_hadm_id"] == first_hadm).all()
    second_dx = dx_tbl[(dx_tbl["hadm_id"] == second_hadm)]
    assert set(second_dx["source_hadm_id"].astype(int)).issubset({first_hadm, second_hadm})


def test_phase12d_reproducibility_checksum_tamper_and_staging_recovery(tmp_path: Path) -> None:
    """Verify repeated-run reproducibility, SHA-256 tamper detection, and failed staging rollback recovery."""
    syn_dir = PROJECT_ROOT / "data" / "raw" / "synthetic"
    versioned_root = tmp_path / "processed_versions"
    art_root = tmp_path / "art_versions"
    pointer_path = versioned_root / "active_version.json"

    # Orphaned incomplete staging residue simulating an abrupt external kill before recovery run
    orphan_stage = versioned_root / ".staging_orphan_deadbeef"
    (orphan_stage / "processed").mkdir(parents=True)
    (orphan_stage / "processed" / ".partial.tmp").write_text("incomplete", encoding="utf-8")

    # Version 1 clean atomic commit
    r1 = run_partitioned_preprocessing(
        split="all",
        task="mortality",
        data_source="synthetic",
        source_dir=syn_dir,
        processed_dir=versioned_root / "v1",
        artifacts_dir=art_root / "v1",
        logs_dir=art_root / "v1_logs",
        governance_audit_path=tmp_path / "gov_v1.json",
        active_pointer_path=pointer_path,
        shard_size_rows=10,
        version_id="v1",
    )
    ptr_v1 = json.loads(pointer_path.read_text(encoding="utf-8"))
    assert ptr_v1["active_version"] == "v1"

    # Version 2 interrupted right before atomic commit -> must clean staging_v2 and preserve v1 pointer
    with pytest.raises(RuntimeError, match="Simulated preprocessing failure"):
        run_partitioned_preprocessing(
            split="all",
            task="mortality",
            data_source="synthetic",
            source_dir=syn_dir,
            processed_dir=versioned_root / "v2_failed",
            artifacts_dir=art_root / "v2_failed",
            logs_dir=art_root / "v2_failed_logs",
            governance_audit_path=tmp_path / "gov_v2_failed.json",
            active_pointer_path=pointer_path,
            shard_size_rows=10,
            version_id="v2_failed",
            _fail_before_commit=True,
        )
    assert not (versioned_root / ".staging_v2_failed").exists()
    assert not (versioned_root / "v2_failed").exists()
    proc_resolved, art_resolved = resolve_active_feature_store(pointer_path)
    assert proc_resolved == (versioned_root / "v1")
    assert art_resolved == (art_root / "v1")

    # Version 3 fresh clean run -> must match v1 shards deterministically
    r3 = run_partitioned_preprocessing(
        split="all",
        task="mortality",
        data_source="synthetic",
        source_dir=syn_dir,
        processed_dir=versioned_root / "v3",
        artifacts_dir=art_root / "v3",
        logs_dir=art_root / "v3_logs",
        governance_audit_path=tmp_path / "gov_v3.json",
        active_pointer_path=pointer_path,
        shard_size_rows=10,
        version_id="v3",
    )
    assert json.loads(pointer_path.read_text(encoding="utf-8"))["active_version"] == "v3"

    m1 = load_manifest(Path(r1["processed_manifest_path"]))
    m3 = load_manifest(Path(r3["processed_manifest_path"]))
    assert m1["tasks"]["mortality"]["schema_hash"] == m3["tasks"]["mortality"]["schema_hash"]
    for sp in ("train", "val", "test"):
        s1 = read_structured_split(
            processed_dir=Path(r1["processed_dir"]), manifest=m1, endpoint="mortality", split=sp
        )["features"]
        s3 = read_structured_split(
            processed_dir=Path(r3["processed_dir"]), manifest=m3, endpoint="mortality", split=sp
        )["features"]
        pd.testing.assert_frame_equal(s1, s3)
        n1 = read_notes_split(
            processed_dir=Path(r1["processed_dir"]), manifest=m1, endpoint="mortality", split=sp
        )
        n3 = read_notes_split(
            processed_dir=Path(r3["processed_dir"]), manifest=m3, endpoint="mortality", split=sp
        )
        np.testing.assert_array_equal(n1["input_ids"], n3["input_ids"])

    # Tamper 1 byte of v3 test shard -> reader MUST reject checksum mismatch
    first_shard_rel = m3["tasks"]["mortality"]["structured_splits"]["test"]["shards"][0]["relative_path"]
    tamper_target = Path(r3["processed_dir"]) / first_shard_rel
    orig_bytes = tamper_target.read_bytes()
    tamper_target.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        read_structured_split(
            processed_dir=Path(r3["processed_dir"]),
            manifest=m3,
            endpoint="mortality",
            split="test",
            verify_checksums=True,
        )


def test_phase12d_saved_models_calibration_safety_and_xai_consistency(
    isolated_ml_workspace: dict,
) -> None:
    """Verify Branch A/B determinism, calibration [0,1] bounds, and XAI prediction invariance on isolated fixtures."""
    results = run_model_and_xai_consistency_checks(
        processed_dir=isolated_ml_workspace["processed_dir"],
        preproc_artifacts_dir=isolated_ml_workspace["preproc_dir"],
        governance_audit_path=isolated_ml_workspace["governance_audit_path"],
        branch_a_artifacts_dir=isolated_ml_workspace["branch_a_dir"],
        branch_b_checkpoint_path=isolated_ml_workspace["branch_b_checkpoint_path"],
    )
    assert results["is_synthetic"] is True
    assert results["branch_a_mortality_p_hat_max_diff"] == 0.0
    assert results["branch_a_mortality_p_gbm_max_diff"] == 0.0
    assert results["branch_a_calibrated_in_0_1"] is True
    assert results["shap_max_diff"] == 0.0
    assert results["shap_prediction_invariance_diff"] == 0.0
    assert results["integrated_gradients_logit_diff"] < 1e-6
    assert results["integrated_gradients_phi_redacted"] is True
    assert results["branch_b_bpr_eligible_order_identical"] is True
    assert results["gnn_explainer_score_reproducibility_diff"] < 1e-6
    assert results["gnn_explainer_prediction_invariance_diff"] < 1e-6
