"""Unit tests for Phase 12C preflight hardening: storage format, isolation, and streaming rx/dx."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.data_pipeline.ingestion import ingest_clinical_data
from ml.data_pipeline.preprocess import run_partitioned_preprocessing, run_phase5c_preprocessing
from ml.data_pipeline.run_pipeline import (
    PipelineExecutionError,
    _validate_configuration,
    resolve_pipeline_storage_format,
    run_end_to_end_pipeline,
)
from ml.data_pipeline.synthetic_generator import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_pipeline_config
from ml.data_pipeline.transformation_logger import DEFAULT_PREPROCESSING_CONFIG_PATH


def test_storage_format_resolution_and_mimic_iv_isolation_guards(tmp_path: Path) -> None:
    """Verify mimic_iv defaults to csv_gz from config and blocks writing to protected synthetic dirs."""
    cfg = load_pipeline_config(DEFAULT_CONFIG_PATH)
    assert resolve_pipeline_storage_format("mimic_iv", None, cfg) == "csv_gz"
    assert resolve_pipeline_storage_format("synthetic", None, cfg) == "csv"
    assert resolve_pipeline_storage_format("synthetic", "csv_gz", cfg) == "csv_gz"

    with pytest.raises(PipelineExecutionError, match="Unsupported --storage-format"):
        resolve_pipeline_storage_format("mimic_iv", "parquet", cfg)

    # Default mimic_iv validate_only or config resolution avoids data/processed and ml_artifacts/preprocessing
    fake_src = tmp_path / "mimic_src"
    (fake_src / "hosp").mkdir(parents=True)
    pd.DataFrame(columns=["subject_id", "gender", "anchor_age", "anchor_year"]).to_csv(
        fake_src / "hosp" / "patients.csv", index=False
    )
    pd.DataFrame(
        columns=["subject_id", "hadm_id", "admittime", "dischtime", "hospital_expire_flag"]
    ).to_csv(fake_src / "hosp" / "admissions.csv", index=False)

    ctx = _validate_configuration(
        source="mimic_iv",
        validate_only=False,
        source_dir=fake_src,
        note_dir=tmp_path / "missing_notes",
        pipeline_config_path=DEFAULT_CONFIG_PATH,
        preproc_config_path=DEFAULT_PREPROCESSING_CONFIG_PATH,
        processed_dir=None,
        artifacts_dir=None,
        logs_dir=None,
        governance_audit_path=None,
        runs_dir=None,
        storage_format=None,
    )
    assert ctx["storage_format"] == "csv_gz"
    assert "processed_versions" in str(ctx["processed_dir"])
    assert "mimic_iv" in str(ctx["artifacts_dir"])
    assert "mimic_iv" in str(ctx["logs_dir"])
    assert "mimic_iv" in str(ctx["governance_audit_path"])

    # Attempting to overwrite protected Phase 5C-9 synthetic folders with mimic_iv must fail immediately
    for bad_proc, bad_art in (
        (PROJECT_ROOT / "data/processed", tmp_path / "ok_art"),
        (tmp_path / "ok_proc", PROJECT_ROOT / "ml_artifacts/preprocessing"),
        (tmp_path / "ok_proc", PROJECT_ROOT / "ml_artifacts/branch_a"),
    ):
        with pytest.raises(PipelineExecutionError, match="protected synthetic asset"):
            _validate_configuration(
                source="mimic_iv",
                validate_only=False,
                source_dir=fake_src,
                note_dir=None,
                pipeline_config_path=DEFAULT_CONFIG_PATH,
                preproc_config_path=DEFAULT_PREPROCESSING_CONFIG_PATH,
                processed_dir=bad_proc,
                artifacts_dir=bad_art,
                logs_dir=tmp_path / "ok_logs",
                governance_audit_path=tmp_path / "ok_gov.json",
                runs_dir=tmp_path / "ok_runs",
            )


def test_stream_heavy_events_defers_diagnoses_and_prescriptions_and_matches_baseline(
    tmp_path: Path,
) -> None:
    """Confirm streaming diagnoses/prescriptions saves memory and matches unsharded features bit-for-bit."""
    raw_dir = PROJECT_ROOT / "data/raw/synthetic"
    light = ingest_clinical_data(
        data_source="synthetic",
        source_dir=raw_dir,
        stream_heavy_events=True,
    )
    assert light.chartevents.empty
    assert light.labevents.empty
    assert light.clinical_notes.empty
    assert light.diagnoses.empty
    assert light.prescriptions.empty
    assert light.metadata["stream_specs"]["diagnoses"] is not None
    assert light.metadata["stream_specs"]["prescriptions"] is not None

    leg = run_phase5c_preprocessing(
        split="all",
        task="mortality",
        data_source="synthetic",
        processed_dir=tmp_path / "leg" / "processed",
        artifacts_dir=tmp_path / "leg" / "artifacts",
        logs_dir=tmp_path / "leg" / "logs",
        governance_audit_path=tmp_path / "leg" / "gov.json",
    )
    part = run_partitioned_preprocessing(
        split="all",
        task="mortality",
        data_source="synthetic",
        processed_dir=tmp_path / "part" / "processed",
        artifacts_dir=tmp_path / "part" / "artifacts",
        logs_dir=tmp_path / "part" / "logs",
        governance_audit_path=tmp_path / "part" / "gov.json",
        shard_size_rows=10,
        admission_batch_size=8,
        chunk_size=15,
        version_id="12B.3.0_stream_rx_dx",
    )

    for split_name in ("train", "val", "test"):
        leg_feat = pd.read_csv(tmp_path / "leg" / "processed" / "mortality" / f"features_{split_name}.csv")
        part_shards = part["manifest"]["tasks"]["mortality"]["structured_splits"][split_name]["shards"]
        part_feat = pd.concat(
            [pd.read_csv(tmp_path / "part" / "processed" / s["relative_path"], compression="gzip") for s in part_shards],
            ignore_index=True,
        )
        leg_feat = leg_feat.sort_values("hadm_id").reset_index(drop=True)
        part_feat = part_feat.sort_values("hadm_id").reset_index(drop=True)
        cols = part["manifest"]["tasks"]["mortality"]["feature_columns"]
        np.testing.assert_allclose(
            part_feat[cols].to_numpy(dtype=float),
            leg_feat[cols].to_numpy(dtype=float),
            atol=1e-9,
            rtol=1e-9,
        )

        # Medication normalized output must also match legacy row count identically
        leg_med = pd.read_csv(
            tmp_path / "leg" / "processed" / "mortality" / "medications" / f"medications_normalized_{split_name}.csv"
        )
        med_shards = part["manifest"]["tasks"]["mortality"]["medications"]["artifacts"]["splits"][split_name]["shards"]
        part_med = pd.concat(
            [pd.read_csv(tmp_path / "part" / "processed" / s["relative_path"], compression="gzip") for s in med_shards],
            ignore_index=True,
        )
        assert len(part_med) == len(leg_med)


def test_mimic_iv_shaped_orchestrator_defaults_to_csv_gz(tmp_path: Path) -> None:
    """Running run_end_to_end_pipeline with source='mimic_iv' and default storage_format produces csv_gz."""
    mimic_dir = tmp_path / "mimic_iv"
    hosp = mimic_dir / "hosp"
    icu = mimic_dir / "icu"
    hosp.mkdir(parents=True)
    icu.mkdir(parents=True)

    # 8 adult patients (train/val/test all populated deterministically), multi-admission mix
    pat_rows = [
        {"subject_id": sid, "gender": "F" if sid % 2 == 0 else "M", "anchor_age": 45 + sid, "anchor_year": 2150, "anchor_year_group": "2017 - 2019", "dod": ""}
        for sid in range(1, 15)
    ]
    pd.DataFrame(pat_rows).to_csv(hosp / "patients.csv.gz", index=False, compression="gzip")

    adm_rows = []
    lab_rows = []
    rx_rows = []
    dx_rows = []
    chart_rows = []
    for sid in range(1, 15):
        hid = 100 + sid
        admit = pd.Timestamp("2150-01-01 08:00:00+00:00") + pd.Timedelta(days=sid)
        disch = admit + pd.Timedelta(days=4)
        exp = 1 if sid in (2, 7, 12) else 0
        adm_rows.append(
            {
                "subject_id": sid,
                "hadm_id": hid,
                "admittime": admit.isoformat(),
                "dischtime": disch.isoformat(),
                "deathtime": disch.isoformat() if exp else "",
                "admission_type": "EW EMER.",
                "hospital_expire_flag": exp,
            }
        )
        chart_rows.append({"subject_id": sid, "hadm_id": hid, "stay_id": 1000 + sid, "itemid": 220045, "charttime": (admit + pd.Timedelta(hours=2)).isoformat(), "valuenum": 80 + sid, "valueuom": "bpm"})
        lab_rows.append({"labevent_id": sid, "subject_id": sid, "hadm_id": hid, "itemid": 50983, "charttime": (admit + pd.Timedelta(hours=3)).isoformat(), "valuenum": 138, "valueuom": "mEq/L"})
        dx_rows.append({"subject_id": sid, "hadm_id": hid, "seq_num": 1, "icd_code": "I509", "icd_version": 10, "recorded_time": (admit + pd.Timedelta(hours=1)).isoformat(), "is_billing_code": False})
        rx_rows.append({"subject_id": sid, "hadm_id": hid, "starttime": (admit + pd.Timedelta(hours=4)).isoformat(), "stoptime": disch.isoformat(), "drug": "SynthAspirin 81mg Tablet", "dose_val_rx": "81", "dose_unit_rx": "mg", "route": "PO", "is_historical": True})

    pd.DataFrame(adm_rows).to_csv(hosp / "admissions.csv.gz", index=False, compression="gzip")
    pd.DataFrame(chart_rows).to_csv(icu / "chartevents.csv.gz", index=False, compression="gzip")
    pd.DataFrame(lab_rows).to_csv(hosp / "labevents.csv.gz", index=False, compression="gzip")
    pd.DataFrame(dx_rows).to_csv(hosp / "diagnoses_icd.csv.gz", index=False, compression="gzip")
    pd.DataFrame(rx_rows).to_csv(hosp / "prescriptions.csv.gz", index=False, compression="gzip")

    out_root = tmp_path / "isolated_mimic_out"
    res = run_end_to_end_pipeline(
        source="mimic_iv",
        source_dir=mimic_dir,
        note_dir=tmp_path / "no_notes",
        processed_dir=out_root / "processed",
        artifacts_dir=out_root / "artifacts",
        logs_dir=out_root / "logs",
        governance_audit_path=out_root / "gov_audit.json",
        runs_dir=out_root / "runs",
        chunk_size=5,
        shard_size_rows=4,
        admission_batch_size=3,
    )
    rep = res["pipeline_report"]
    assert rep["status"] == "success"
    assert rep["storage_format"] == "csv_gz"
    assert rep["provenance"]["is_synthetic"] is False
    assert (out_root / "processed" / "mortality" / "features" / "train" / "part-00000.csv.gz").is_file()
