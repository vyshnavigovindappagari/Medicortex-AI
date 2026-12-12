"""Unit tests for Phase 5D end-to-end pipeline orchestrator, validation, and CLI."""

import json
from pathlib import Path

import pandas as pd
import pytest

from ml.data_pipeline import run_pipeline
from ml.data_pipeline.run_pipeline import (
    PipelineExecutionError,
    main,
    run_end_to_end_pipeline,
)


def _run_isolated_synthetic(base: Path) -> dict:
    return run_end_to_end_pipeline(
        source="synthetic",
        validate_only=False,
        source_dir=base / "raw_synthetic",
        processed_dir=base / "processed",
        artifacts_dir=base / "artifacts",
        logs_dir=base / "logs",
        governance_audit_path=base / "governance" / "governance_audit.json",
        runs_dir=base / "runs",
    )


def test_invalid_source_and_missing_mimic_iv_fail_cleanly(tmp_path: Path) -> None:
    """Verify invalid sources and missing MIMIC-IV directories fail without synthetic fallback."""
    with pytest.raises(PipelineExecutionError, match="Unsupported --source"):
        run_end_to_end_pipeline(source="invalid_source", runs_dir=tmp_path / "runs")

    # Missing MIMIC-IV directory -> non-zero CLI exit code & no runs created
    missing_dir = tmp_path / "missing_mimic_iv"
    exit_code = main(
        [
            "--source",
            "mimic_iv",
            "--source-dir",
            str(missing_dir),
            "--runs-dir",
            str(tmp_path / "runs"),
        ]
    )
    assert exit_code == 1
    assert not (tmp_path / "runs").exists()

    # Existing empty directory missing hosp/patients & hosp/admissions -> fails
    empty_dir = tmp_path / "empty_mimic_iv"
    empty_dir.mkdir()
    with pytest.raises(PipelineExecutionError, match="Missing mandatory MIMIC-IV files"):
        run_end_to_end_pipeline(
            source="mimic_iv",
            source_dir=empty_dir,
            runs_dir=tmp_path / "runs2",
        )


def test_synthetic_end_to_end_provenance_and_validate_only(tmp_path: Path) -> None:
    """Verify synthetic pipeline execution, SHA-256 manifest, provenance, and validate-only."""
    res = _run_isolated_synthetic(tmp_path)
    run_dir = Path(res["run_dir"])

    for fname in (
        "pipeline_report.json",
        "pipeline_report.md",
        "artifact_manifest.json",
        "validation_report.json",
    ):
        assert (run_dir / fname).is_file()

    report = res["pipeline_report"]
    assert report["status"] == "success"
    assert report["provenance"]["dataset_source"] == "synthetic"
    assert report["provenance"]["is_synthetic"] is True
    assert report["provenance"]["dataset_type"] == "synthetic_development_testing"
    assert set(report["endpoints"]) == {"mortality", "readmission_30d"}

    md_text = (run_dir / "pipeline_report.md").read_text(encoding="utf-8")
    assert "synthetic development/testing fixtures" in md_text
    assert "[SYNTHETIC_CLINICAL_NOTE_FOR_TESTING]" not in md_text

    manifest = res["artifact_manifest"]
    assert manifest["artifact_count"] > 20
    for entry in manifest["artifacts"]:
        assert len(entry["sha256"]) == 64
        assert entry["validation_status"] == "valid"

    # --validate-only must NOT modify existing processed artifacts
    feat_file = tmp_path / "processed" / "mortality" / "features_train.csv"
    before_bytes = feat_file.read_bytes()
    before_mtime = feat_file.stat().st_mtime_ns

    val_res = run_end_to_end_pipeline(
        source="synthetic",
        validate_only=True,
        source_dir=tmp_path / "raw_synthetic",
        processed_dir=tmp_path / "processed",
        artifacts_dir=tmp_path / "artifacts",
        logs_dir=tmp_path / "logs",
        governance_audit_path=tmp_path / "governance" / "governance_audit.json",
        runs_dir=tmp_path / "runs",
    )
    assert val_res["pipeline_report"]["validate_only"] is True
    assert val_res["pipeline_report"]["stages"]["dataset_preparation"]["status"] == "skipped_validate_only"
    assert val_res["pipeline_report"]["stages"]["modality_preprocessing"]["status"] == "skipped_validate_only"
    assert feat_file.read_bytes() == before_bytes
    assert feat_file.stat().st_mtime_ns == before_mtime


def test_execution_order_and_failed_stage_stops_dependent_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify strict stage ordering and that failure stops downstream stages."""
    calls: list[str] = []

    orig_validate_cfg = run_pipeline._validate_configuration
    orig_prepare = run_pipeline._prepare_dataset
    orig_preproc = run_pipeline.run_phase5c_preprocessing
    orig_gov = run_pipeline._validate_governance_outputs
    orig_art = run_pipeline._validate_artifacts_and_logs

    def spy_cfg(**kwargs):
        calls.append("config_validation")
        return orig_validate_cfg(**kwargs)

    def spy_prepare(ctx):
        calls.append("dataset_preparation")
        return orig_prepare(ctx)

    def spy_preproc(**kwargs):
        calls.append("modality_preprocessing")
        return orig_preproc(**kwargs)

    def spy_gov(**kwargs):
        calls.append("governance_validation")
        return orig_gov(**kwargs)

    def spy_art(**kwargs):
        calls.append("artifact_validation")
        return orig_art(**kwargs)

    monkeypatch.setattr(run_pipeline, "_validate_configuration", spy_cfg)
    monkeypatch.setattr(run_pipeline, "_prepare_dataset", spy_prepare)
    monkeypatch.setattr(run_pipeline, "run_phase5c_preprocessing", spy_preproc)
    monkeypatch.setattr(run_pipeline, "_validate_governance_outputs", spy_gov)
    monkeypatch.setattr(run_pipeline, "_validate_artifacts_and_logs", spy_art)

    _run_isolated_synthetic(tmp_path / "order")
    assert calls == [
        "config_validation",
        "dataset_preparation",
        "modality_preprocessing",
        "governance_validation",
        "artifact_validation",
    ]

    # Now make dataset_preparation fail and ensure downstream stages never run
    calls.clear()

    def failing_prepare(_):
        calls.append("dataset_preparation_failed")
        raise PipelineExecutionError("dataset_preparation", "Simulated preparation failure")

    monkeypatch.setattr(run_pipeline, "_prepare_dataset", failing_prepare)
    fail_runs = tmp_path / "fail_runs"
    with pytest.raises(PipelineExecutionError, match="Simulated preparation failure"):
        run_end_to_end_pipeline(
            source="synthetic",
            source_dir=tmp_path / "fail_raw",
            processed_dir=tmp_path / "fail_proc",
            artifacts_dir=tmp_path / "fail_art",
            logs_dir=tmp_path / "fail_logs",
            governance_audit_path=tmp_path / "fail_gov.json",
            runs_dir=fail_runs,
        )
    assert calls == ["config_validation", "dataset_preparation_failed"]
    assert not fail_runs.exists()


def test_validation_catches_overlap_row_mismatch_missing_corrupt_and_source_mixing(
    tmp_path: Path,
) -> None:
    """Verify validate-only catches overlap, row mismatch, missing/corrupt artifacts, logs, and source mixing."""
    _run_isolated_synthetic(tmp_path)

    def _validate(src: str = "synthetic") -> None:
        run_end_to_end_pipeline(
            source=src,
            validate_only=True,
            source_dir=tmp_path / "raw_synthetic",
            processed_dir=tmp_path / "processed",
            artifacts_dir=tmp_path / "artifacts",
            logs_dir=tmp_path / "logs",
            governance_audit_path=tmp_path / "governance" / "governance_audit.json",
            runs_dir=tmp_path / "runs",
        )

    # 1. No synthetic/MIMIC-IV source mixing
    with pytest.raises(PipelineExecutionError, match="Provenance mismatch"):
        _validate("mimic_iv")

    # 2. Corrupted transformation JSONL log
    log_file = tmp_path / "logs" / "transformations_mortality.jsonl"
    orig_log = log_file.read_text(encoding="utf-8")
    log_file.write_text("{corrupt_json_line\n", encoding="utf-8")
    with pytest.raises(PipelineExecutionError, match="Malformed JSONL"):
        _validate()
    log_file.write_text(orig_log, encoding="utf-8")

    # 3. Feature & label row mismatch
    lbl_file = tmp_path / "processed" / "mortality" / "labels_val.csv"
    orig_lbl = lbl_file.read_text(encoding="utf-8")
    lbl_df = pd.read_csv(lbl_file)
    lbl_df.iloc[:-1].to_csv(lbl_file, index=False)
    with pytest.raises(PipelineExecutionError, match="Row count mismatch"):
        _validate()
    lbl_file.write_text(orig_lbl, encoding="utf-8")

    # 4. Patient overlap / split mismatch across splits
    feat_val_file = tmp_path / "processed" / "mortality" / "features_val.csv"
    orig_feat_val = feat_val_file.read_text(encoding="utf-8")
    feat_train_df = pd.read_csv(tmp_path / "processed" / "mortality" / "features_train.csv")
    feat_val_df = pd.read_csv(feat_val_file)
    feat_val_df.loc[0, "subject_id"] = feat_train_df.loc[0, "subject_id"]
    feat_val_df.to_csv(feat_val_file, index=False)
    with pytest.raises(PipelineExecutionError, match="disagrees with patient_splits.csv"):
        _validate()
    feat_val_file.write_text(orig_feat_val, encoding="utf-8")

    # 5. Missing fitted artifact
    imp_file = tmp_path / "artifacts" / "mortality" / "imputer.joblib"
    imp_bytes = imp_file.read_bytes()
    imp_file.unlink()
    with pytest.raises(PipelineExecutionError, match="Missing mortality artifact"):
        _validate()
    imp_file.write_bytes(imp_bytes)

    # 6. Corrupted feature store manifest
    man_file = tmp_path / "artifacts" / "feature_store_manifest.json"
    orig_man = man_file.read_text(encoding="utf-8")
    man_file.write_text("{not_valid_json", encoding="utf-8")
    with pytest.raises(PipelineExecutionError, match="Corrupted feature store manifest"):
        _validate()
    man_file.write_text(orig_man, encoding="utf-8")
