"""Unit tests for Stage 4 unified backward-compatible feature store readers & validators."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.branch_a_risk.data_loader import load_endpoint_dataset
from ml.data_pipeline.feature_store_reader import (
    load_manifest,
    read_notes_split,
    read_structured_split,
    resolve_manifest_version,
    validate_source_isolation,
)
from ml.data_pipeline.partitioning import assert_safe_relative_path
from ml.data_pipeline.preprocess import run_partitioned_preprocessing
from ml.data_pipeline.run_pipeline import PipelineExecutionError, run_end_to_end_pipeline


def test_orchestrator_and_branch_a_loader_support_12b3_partitioned_csv_gz(tmp_path: Path) -> None:
    """Verify Phase 5D orchestrator and Branch A data_loader support 12B.3.0 csv_gz shards end-to-end."""
    proc = tmp_path / "processed"
    art = tmp_path / "artifacts"
    logs = tmp_path / "logs"
    gov = tmp_path / "governance" / "governance_audit.json"
    runs = tmp_path / "runs"

    res = run_end_to_end_pipeline(
        source="synthetic",
        validate_only=False,
        source_dir=tmp_path / "raw_synth",
        processed_dir=proc,
        artifacts_dir=art,
        logs_dir=logs,
        governance_audit_path=gov,
        runs_dir=runs,
        storage_format="csv_gz",
        shard_size_rows=10,
        admission_batch_size=8,
    )
    assert res["pipeline_report"]["status"] == "success"
    manifest = load_manifest(art / "feature_store_manifest.json")
    assert resolve_manifest_version(manifest) == "12B.3.0"

    # --validate-only on 12B.3.0 store verifies all shards cleanly without overwriting
    part0 = proc / "mortality" / "features" / "train" / "part-00000.csv.gz"
    before_bytes = part0.read_bytes()
    val_res = run_end_to_end_pipeline(
        source="synthetic",
        validate_only=True,
        source_dir=tmp_path / "raw_synth",
        processed_dir=proc,
        artifacts_dir=art,
        logs_dir=logs,
        governance_audit_path=gov,
        runs_dir=runs,
    )
    assert val_res["pipeline_report"]["status"] == "success"
    assert part0.read_bytes() == before_bytes

    # Branch A data_loader reads the exact 12B.3.0 partitioned dataset cleanly
    ds = load_endpoint_dataset(
        "mortality",
        processed_dir=proc,
        artifacts_dir=art,
        governance_audit_path=gov,
        source_dir=tmp_path / "raw_synth",
    )
    assert ds.train.x_s.shape[1] == 93
    assert ds.is_synthetic is True
    assert len(ds.feature_columns) == 93
    assert ds.feature_schema_hash == manifest["tasks"]["mortality"]["schema_hash"]


def test_branch_a_loader_resolves_active_version_pointer(tmp_path: Path) -> None:
    """Verify Branch A data_loader can resolve active_version.json pointer cleanly."""
    ver_root = tmp_path / "processed_versions"
    art_root = tmp_path / "art_versions"
    pointer = ver_root / "active_version.json"
    gov = tmp_path / "governance_audit.json"

    run_partitioned_preprocessing(
        split="all",
        task="mortality",
        data_source="synthetic",
        versioned_root=ver_root,
        artifacts_dir=art_root / "v1",
        logs_dir=tmp_path / "logs",
        governance_audit_path=gov,
        active_pointer_path=pointer,
        version_id="12B.3.0_ptr_test",
        shard_size_rows=12,
    )
    ds = load_endpoint_dataset(
        "mortality",
        processed_dir=ver_root,
        artifacts_dir=art_root / "v1",
        governance_audit_path=gov,
    )
    assert ds.train.x_s.shape[0] > 0
    assert ds.val.x_s.shape[0] > 0
    assert ds.test.x_s.shape[0] > 0


def test_reader_security_checksum_traversal_and_source_isolation(tmp_path: Path) -> None:
    """Reject path traversal, tampered shard SHA-256, note misalignment, and source mixing."""
    res = run_partitioned_preprocessing(
        split="all",
        task="mortality",
        data_source="synthetic",
        processed_dir=tmp_path / "processed",
        artifacts_dir=tmp_path / "artifacts",
        logs_dir=tmp_path / "logs",
        shard_size_rows=12,
        version_id="12B.3.0_sec",
    )
    proc = tmp_path / "processed"
    manifest = res["manifest"]

    # 1. Path traversal rejection
    for bad_path in ("../escape.csv.gz", "C:/Windows/win.ini", "/etc/passwd", "mortality/../../secret.csv.gz"):
        with pytest.raises(ValueError, match="Unsafe|escapes"):
            assert_safe_relative_path(proc, bad_path)

    # 2. Source-isolation checks
    with pytest.raises(ValueError, match="Source isolation violation"):
        validate_source_isolation({"data_source": "mimic_iv", "is_synthetic": True})
    with pytest.raises(ValueError, match="Dataset source mismatch"):
        validate_source_isolation(manifest, expected_source="mimic_iv")

    # 3. Tampered csv.gz shard SHA-256 detection (and recovery test)
    shard_rel = manifest["tasks"]["mortality"]["structured_splits"]["train"]["shards"][0]["relative_path"]
    shard_file = proc / shard_rel
    orig_bytes = shard_file.read_bytes()
    shard_file.write_bytes(orig_bytes + b"tamper")
    try:
        with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
            read_structured_split(
                processed_dir=proc,
                manifest=manifest,
                endpoint="mortality",
                split="train",
                verify_checksums=True,
            )
    finally:
        shard_file.write_bytes(orig_bytes)

    # 4. Tampered NPZ chunk alignment / checksum detection
    note_pair = manifest["tasks"]["mortality"]["notes"]["artifacts"]["splits"]["train"]["shard_pairs"][0]
    npz_file = proc / note_pair["npz_relative_path"]
    orig_npz = npz_file.read_bytes()
    np.savez_compressed(
        npz_file,
        input_ids=np.zeros((1, 512), dtype=np.int64),
        attention_mask=np.zeros((1, 512), dtype=np.int64),
    )
    try:
        with pytest.raises(ValueError, match="SHA-256 mismatch|misalignment"):
            read_notes_split(
                processed_dir=proc,
                manifest=manifest,
                endpoint="mortality",
                split="train",
                load_tensors=True,
                verify_checksums=True,
            )
    finally:
        npz_file.write_bytes(orig_npz)

    # 5. Unsupported future manifest version rejection
    bad_man = dict(manifest, manifest_version="99.0.0")
    with pytest.raises(ValueError, match="Unsupported feature store manifest_version"):
        resolve_manifest_version(bad_man)
