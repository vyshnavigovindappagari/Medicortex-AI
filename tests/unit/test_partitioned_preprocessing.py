"""Unit tests for Stage 3 memory-bounded csv_gz partitioned preprocessing & atomic commits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.data_pipeline.partitioning import (
    SCHEMA_VERSION_PARTITIONED_12B3,
    compute_feature_schema_hash,
    sha256_file,
)
from ml.data_pipeline.preprocess import (
    run_partitioned_preprocessing,
    run_phase5c_preprocessing,
)

EXPECTED_93_SCHEMA_HASH = "99c5792d113b31d5a69ad81edcecf0af42bfe03c96c1f6be4b6ca0761ef69320"


def _read_feature_shards(processed_dir: Path, split_meta: dict) -> pd.DataFrame:
    frames = [
        pd.read_csv(processed_dir / shard["relative_path"], compression="gzip")
        for shard in split_meta["shards"]
    ]
    return pd.concat(frames, ignore_index=True)


def test_partitioned_csv_gz_matches_legacy_unsharded_93_features(tmp_path: Path) -> None:
    """Verify sharded csv_gz outputs match legacy 5C.1.0 numeric values and exact 93-feature schema."""
    legacy_dir = tmp_path / "legacy"
    part_dir = tmp_path / "partitioned"

    leg = run_phase5c_preprocessing(
        split="all",
        task="all",
        data_source="synthetic",
        processed_dir=legacy_dir / "processed",
        artifacts_dir=legacy_dir / "artifacts",
        logs_dir=legacy_dir / "logs",
        governance_audit_path=legacy_dir / "gov_audit.json",
    )
    res = run_partitioned_preprocessing(
        split="all",
        task="all",
        data_source="synthetic",
        processed_dir=part_dir / "processed",
        artifacts_dir=part_dir / "artifacts",
        logs_dir=part_dir / "logs",
        governance_audit_path=part_dir / "gov_audit.json",
        shard_size_rows=10,
        admission_batch_size=8,
        max_chunks_per_shard=5,
        version_id="12B.3.0_test_equiv",
    )

    manifest = res["manifest"]
    assert manifest["manifest_version"] == SCHEMA_VERSION_PARTITIONED_12B3
    assert manifest["storage_format"] == "csv_gz"
    assert manifest["partitioned"] is True
    assert manifest["is_synthetic"] is True

    for task_name in ("mortality", "readmission_30d"):
        t_man = manifest["tasks"][task_name]
        assert t_man["feature_count"] == 93
        assert t_man["schema_hash"] == EXPECTED_93_SCHEMA_HASH
        assert compute_feature_schema_hash(t_man["feature_columns"]) == EXPECTED_93_SCHEMA_HASH

        # Multi-shard train features verified against legacy single CSV
        train_meta = t_man["structured_splits"]["train"]
        assert train_meta["shard_count"] > 1
        for shard in train_meta["shards"]:
            shard_path = part_dir / "processed" / shard["relative_path"]
            assert shard_path.is_file()
            assert sha256_file(shard_path) == shard["sha256"]

        for split_name in ("train", "val", "test"):
            sp_meta = t_man["structured_splits"][split_name]
            sharded_feat = _read_feature_shards(part_dir / "processed", sp_meta)
            legacy_feat = pd.read_csv(
                legacy_dir / "processed" / task_name / f"features_{split_name}.csv"
            )

            sharded_feat = sharded_feat.sort_values("hadm_id").reset_index(drop=True)
            legacy_feat = legacy_feat.sort_values("hadm_id").reset_index(drop=True)
            assert list(sharded_feat.columns) == list(legacy_feat.columns)
            assert len(sharded_feat) == len(legacy_feat)
            assert sharded_feat["hadm_id"].equals(legacy_feat["hadm_id"])

            fcols = t_man["feature_columns"]
            np.testing.assert_allclose(
                sharded_feat[fcols].to_numpy(dtype=float),
                legacy_feat[fcols].to_numpy(dtype=float),
                atol=1e-9,
                rtol=1e-9,
            )

            # Verify aligned note chunk shards (.npz + .csv.gz)
            notes_sp = t_man["notes"]["artifacts"]["splits"][split_name]
            assert notes_sp["shard_count"] >= 1
            for pair in notes_sp["shard_pairs"]:
                npz_p = part_dir / "processed" / pair["npz_relative_path"]
                csv_p = part_dir / "processed" / pair["chunks_relative_path"]
                assert sha256_file(npz_p) == pair["npz_sha256"]
                assert sha256_file(csv_p) == pair["chunks_sha256"]
                with np.load(npz_p) as zf:
                    assert zf["input_ids"].shape == (pair["chunk_count"], 512)
                    assert zf["attention_mask"].shape == (pair["chunk_count"], 512)
                chunk_meta_df = pd.read_csv(csv_p, compression="gzip")
                assert len(chunk_meta_df) == pair["chunk_count"]

        # Verify transformation JSONL streamed cleanly without raw note text
        jsonl_path = part_dir / "logs" / f"transformations_{task_name}.jsonl"
        assert jsonl_path.is_file()
        raw_txt = jsonl_path.read_text(encoding="utf-8")
        assert "[SYNTHETIC_CLINICAL_NOTE_FOR_TESTING]" not in raw_txt


def test_batched_train_only_medians_are_batch_size_invariant(tmp_path: Path) -> None:
    """Running with small vs large admission_batch_size yields identical train medians & outputs."""
    small_b = tmp_path / "small_batch"
    large_b = tmp_path / "large_batch"

    r_small = run_partitioned_preprocessing(
        split="all",
        task="mortality",
        data_source="synthetic",
        processed_dir=small_b / "processed",
        artifacts_dir=small_b / "artifacts",
        logs_dir=small_b / "logs",
        admission_batch_size=7,
        shard_size_rows=10,
        version_id="12B.3.0_b7",
    )
    r_large = run_partitioned_preprocessing(
        split="all",
        task="mortality",
        data_source="synthetic",
        processed_dir=large_b / "processed",
        artifacts_dir=large_b / "artifacts",
        logs_dir=large_b / "logs",
        admission_batch_size=500,
        shard_size_rows=10,
        version_id="12B.3.0_b500",
    )

    m_small = json.loads((small_b / "artifacts" / "mortality" / "structured_metadata.json").read_text(encoding="utf-8"))
    m_large = json.loads((large_b / "artifacts" / "mortality" / "structured_metadata.json").read_text(encoding="utf-8"))
    assert m_small["train_imputation_statistics"] == m_large["train_imputation_statistics"]
    assert m_small["train_scaler_mean"] == m_large["train_scaler_mean"]
    assert m_small["train_scaler_scale"] == m_large["train_scaler_scale"]

    f_small = _read_feature_shards(
        small_b / "processed",
        r_small["manifest"]["tasks"]["mortality"]["structured_splits"]["train"],
    )
    f_large = _read_feature_shards(
        large_b / "processed",
        r_large["manifest"]["tasks"]["mortality"]["structured_splits"]["train"],
    )
    pd.testing.assert_frame_equal(f_small, f_large)


def test_atomic_versioned_publish_and_rollback_preserves_prior_active_version(tmp_path: Path) -> None:
    """Simulated failure prior to commit leaves active_version.json and prior version intact."""
    ver_root = tmp_path / "processed_versions"
    art_root = tmp_path / "art_versions"
    pointer = ver_root / "active_version.json"

    ok = run_partitioned_preprocessing(
        split="all",
        task="mortality",
        data_source="synthetic",
        versioned_root=ver_root,
        artifacts_dir=art_root / "v1",
        active_pointer_path=pointer,
        version_id="12B.3.0_v1",
        shard_size_rows=15,
    )
    assert pointer.is_file()
    before_pointer = pointer.read_text(encoding="utf-8")
    before_manifest_sha = sha256_file(Path(ok["processed_manifest_path"]))

    with pytest.raises(RuntimeError, match="Simulated preprocessing failure"):
        run_partitioned_preprocessing(
            split="all",
            task="mortality",
            data_source="synthetic",
            versioned_root=ver_root,
            artifacts_dir=art_root / "v2_fail",
            active_pointer_path=pointer,
            version_id="12B.3.0_v2_fail",
            _fail_before_commit=True,
        )

    # Prior version & pointer untouched; failed v2 dir and staging dirs absent
    assert pointer.read_text(encoding="utf-8") == before_pointer
    assert sha256_file(Path(ok["processed_manifest_path"])) == before_manifest_sha
    assert not (ver_root / "12B.3.0_v2_fail").exists()
    leftover_staging = [p for p in ver_root.glob(".staging_*")]
    assert leftover_staging == []
