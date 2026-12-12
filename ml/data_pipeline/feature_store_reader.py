"""Unified backward-compatible reader & validator for 5C.1.0 and 12B.3.0 feature stores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .partitioning import (
    SCHEMA_VERSION_LEGACY_5C,
    SCHEMA_VERSION_PARTITIONED_12B3,
    assert_safe_relative_path,
    compute_feature_schema_hash,
    sha256_file,
)


def resolve_manifest_version(manifest: dict[str, Any]) -> str:
    """Resolve and validate feature store manifest schema version."""
    raw_ver = manifest.get("manifest_version")
    if raw_ver == SCHEMA_VERSION_PARTITIONED_12B3:
        return SCHEMA_VERSION_PARTITIONED_12B3
    if raw_ver is None:
        if manifest.get("partitioned") is True or manifest.get("storage_format") == "csv_gz":
            raise ValueError(
                "Partitioned csv_gz manifest missing required 'manifest_version' == '12B.3.0'."
            )
        return SCHEMA_VERSION_LEGACY_5C
    if raw_ver == SCHEMA_VERSION_LEGACY_5C:
        return SCHEMA_VERSION_LEGACY_5C
    raise ValueError(f"Unsupported feature store manifest_version: {raw_ver!r}")


def resolve_active_feature_store(
    processed_dir_or_pointer: Path,
    artifacts_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Resolve active processed_dir and artifacts_dir from either a pointer JSON or direct dirs."""
    p = Path(processed_dir_or_pointer)
    pointer_file = p if p.name == "active_version.json" and p.is_file() else p / "active_version.json"
    if pointer_file.is_file():
        ptr = json.loads(pointer_file.read_text(encoding="utf-8"))
        proc = Path(ptr["processed_dir"])
        art = Path(ptr["artifacts_dir"]) if artifacts_dir is None else Path(artifacts_dir)
        return proc, art
    if artifacts_dir is None:
        raise ValueError(
            f"artifacts_dir is required when {processed_dir_or_pointer} has no active_version.json pointer."
        )
    return p, Path(artifacts_dir)


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load feature_store_manifest.json and verify supported schema version."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Feature store manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    resolve_manifest_version(manifest)
    return manifest


def validate_source_isolation(
    manifest: dict[str, Any],
    *,
    expected_source: str | None = None,
    expected_synthetic: bool | None = None,
) -> None:
    """Ensure manifest dataset source and synthetic flag are never mixed silently."""
    src = str(manifest.get("data_source", "")).strip().lower()
    is_synth = bool(manifest.get("is_synthetic", False))
    if src == "synthetic" and not is_synth:
        raise ValueError("Source isolation violation: data_source='synthetic' with is_synthetic=False.")
    if src == "mimic_iv" and is_synth:
        raise ValueError("Source isolation violation: data_source='mimic_iv' with is_synthetic=True.")
    if expected_source is not None and src != expected_source.strip().lower():
        raise ValueError(
            f"Dataset source mismatch: expected {expected_source!r}, found {src!r}."
        )
    if expected_synthetic is not None and is_synth != bool(expected_synthetic):
        raise ValueError(
            f"Synthetic provenance mismatch: expected is_synthetic={expected_synthetic}, found {is_synth}."
        )


def _read_verified_csv_shards(
    processed_dir: Path,
    shards: list[dict[str, Any]],
    *,
    verify_checksums: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Read and SHA-256 verify csv.gz shards under processed_dir safely."""
    frames: list[pd.DataFrame] = []
    verified_entries: list[dict[str, Any]] = []

    for shard in shards:
        rel_path = shard.get("relative_path")
        if not rel_path:
            raise ValueError(f"Shard metadata missing 'relative_path': {shard}")
        shard_path = assert_safe_relative_path(processed_dir, rel_path)
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing feature store shard: {shard_path}")

        actual_sha = sha256_file(shard_path)
        expected_sha = shard.get("sha256")
        if verify_checksums and expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 checksum mismatch for shard {rel_path}: "
                f"expected {expected_sha}, got {actual_sha}."
            )

        df = pd.read_csv(shard_path, compression="gzip")
        expected_rows = shard.get("row_count")
        if expected_rows is not None and int(len(df)) != int(expected_rows):
            raise ValueError(
                f"Shard row count mismatch for {rel_path}: "
                f"expected {expected_rows}, got {len(df)}."
            )
        frames.append(df)
        verified_entries.append(
            {
                "path": str(shard_path),
                "relative_path": str(rel_path),
                "sha256": actual_sha,
                "row_count": int(len(df)),
                "col_count": int(len(df.columns)),
            }
        )

    if not frames:
        return pd.DataFrame(), verified_entries
    combined = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    return combined.reset_index(drop=True), verified_entries


def read_structured_split(
    *,
    processed_dir: Path,
    manifest: dict[str, Any],
    endpoint: str,
    split: str,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    """Read structured features and labels for one endpoint/split (5C.1.0 or 12B.3.0)."""
    version = resolve_manifest_version(manifest)
    task_man = manifest.get("tasks", {}).get(endpoint)
    if not task_man:
        raise KeyError(f"Endpoint {endpoint!r} missing from feature_store_manifest.")
    split_man = task_man.get("structured_splits", {}).get(split)
    if not split_man:
        raise KeyError(f"Split {split!r} missing for {endpoint!r} in manifest.")

    if version == SCHEMA_VERSION_PARTITIONED_12B3:
        feat_df, feat_entries = _read_verified_csv_shards(
            processed_dir,
            list(split_man.get("shards", [])),
            verify_checksums=verify_checksums,
        )
        lbl_df, lbl_entries = _read_verified_csv_shards(
            processed_dir,
            list(split_man.get("label_shards", [])),
            verify_checksums=verify_checksums,
        )
        expected_schema_hash = task_man.get("schema_hash")
        expected_feature_cols = task_man.get("feature_columns")
        if expected_feature_cols and expected_schema_hash:
            if compute_feature_schema_hash(expected_feature_cols) != expected_schema_hash:
                raise ValueError(
                    f"Manifest schema_hash mismatch for {endpoint}/{split}."
                )
    else:
        ep_proc = processed_dir / endpoint
        feat_path = ep_proc / f"features_{split}.csv"
        lbl_path = ep_proc / f"labels_{split}.csv"
        for p in (feat_path, lbl_path):
            if not p.is_file():
                raise FileNotFoundError(f"Missing legacy {endpoint}/{split} file: {p}")
        feat_df = pd.read_csv(feat_path)
        lbl_df = pd.read_csv(lbl_path)
        feat_entries = [
            {
                "path": str(feat_path),
                "sha256": sha256_file(feat_path),
                "row_count": int(len(feat_df)),
                "col_count": int(len(feat_df.columns)),
            }
        ]
        lbl_entries = [
            {
                "path": str(lbl_path),
                "sha256": sha256_file(lbl_path),
                "row_count": int(len(lbl_df)),
                "col_count": int(len(lbl_df.columns)),
            }
        ]

    expected_rows = split_man.get("row_count")
    if expected_rows is not None and int(len(feat_df)) != int(expected_rows):
        raise ValueError(
            f"Total row count mismatch for {endpoint}/{split}: "
            f"manifest={expected_rows} vs actual={len(feat_df)}."
        )
    if len(feat_df) != len(lbl_df):
        raise ValueError(
            f"Row count mismatch for {endpoint}/{split}: "
            f"features={len(feat_df)} vs labels={len(lbl_df)}."
        )
    if not feat_df.empty and not feat_df["hadm_id"].equals(lbl_df["hadm_id"]):
        raise ValueError(f"hadm_id alignment mismatch for {endpoint}/{split}.")

    return {
        "features": feat_df,
        "labels": lbl_df,
        "feature_entries": feat_entries,
        "label_entries": lbl_entries,
        "manifest_version": version,
    }


def read_notes_split(
    *,
    processed_dir: Path,
    manifest: dict[str, Any],
    endpoint: str,
    split: str,
    load_tensors: bool = True,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    """Read admission note summary and (optionally) tokenized note NPZ/CSV pairs (5C.1.0 or 12B.3.0)."""
    version = resolve_manifest_version(manifest)
    task_man = manifest.get("tasks", {}).get(endpoint, {})
    notes_splits = task_man.get("notes", {}).get("artifacts", {}).get("splits", {})
    split_notes = notes_splits.get(split, {})

    if version == SCHEMA_VERSION_PARTITIONED_12B3:
        adm_df, adm_entries = _read_verified_csv_shards(
            processed_dir,
            list(split_notes.get("admission_summary_shards", [])),
            verify_checksums=verify_checksums,
        )
        chunks_frames: list[pd.DataFrame] = []
        id_parts: list[np.ndarray] = []
        mask_parts: list[np.ndarray] = []
        npz_entries: list[dict[str, Any]] = []
        chunk_entries: list[dict[str, Any]] = []

        for pair in split_notes.get("shard_pairs", []):
            npz_rel = pair["npz_relative_path"]
            csv_rel = pair["chunks_relative_path"]
            npz_path = assert_safe_relative_path(processed_dir, npz_rel)
            csv_path = assert_safe_relative_path(processed_dir, csv_rel)
            if not npz_path.is_file() or not csv_path.is_file():
                raise FileNotFoundError(f"Missing note shard pair: {npz_path} / {csv_path}")

            npz_sha = sha256_file(npz_path)
            csv_sha = sha256_file(csv_path)
            if verify_checksums:
                if pair.get("npz_sha256") and npz_sha != pair["npz_sha256"]:
                    raise ValueError(f"SHA-256 mismatch for {npz_rel}.")
                if pair.get("chunks_sha256") and csv_sha != pair["chunks_sha256"]:
                    raise ValueError(f"SHA-256 mismatch for {csv_rel}.")

            cdf = pd.read_csv(csv_path, compression="gzip")
            expected_chunks = int(pair["chunk_count"])
            if len(cdf) != expected_chunks:
                raise ValueError(f"Chunk CSV count mismatch in {csv_rel}: {len(cdf)} vs {expected_chunks}.")

            if load_tensors:
                with np.load(npz_path) as zf:
                    if "input_ids" not in zf or "attention_mask" not in zf:
                        raise ValueError(f"Missing arrays in {npz_path}.")
                    ids = zf["input_ids"]
                    attn = zf["attention_mask"]
                if ids.shape != attn.shape or ids.shape[1] != 512 or ids.shape[0] != expected_chunks:
                    raise ValueError(
                        f"Tensor/chunk misalignment in {npz_rel}: shape={ids.shape} vs chunks={expected_chunks}."
                    )
                id_parts.append(ids)
                mask_parts.append(attn)

            chunks_frames.append(cdf)
            npz_entries.append(
                {
                    "path": str(npz_path),
                    "relative_path": npz_rel,
                    "sha256": npz_sha,
                    "row_count": expected_chunks,
                    "col_count": 512,
                }
            )
            chunk_entries.append(
                {
                    "path": str(csv_path),
                    "relative_path": csv_rel,
                    "sha256": csv_sha,
                    "row_count": int(len(cdf)),
                    "col_count": int(len(cdf.columns)),
                }
            )

        chunks_df = (
            chunks_frames[0]
            if len(chunks_frames) == 1
            else (pd.concat(chunks_frames, ignore_index=True) if chunks_frames else pd.DataFrame())
        )
        input_ids = np.concatenate(id_parts, axis=0) if id_parts else np.empty((0, 512), dtype=np.int64)
        attention_mask = (
            np.concatenate(mask_parts, axis=0) if mask_parts else np.empty((0, 512), dtype=np.int64)
        )
        return {
            "admission_note_summary": adm_df,
            "chunks_metadata": chunks_df,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "npz_entries": npz_entries,
            "chunk_entries": chunk_entries,
            "adm_entries": adm_entries,
        }

    notes_dir = processed_dir / endpoint / "notes"
    npz_path = notes_dir / f"tokenized_notes_{split}.npz"
    chunks_path = notes_dir / f"note_chunks_{split}.csv"
    adm_path = notes_dir / f"admission_note_summary_{split}.csv"
    for p in (npz_path, chunks_path, adm_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing legacy note file: {p}")

    adm_df = pd.read_csv(adm_path)
    chunks_df = pd.read_csv(chunks_path)
    input_ids = np.empty((0, 512), dtype=np.int64)
    attention_mask = np.empty((0, 512), dtype=np.int64)
    if load_tensors:
        with np.load(npz_path) as zf:
            if "input_ids" not in zf or "attention_mask" not in zf:
                raise ValueError(f"Missing arrays in {npz_path}.")
            input_ids = zf["input_ids"]
            attention_mask = zf["attention_mask"]
        if input_ids.shape != attention_mask.shape or input_ids.shape[1] != 512:
            raise ValueError(f"Unexpected tokenized note shape {input_ids.shape} in {npz_path}.")
        if input_ids.shape[0] != len(chunks_df):
            raise ValueError(
                f"Chunk count mismatch in {endpoint}/{split}: npz={input_ids.shape[0]} vs csv={len(chunks_df)}."
            )
    return {
        "admission_note_summary": adm_df,
        "chunks_metadata": chunks_df,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "npz_entries": [
            {
                "path": str(npz_path),
                "sha256": sha256_file(npz_path),
                "row_count": int(len(chunks_df)),
                "col_count": 512,
            }
        ],
        "chunk_entries": [
            {
                "path": str(chunks_path),
                "sha256": sha256_file(chunks_path),
                "row_count": int(len(chunks_df)),
                "col_count": int(len(chunks_df.columns)),
            }
        ],
        "adm_entries": [
            {
                "path": str(adm_path),
                "sha256": sha256_file(adm_path),
                "row_count": int(len(adm_df)),
                "col_count": int(len(adm_df.columns)),
            }
        ],
    }


def read_medications_split(
    *,
    processed_dir: Path,
    manifest: dict[str, Any],
    endpoint: str,
    split: str,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    """Read normalized medications for one endpoint/split (5C.1.0 or 12B.3.0)."""
    version = resolve_manifest_version(manifest)
    if version == SCHEMA_VERSION_PARTITIONED_12B3:
        shards = (
            manifest.get("tasks", {})
            .get(endpoint, {})
            .get("medications", {})
            .get("artifacts", {})
            .get("splits", {})
            .get(split, {})
            .get("shards", [])
        )
        med_df, entries = _read_verified_csv_shards(
            processed_dir, list(shards), verify_checksums=verify_checksums
        )
    else:
        med_path = processed_dir / endpoint / "medications" / f"medications_normalized_{split}.csv"
        if not med_path.is_file():
            raise FileNotFoundError(f"Missing legacy medication file: {med_path}")
        med_df = pd.read_csv(med_path)
        entries = [
            {
                "path": str(med_path),
                "sha256": sha256_file(med_path),
                "row_count": int(len(med_df)),
                "col_count": int(len(med_df.columns)),
            }
        ]

    if not med_df.empty and not set(med_df["mapping_status"]).issubset(
        {"mapped", "unmapped", "ambiguous"}
    ):
        raise ValueError(f"Invalid mapping_status values in {endpoint}/{split} medications.")
    return {"medications": med_df, "entries": entries}
