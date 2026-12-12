"""Atomic sharded CSV.GZ / NPZ writers, SHA-256 verification, and safe path utilities."""

from __future__ import annotations

from collections.abc import Sequence
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any

import joblib
import numpy as np
import pandas as pd

SCHEMA_VERSION_LEGACY_5C = "5C.1.0"
SCHEMA_VERSION_PARTITIONED_12B3 = "12B.3.0"
SUPPORTED_STORAGE_FORMATS = ("csv", "csv_gz")


def compute_feature_schema_hash(feature_columns: Sequence[str]) -> str:
    """Compute canonical SHA-256 digest over ordered structured feature column names."""
    payload = "\n".join(str(c) for c in feature_columns).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 1_048_576) -> str:
    """Compute SHA-256 hex digest using bounded buffered reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def assert_safe_relative_path(base_dir: Path, rel_path: str | Path) -> Path:
    """Resolve a manifest-referenced relative path inside base_dir, rejecting path traversal."""
    raw = str(rel_path).replace("\\", "/").strip()
    if not raw:
        raise ValueError("Empty manifest relative path is forbidden.")
    posix = PurePosixPath(raw)
    if posix.is_absolute() or ".." in posix.parts:
        raise ValueError(f"Unsafe manifest path rejected (path traversal/absolute): {rel_path!r}")
    if ":" in raw:
        raise ValueError(f"Unsafe manifest path rejected (drive prefix): {rel_path!r}")

    resolved_base = base_dir.resolve()
    candidate = (resolved_base / Path(*posix.parts)).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError(
            f"Manifest path escapes feature store root ({resolved_base}): {rel_path!r}"
        ) from exc
    return candidate


def atomic_write_bytes(target: Path, data: bytes) -> Path:
    """Atomically write bytes to target via sibling .tmp file with flush + fsync + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp")
    try:
        with tmp_path.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(target: Path, payload: Any) -> Path:
    """Serialize JSON cleanly and write atomically."""
    encoded = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    return atomic_write_bytes(target, encoded)


def atomic_joblib_dump(obj: Any, target: Path) -> Path:
    """Atomically serialize joblib object via sibling .tmp file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp")
    try:
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_csv_gz(df: pd.DataFrame, target: Path) -> dict[str, Any]:
    """Atomically write a DataFrame to deterministic gzip CSV (mtime=0) and return metadata."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp")
    try:
        text_buf = io.StringIO()
        df.to_csv(text_buf, index=False, lineterminator="\n")
        csv_bytes = text_buf.getvalue().encode("utf-8")
        with tmp_path.open("wb") as raw_handle:
            with gzip.GzipFile(fileobj=raw_handle, mode="wb", compresslevel=6, mtime=0) as gz:
                gz.write(csv_bytes)
            raw_handle.flush()
            os.fsync(raw_handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return {
        "row_count": int(len(df)),
        "sha256": sha256_file(target),
        "bytes": int(target.stat().st_size),
    }


def atomic_write_npz(
    target: Path,
    *,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
) -> dict[str, Any]:
    """Atomically write tokenized note arrays to compressed .npz via sibling .tmp.npz."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.npz")
    try:
        np.savez_compressed(tmp_path, input_ids=input_ids, attention_mask=attention_mask)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return {
        "chunk_count": int(input_ids.shape[0]),
        "sha256": sha256_file(target),
        "bytes": int(target.stat().st_size),
    }


class ShardedCsvGzWriter:
    """Bounded-memory incremental writer producing part-00000.csv.gz, part-00001.csv.gz, ..."""

    def __init__(
        self,
        shard_dir: Path,
        *,
        relative_root: Path,
        columns: list[str],
        shard_size_rows: int = 10_000,
    ) -> None:
        if shard_size_rows <= 0:
            raise ValueError(f"shard_size_rows must be positive, got {shard_size_rows}.")
        self.shard_dir = Path(shard_dir)
        self.relative_root = Path(relative_root)
        self.columns = list(columns)
        self.shard_size_rows = int(shard_size_rows)
        self._buffer: list[pd.DataFrame] = []
        self._buffer_rows = 0
        self._part_idx = 0
        self.shards: list[dict[str, Any]] = []
        self.total_rows = 0
        self._finalized = False

    def write(self, df: pd.DataFrame) -> None:
        """Buffer a DataFrame chunk and flush full shards whenever shard_size_rows is reached."""
        if self._finalized:
            raise RuntimeError("Cannot write to finalized ShardedCsvGzWriter.")
        if df.empty:
            return
        if not self.columns:
            self.columns = list(df.columns)
        chunk = df[self.columns].reset_index(drop=True)
        self._buffer.append(chunk)
        self._buffer_rows += int(len(chunk))
        self.total_rows += int(len(chunk))

        if self._buffer_rows >= self.shard_size_rows:
            self._drain_full_shards()

    def _drain_full_shards(self) -> None:
        combined = (
            self._buffer[0]
            if len(self._buffer) == 1
            else pd.concat(self._buffer, ignore_index=True)
        )
        offset = 0
        n_rows = int(len(combined))
        while n_rows - offset >= self.shard_size_rows:
            part_df = combined.iloc[offset : offset + self.shard_size_rows].reset_index(drop=True)
            self._flush_one_shard(part_df)
            offset += self.shard_size_rows

        if offset < n_rows:
            rem = combined.iloc[offset:].reset_index(drop=True)
            self._buffer = [rem]
            self._buffer_rows = int(len(rem))
        else:
            self._buffer = []
            self._buffer_rows = 0

    def _flush_one_shard(self, part_df: pd.DataFrame) -> None:
        part_name = f"part-{self._part_idx:05d}.csv.gz"
        part_path = self.shard_dir / part_name
        meta = atomic_write_csv_gz(part_df, part_path)
        rel_path = part_path.resolve().relative_to(self.relative_root.resolve()).as_posix()
        self.shards.append(
            {
                "part": part_name,
                "relative_path": rel_path,
                "row_count": meta["row_count"],
                "sha256": meta["sha256"],
                "bytes": meta["bytes"],
            }
        )
        self._part_idx += 1

    def finalize(self) -> list[dict[str, Any]]:
        """Flush any remaining rows (or write an empty header-only part-00000.csv.gz) and return shards."""
        if self._finalized:
            return list(self.shards)
        if self._buffer:
            self._drain_full_shards()
        if self._buffer:
            rem = (
                self._buffer[0]
                if len(self._buffer) == 1
                else pd.concat(self._buffer, ignore_index=True)
            )
            self._flush_one_shard(rem.reset_index(drop=True))
            self._buffer = []
            self._buffer_rows = 0
        elif not self.shards:
            empty_df = pd.DataFrame(columns=self.columns)
            self._flush_one_shard(empty_df)
        self._finalized = True
        return list(self.shards)


class ShardedNoteChunkWriter:
    """Bounded-memory incremental writer keeping tokenized_part-NNNNN.npz aligned with note_chunks_part-NNNNN.csv.gz."""

    def __init__(
        self,
        notes_split_dir: Path,
        *,
        relative_root: Path,
        max_length: int = 512,
        max_chunks_per_shard: int = 5_000,
    ) -> None:
        if max_chunks_per_shard <= 0:
            raise ValueError(
                f"max_chunks_per_shard must be positive, got {max_chunks_per_shard}."
            )
        self.notes_split_dir = Path(notes_split_dir)
        self.relative_root = Path(relative_root)
        self.max_length = int(max_length)
        self.max_chunks_per_shard = int(max_chunks_per_shard)
        self._meta_cols = [
            "chunk_id",
            "note_id",
            "subject_id",
            "hadm_id",
            "split_group",
            "note_type",
            "charttime",
            "chunk_index",
            "chunk_count",
            "token_count",
            "truncation_applied",
        ]
        self._id_buf: list[np.ndarray] = []
        self._mask_buf: list[np.ndarray] = []
        self._meta_buf: list[dict[str, Any]] = []
        self._buf_count = 0
        self._part_idx = 0
        self.shard_pairs: list[dict[str, Any]] = []
        self.total_chunks = 0
        self._finalized = False

    def append_chunk(
        self,
        *,
        input_ids_row: list[int] | np.ndarray,
        attention_mask_row: list[int] | np.ndarray,
        metadata: dict[str, Any],
    ) -> None:
        """Append one tokenized chunk row and flush shard if max_chunks_per_shard is reached."""
        if self._finalized:
            raise RuntimeError("Cannot append to finalized ShardedNoteChunkWriter.")
        self._id_buf.append(np.asarray(input_ids_row, dtype=np.int64))
        self._mask_buf.append(np.asarray(attention_mask_row, dtype=np.int64))
        self._meta_buf.append(metadata)
        self._buf_count += 1
        self.total_chunks += 1
        if self._buf_count >= self.max_chunks_per_shard:
            self._flush_shard()

    def _flush_shard(self) -> None:
        if self._buf_count > 0:
            ids_arr = np.stack(self._id_buf, axis=0).astype(np.int64)
            mask_arr = np.stack(self._mask_buf, axis=0).astype(np.int64)
            meta_df = pd.DataFrame(self._meta_buf, columns=self._meta_cols)
        else:
            ids_arr = np.empty((0, self.max_length), dtype=np.int64)
            mask_arr = np.empty((0, self.max_length), dtype=np.int64)
            meta_df = pd.DataFrame(columns=self._meta_cols)

        npz_name = f"tokenized_part-{self._part_idx:05d}.npz"
        csv_name = f"note_chunks_part-{self._part_idx:05d}.csv.gz"
        npz_path = self.notes_split_dir / npz_name
        csv_path = self.notes_split_dir / csv_name

        npz_meta = atomic_write_npz(npz_path, input_ids=ids_arr, attention_mask=mask_arr)
        csv_meta = atomic_write_csv_gz(meta_df, csv_path)
        assert npz_meta["chunk_count"] == csv_meta["row_count"]

        rel_root = self.relative_root.resolve()
        self.shard_pairs.append(
            {
                "part_index": self._part_idx,
                "chunk_count": int(npz_meta["chunk_count"]),
                "npz_part": npz_name,
                "npz_relative_path": npz_path.resolve().relative_to(rel_root).as_posix(),
                "npz_sha256": npz_meta["sha256"],
                "chunks_part": csv_name,
                "chunks_relative_path": csv_path.resolve().relative_to(rel_root).as_posix(),
                "chunks_sha256": csv_meta["sha256"],
            }
        )
        self._id_buf.clear()
        self._mask_buf.clear()
        self._meta_buf.clear()
        self._buf_count = 0
        self._part_idx += 1

    def finalize(self) -> list[dict[str, Any]]:
        """Flush trailing note chunks (or an empty 0-chunk aligned shard) and return shard pairs."""
        if self._finalized:
            return list(self.shard_pairs)
        if self._buf_count > 0 or not self.shard_pairs:
            self._flush_shard()
        self._finalized = True
        return list(self.shard_pairs)
