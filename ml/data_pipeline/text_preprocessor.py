"""Conservative clinical note cleaning, Bio_ClinicalBERT 512-token chunking, and missing-note handling."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Protocol

import numpy as np
import pandas as pd

from .partitioning import (
    ShardedCsvGzWriter,
    ShardedNoteChunkWriter,
    atomic_write_json,
)
from .temporal_gatekeeper import GatekeptTaskData
from .transformation_logger import TransformationAuditLogger

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\w\s]")


class ClinicalTokenizerProtocol(Protocol):
    """Minimal tokenizer interface supporting Bio_ClinicalBERT or deterministic fallback."""

    backend_name: str
    cls_token_id: int
    sep_token_id: int
    pad_token_id: int

    def encode_tokens(self, text: str) -> list[int]:
        """Encode text into token IDs without special CLS/SEP tokens."""


class DeterministicClinicalTokenizer:
    """Offline deterministic WordPiece-style fallback tokenizer (no internet required)."""

    def __init__(self, vocab_size: int = 30522) -> None:
        self.backend_name = "deterministic_offline_fallback"
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.unk_token_id = 100
        self.cls_token_id = 101
        self.sep_token_id = 102

    def encode_tokens(self, text: str) -> list[int]:
        """Deterministically map clinical tokens to BERT-range IDs preserving all words."""
        if not text:
            return []
        ids: list[int] = []
        for tok in TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            val = int.from_bytes(digest, "big")
            token_id = 1000 + (val % (self.vocab_size - 1000))
            ids.append(token_id)
        return ids


class HuggingFaceClinicalTokenizerAdapter:
    """Wrapper around locally cached Hugging Face Bio_ClinicalBERT tokenizer."""

    def __init__(self, hf_tokenizer: Any) -> None:
        self._tok = hf_tokenizer
        self.backend_name = "huggingface_bio_clinicalbert"
        self.pad_token_id = int(hf_tokenizer.pad_token_id or 0)
        self.cls_token_id = int(hf_tokenizer.cls_token_id or 101)
        self.sep_token_id = int(hf_tokenizer.sep_token_id or 102)

    def encode_tokens(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False))


def load_clinical_tokenizer(
    model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
    force_fallback: bool = False,
) -> ClinicalTokenizerProtocol:
    """Load Bio_ClinicalBERT tokenizer if cached locally, else use offline deterministic fallback."""
    if not force_fallback:
        try:
            from transformers import AutoTokenizer

            hf_tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            return HuggingFaceClinicalTokenizerAdapter(hf_tok)
        except Exception:
            pass
    return DeterministicClinicalTokenizer()


def clean_clinical_note(text: str | None) -> str:
    """Conservatively clean clinical text while preserving negation, temporality, and numbers."""
    if text is None:
        return ""
    cleaned = CONTROL_CHARS_RE.sub(" ", str(text))
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


@dataclass
class TokenizedNotesResult:
    """Container for split-separated 512-token clinical note chunks and admission summaries."""

    task_name: str
    tokenizer_backend: str
    max_length: int
    chunk_stride: int
    cleaned_notes: pd.DataFrame
    admission_note_summary: pd.DataFrame
    chunks_metadata: pd.DataFrame
    input_ids: np.ndarray
    attention_mask: np.ndarray
    stats: dict[str, Any]


def preprocess_clinical_notes(
    task_data: GatekeptTaskData,
    notes_cfg: dict[str, Any],
    tokenizer: ClinicalTokenizerProtocol | None = None,
    audit_logger: TransformationAuditLogger | None = None,
) -> TokenizedNotesResult:
    """Clean, deduplicate, and chunk eligible pre-index clinical notes into <=512 token windows."""
    max_length = int(notes_cfg.get("max_length", 512))
    chunk_stride = int(notes_cfg.get("chunk_stride", 64))
    deduplicate = bool(notes_cfg.get("deduplicate_notes", True))
    model_name = str(notes_cfg.get("tokenizer_name", "emilyalsentzer/Bio_ClinicalBERT"))

    active_tokenizer = tokenizer if tokenizer is not None else load_clinical_tokenizer(model_name)

    admissions_base = task_data.features_admissions[
        ["subject_id", "hadm_id", "split_group", "index_time"]
    ].copy()
    raw_notes = task_data.clinical_notes.copy()

    empty_dropped = 0
    duplicates_dropped = 0

    if raw_notes.empty:
        cleaned_notes = pd.DataFrame(
            columns=[
                "note_id",
                "subject_id",
                "hadm_id",
                "split_group",
                "note_type",
                "charttime",
                "cleaned_text",
                "is_discharge_summary",
            ]
        )
    else:
        raw_notes["cleaned_text"] = raw_notes["text"].map(clean_clinical_note)
        non_empty_mask = raw_notes["cleaned_text"] != ""
        empty_dropped = int((~non_empty_mask).sum())
        cleaned_notes = raw_notes.loc[non_empty_mask].copy()

        if deduplicate and not cleaned_notes.empty:
            before_dedup = len(cleaned_notes)
            cleaned_notes = cleaned_notes.drop_duplicates(
                subset=["hadm_id", "charttime", "cleaned_text"], keep="first"
            ).copy()
            duplicates_dropped = int(before_dedup - len(cleaned_notes))

        cleaned_notes = cleaned_notes[
            [
                "note_id",
                "subject_id",
                "hadm_id",
                "split_group",
                "note_type",
                "charttime",
                "cleaned_text",
                "is_discharge_summary",
            ]
        ].reset_index(drop=True)

    # Admission-level missing-note summary across every eligible admission
    if cleaned_notes.empty:
        adm_summary = admissions_base.copy()
        adm_summary["note_count"] = 0
        adm_summary["clinical_note_missing"] = 1
    else:
        counts = cleaned_notes.groupby("hadm_id")["note_id"].count().rename("note_count")
        adm_summary = admissions_base.merge(counts, on="hadm_id", how="left")
        adm_summary["note_count"] = adm_summary["note_count"].fillna(0).astype(int)
        adm_summary["clinical_note_missing"] = (adm_summary["note_count"] == 0).astype(int)

    if audit_logger is not None:
        for row in adm_summary[adm_summary["clinical_note_missing"] == 1].itertuples(index=False):
            audit_logger.log(
                transformation_name="clinical_note_missingness",
                input_source=f"{task_data.task_name}:clinical_notes",
                record_id=f"hadm_id={row.hadm_id}",
                original_value="0_eligible_notes",
                transformed_value="clinical_note_missing=1",
                missingness_status="missing",
                mapping_status="missing_note_handled",
            )

    # Chunk & pad to max_length (512 tokens)
    body_max = max(1, max_length - 2)
    step = max(1, body_max - min(chunk_stride, body_max - 1))

    chunk_meta_rows: list[dict[str, Any]] = []
    input_id_rows: list[list[int]] = []
    attention_mask_rows: list[list[int]] = []
    truncated_or_chunked_notes = 0

    for row in cleaned_notes.itertuples(index=False):
        body_ids = active_tokenizer.encode_tokens(row.cleaned_text)
        if not body_ids:
            continue

        windows: list[list[int]] = []
        if len(body_ids) <= body_max:
            windows.append(body_ids)
            truncation_applied = False
        else:
            truncation_applied = True
            truncated_or_chunked_notes += 1
            start = 0
            while start < len(body_ids):
                windows.append(body_ids[start : start + body_max])
                if start + body_max >= len(body_ids):
                    break
                start += step

        total_chunks = len(windows)
        for chunk_idx, win in enumerate(windows):
            seq = [active_tokenizer.cls_token_id, *win, active_tokenizer.sep_token_id]
            pad_len = max_length - len(seq)
            attn = [1] * len(seq) + [0] * pad_len
            padded = seq + [active_tokenizer.pad_token_id] * pad_len

            input_id_rows.append(padded)
            attention_mask_rows.append(attn)
            chunk_meta_rows.append(
                {
                    "chunk_id": f"{row.note_id}_chunk_{chunk_idx}",
                    "note_id": row.note_id,
                    "subject_id": int(row.subject_id),
                    "hadm_id": int(row.hadm_id),
                    "split_group": row.split_group,
                    "note_type": row.note_type,
                    "charttime": row.charttime,
                    "chunk_index": chunk_idx,
                    "chunk_count": total_chunks,
                    "token_count": len(seq),
                    "truncation_applied": truncation_applied,
                }
            )

        if audit_logger is not None:
            audit_logger.log(
                transformation_name="clinical_note_tokenization",
                input_source=f"{task_data.task_name}:clinical_notes",
                record_id=f"hadm_id={row.hadm_id}|note_id={row.note_id}",
                original_value=f"chars={len(row.cleaned_text)}",
                transformed_value=f"chunks={total_chunks}|max_len={max_length}",
                missingness_status="present",
                mapping_status="chunked" if truncation_applied else "single_chunk",
            )

    if input_id_rows:
        input_ids_arr = np.asarray(input_id_rows, dtype=np.int64)
        attention_mask_arr = np.asarray(attention_mask_rows, dtype=np.int64)
        chunks_meta_df = pd.DataFrame(chunk_meta_rows)
    else:
        input_ids_arr = np.empty((0, max_length), dtype=np.int64)
        attention_mask_arr = np.empty((0, max_length), dtype=np.int64)
        chunks_meta_df = pd.DataFrame(
            columns=[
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
        )

    stats = {
        "task_name": task_data.task_name,
        "tokenizer_name": model_name,
        "tokenizer_backend": active_tokenizer.backend_name,
        "max_length": max_length,
        "chunk_stride": chunk_stride,
        "eligible_notes_input": int(len(raw_notes)),
        "empty_notes_dropped": empty_dropped,
        "duplicate_notes_dropped": duplicates_dropped,
        "cleaned_notes_retained": int(len(cleaned_notes)),
        "admissions_with_missing_notes": int((adm_summary["clinical_note_missing"] == 1).sum()),
        "total_chunks_generated": int(len(chunks_meta_df)),
        "multi_chunk_notes_count": truncated_or_chunked_notes,
    }

    return TokenizedNotesResult(
        task_name=task_data.task_name,
        tokenizer_backend=active_tokenizer.backend_name,
        max_length=max_length,
        chunk_stride=chunk_stride,
        cleaned_notes=cleaned_notes,
        admission_note_summary=adm_summary,
        chunks_metadata=chunks_meta_df,
        input_ids=input_ids_arr,
        attention_mask=attention_mask_arr,
        stats=stats,
    )


def save_tokenized_notes_artifacts(
    result: TokenizedNotesResult,
    processed_dir: Path,
    artifacts_dir: Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, Any]:
    """Save split-separated tokenized note NPZs, chunk metadata, and summary JSON."""
    saved: dict[str, Any] = {"splits": {}}
    notes_proc_dir = processed_dir / result.task_name / "notes"
    notes_proc_dir.mkdir(parents=True, exist_ok=True)

    for split_name in splits:
        if result.chunks_metadata.empty:
            mask = np.zeros((0,), dtype=bool)
        else:
            mask = (result.chunks_metadata["split_group"] == split_name).to_numpy(dtype=bool)

        split_ids = result.input_ids[mask] if len(mask) else result.input_ids
        split_attn = result.attention_mask[mask] if len(mask) else result.attention_mask
        split_meta = (
            result.chunks_metadata.loc[mask].reset_index(drop=True)
            if len(mask)
            else result.chunks_metadata.copy()
        )
        split_adm_summary = result.admission_note_summary[
            result.admission_note_summary["split_group"] == split_name
        ].reset_index(drop=True)

        npz_path = notes_proc_dir / f"tokenized_notes_{split_name}.npz"
        meta_csv_path = notes_proc_dir / f"note_chunks_{split_name}.csv"
        adm_csv_path = notes_proc_dir / f"admission_note_summary_{split_name}.csv"

        np.savez_compressed(npz_path, input_ids=split_ids, attention_mask=split_attn)
        split_meta.to_csv(meta_csv_path, index=False)
        split_adm_summary.to_csv(adm_csv_path, index=False)

        saved["splits"][split_name] = {
            "npz": str(npz_path),
            "chunks_csv": str(meta_csv_path),
            "admission_summary_csv": str(adm_csv_path),
            "chunk_count": int(len(split_meta)),
        }

    meta_dir = artifacts_dir / result.task_name
    meta_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = meta_dir / "notes_preprocessing_metadata.json"
    atomic_write_json(summary_json_path, result.stats)
    saved["metadata_json"] = str(summary_json_path)
    return saved


def stream_preprocess_clinical_notes_sharded(
    *,
    task_name: str,
    admissions_base: pd.DataFrame,
    note_chunks_iter: Any,
    notes_cfg: dict[str, Any],
    processed_dir: Path,
    artifacts_dir: Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
    max_chunks_per_shard: int = 5_000,
    shard_size_rows: int = 10_000,
    tokenizer: ClinicalTokenizerProtocol | None = None,
    audit_logger: TransformationAuditLogger | None = None,
) -> dict[str, Any]:
    """Stream clinical notes chunk-by-chunk, enforce strict < index_time, and flush sharded NPZ/CSV.GZ."""
    max_length = int(notes_cfg.get("max_length", 512))
    chunk_stride = int(notes_cfg.get("chunk_stride", 64))
    deduplicate = bool(notes_cfg.get("deduplicate_notes", True))
    model_name = str(notes_cfg.get("tokenizer_name", "emilyalsentzer/Bio_ClinicalBERT"))
    active_tokenizer = tokenizer if tokenizer is not None else load_clinical_tokenizer(model_name)

    body_max = max(1, max_length - 2)
    step = max(1, body_max - min(chunk_stride, body_max - 1))

    adm_index_lookup: dict[int, tuple[pd.Timestamp, str]] = {}
    for row in admissions_base.itertuples(index=False):
        adm_index_lookup[int(row.hadm_id)] = (
            pd.to_datetime(row.index_time, utc=True),
            str(row.split_group),
        )

    notes_root = processed_dir / task_name / "notes"
    writers: dict[str, ShardedNoteChunkWriter] = {
        sp: ShardedNoteChunkWriter(
            notes_root / sp,
            relative_root=processed_dir,
            max_length=max_length,
            max_chunks_per_shard=max_chunks_per_shard,
        )
        for sp in splits
    }

    seen_dedup_keys: set[tuple[int, int, bytes]] = set()
    note_count_by_hadm: dict[int, int] = {}

    eligible_input = 0
    empty_dropped = 0
    duplicates_dropped = 0
    cleaned_retained = 0
    truncated_or_chunked_notes = 0
    blocked_discharge_summaries = 0
    cohort_dropped = 0
    missing_ts_dropped = 0
    post_or_at_dropped = 0

    for raw_chunk in note_chunks_iter:
        if raw_chunk.empty:
            continue
        valid_hadm_mask = raw_chunk["hadm_id"].notna() & raw_chunk["hadm_id"].isin(adm_index_lookup)
        cohort_dropped += int((~valid_hadm_mask).sum())
        scoped = raw_chunk.loc[valid_hadm_mask].copy()
        if scoped.empty:
            continue

        disch_mask = scoped["is_discharge_summary"].astype(bool)
        blocked_discharge_summaries += int(disch_mask.sum())
        scoped = scoped.loc[~disch_mask].copy()
        if scoped.empty:
            continue

        chart_ts = pd.to_datetime(scoped["charttime"], utc=True, errors="coerce")
        missing_ts_mask = chart_ts.isna()
        missing_ts_dropped += int(missing_ts_mask.sum())
        scoped = scoped.loc[~missing_ts_mask].copy()
        if scoped.empty:
            continue

        idx_series = scoped["hadm_id"].astype(int).map(lambda h: adm_index_lookup[int(h)][0])
        pre_mask = chart_ts.loc[scoped.index] < idx_series
        post_or_at_dropped += int((~pre_mask).sum())
        pre_notes = scoped.loc[pre_mask].copy()
        if pre_notes.empty:
            continue

        eligible_input += int(len(pre_notes))
        for row in pre_notes.itertuples(index=False):
            cleaned_text = clean_clinical_note(row.text)
            if not cleaned_text:
                empty_dropped += 1
                continue

            hid = int(row.hadm_id)
            ts_val = pd.to_datetime(row.charttime, utc=True)
            ts_ns = int(ts_val.value)
            if deduplicate:
                text_digest = hashlib.blake2b(cleaned_text.encode("utf-8"), digest_size=16).digest()
                dkey = (hid, ts_ns, text_digest)
                if dkey in seen_dedup_keys:
                    duplicates_dropped += 1
                    continue
                seen_dedup_keys.add(dkey)

            cleaned_retained += 1
            note_count_by_hadm[hid] = note_count_by_hadm.get(hid, 0) + 1
            split_group = adm_index_lookup[hid][1]

            body_ids = active_tokenizer.encode_tokens(cleaned_text)
            if not body_ids:
                continue

            windows: list[list[int]] = []
            if len(body_ids) <= body_max:
                windows.append(body_ids)
                truncation_applied = False
            else:
                truncation_applied = True
                truncated_or_chunked_notes += 1
                start = 0
                while start < len(body_ids):
                    windows.append(body_ids[start : start + body_max])
                    if start + body_max >= len(body_ids):
                        break
                    start += step

            if split_group in writers:
                total_chunks = len(windows)
                for chunk_idx, win in enumerate(windows):
                    seq = [active_tokenizer.cls_token_id, *win, active_tokenizer.sep_token_id]
                    pad_len = max_length - len(seq)
                    attn = [1] * len(seq) + [0] * pad_len
                    padded = seq + [active_tokenizer.pad_token_id] * pad_len
                    writers[split_group].append_chunk(
                        input_ids_row=padded,
                        attention_mask_row=attn,
                        metadata={
                            "chunk_id": f"{row.note_id}_chunk_{chunk_idx}",
                            "note_id": row.note_id,
                            "subject_id": int(row.subject_id),
                            "hadm_id": hid,
                            "split_group": split_group,
                            "note_type": row.note_type,
                            "charttime": row.charttime,
                            "chunk_index": chunk_idx,
                            "chunk_count": total_chunks,
                            "token_count": len(seq),
                            "truncation_applied": truncation_applied,
                        },
                    )

            if audit_logger is not None:
                audit_logger.log(
                    transformation_name="clinical_note_tokenization",
                    input_source=f"{task_name}:clinical_notes",
                    record_id=f"hadm_id={hid}|note_id={row.note_id}",
                    original_value=f"chars={len(cleaned_text)}",
                    transformed_value=f"chunks={len(windows)}|max_len={max_length}",
                    missingness_status="present",
                    mapping_status="chunked" if truncation_applied else "single_chunk",
                )

    adm_summary = admissions_base[["subject_id", "hadm_id", "split_group", "index_time"]].copy()
    adm_summary["note_count"] = (
        adm_summary["hadm_id"].astype(int).map(note_count_by_hadm).fillna(0).astype(int)
    )
    adm_summary["clinical_note_missing"] = (adm_summary["note_count"] == 0).astype(int)

    if audit_logger is not None:
        for row in adm_summary[adm_summary["clinical_note_missing"] == 1].itertuples(index=False):
            audit_logger.log(
                transformation_name="clinical_note_missingness",
                input_source=f"{task_name}:clinical_notes",
                record_id=f"hadm_id={row.hadm_id}",
                original_value="0_eligible_notes",
                transformed_value="clinical_note_missing=1",
                missingness_status="missing",
                mapping_status="missing_note_handled",
            )

    split_meta_out: dict[str, Any] = {}
    total_chunks_generated = 0
    for sp in splits:
        shard_pairs = writers[sp].finalize()
        sp_chunks = writers[sp].total_chunks
        total_chunks_generated += sp_chunks

        sp_adm = adm_summary[adm_summary["split_group"] == sp].reset_index(drop=True)
        adm_writer = ShardedCsvGzWriter(
            notes_root / sp / "admission_summary",
            relative_root=processed_dir,
            columns=list(sp_adm.columns),
            shard_size_rows=shard_size_rows,
        )
        adm_writer.write(sp_adm)
        adm_shards = adm_writer.finalize()

        split_meta_out[sp] = {
            "total_chunks": int(sp_chunks),
            "shard_count": int(len(shard_pairs)),
            "shard_pairs": shard_pairs,
            "admission_count": int(len(sp_adm)),
            "admission_summary_shards": adm_shards,
        }

    stats = {
        "task_name": task_name,
        "tokenizer_name": model_name,
        "tokenizer_backend": active_tokenizer.backend_name,
        "max_length": max_length,
        "chunk_stride": chunk_stride,
        "eligible_notes_input": int(eligible_input),
        "empty_notes_dropped": int(empty_dropped),
        "duplicate_notes_dropped": int(duplicates_dropped),
        "cleaned_notes_retained": int(cleaned_retained),
        "admissions_with_missing_notes": int((adm_summary["clinical_note_missing"] == 1).sum()),
        "total_chunks_generated": int(total_chunks_generated),
        "multi_chunk_notes_count": int(truncated_or_chunked_notes),
    }

    meta_dir = artifacts_dir / task_name
    meta_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = meta_dir / "notes_preprocessing_metadata.json"
    atomic_write_json(summary_json_path, stats)

    return {
        "splits": split_meta_out,
        "metadata_json": str(summary_json_path),
        "tokenizer_backend": active_tokenizer.backend_name,
        "max_length": max_length,
        "stats": stats,
        "note_count_by_hadm": note_count_by_hadm,
        "gatekeeper_audit": {
            "accepted_rows": int(eligible_input),
            "blocked_discharge_summaries": int(blocked_discharge_summaries),
            "cohort_dropped": int(cohort_dropped),
            "missing_timestamp_exclusions": int(missing_ts_dropped),
            "rejected_post_or_at_index_rows": int(post_or_at_dropped),
        },
    }
