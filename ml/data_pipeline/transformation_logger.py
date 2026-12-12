"""Structured JSONL transformation audit logger for Phase 5C & 12B preprocessing."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, TextIO

import yaml

from .item_mapping import DEFAULT_CLINICAL_MAPPINGS_PATH, load_clinical_mappings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREPROCESSING_CONFIG_PATH = (
    PROJECT_ROOT / "ml" / "config" / "preprocessing_config.yaml"
)

_MAX_SAFE_TEXT_LEN = 256


def load_preprocessing_config(
    config_path: Path = DEFAULT_PREPROCESSING_CONFIG_PATH,
) -> dict[str, Any]:
    """Load Phase 5C/12B preprocessing YAML config and hydrate centralized item mappings."""
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    if isinstance(cfg, dict):
        structured = cfg.setdefault("structured", {})
        if isinstance(structured, dict) and "measurements" not in structured:
            rel_mappings = cfg.get("paths", {}).get("clinical_mappings_path")
            mappings_path = (
                PROJECT_ROOT / rel_mappings if rel_mappings else DEFAULT_CLINICAL_MAPPINGS_PATH
            )
            if mappings_path.is_file():
                loaded_map = load_clinical_mappings(mappings_path)
                structured["measurements"] = loaded_map["measurements"]
    return cfg


def _json_safe(value: Any) -> Any:
    """Convert numpy/pandas scalars safely into JSON-serializable primitives."""
    if value is None:
        return None
    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, str) and (len(value) > _MAX_SAFE_TEXT_LEN or "\n" in value or "\r" in value):
        return f"[REDACTED_LEN_{len(value)}]"
    return value


class TransformationAuditLogger:
    """Collects or streams structured JSONL preprocessing transformation audit records."""

    def __init__(
        self,
        config_version: str,
        *,
        stream_path: Path | None = None,
        buffer_in_memory: bool | None = None,
        flush_every: int = 500,
    ) -> None:
        self.config_version = config_version
        self._stream_path = Path(stream_path) if stream_path is not None else None
        self._buffer_in_memory = (
            (self._stream_path is None) if buffer_in_memory is None else bool(buffer_in_memory)
        )
        self._flush_every = max(1, int(flush_every))
        self._records: list[dict[str, Any]] = []
        self._counts: dict[str, int] = {}
        self._total_events = 0
        self._unflushed_events = 0
        self._handle: TextIO | None = None
        self._closed = False

        if self._stream_path is not None:
            self._stream_path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self._stream_path.open("w", encoding="utf-8")

    def __enter__(self) -> "TransformationAuditLogger":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def log(
        self,
        *,
        transformation_name: str,
        input_source: str,
        record_id: str,
        original_value: Any = None,
        transformed_value: Any = None,
        original_unit: str | None = None,
        target_unit: str | None = None,
        missingness_status: str = "present",
        out_of_range_status: str = "normal",
        mapping_status: str = "not_applicable",
    ) -> None:
        """Record one transformation audit entry without storing raw note text or secrets."""
        if self._stream_path is not None and self._closed:
            raise ValueError("Cannot log to a closed streaming TransformationAuditLogger.")

        entry = {
            "config_version": self.config_version,
            "input_source": input_source,
            "mapping_status": mapping_status,
            "missingness_status": missingness_status,
            "original_unit": _json_safe(original_unit),
            "original_value": _json_safe(original_value),
            "out_of_range_status": out_of_range_status,
            "record_id": _json_safe(record_id),
            "target_unit": _json_safe(target_unit),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "transformation_name": transformation_name,
            "transformed_value": _json_safe(transformed_value),
        }
        self._total_events += 1
        self._counts[transformation_name] = self._counts.get(transformation_name, 0) + 1

        if self._buffer_in_memory:
            self._records.append(entry)

        if self._handle is not None:
            self._handle.write(json.dumps(entry, sort_keys=True) + "\n")
            self._unflushed_events += 1
            if self._unflushed_events >= self._flush_every:
                self.flush()

    def flush(self) -> None:
        """Flush buffered lines to disk when streaming."""
        if self._handle is not None and not self._handle.closed:
            self._handle.flush()
            self._unflushed_events = 0

    def close(self) -> None:
        """Flush and close the underlying JSONL file handle idempotently."""
        if self._handle is not None and not self._handle.closed:
            try:
                self._handle.flush()
            finally:
                self._handle.close()
        self._unflushed_events = 0
        self._closed = True

    @property
    def is_streaming(self) -> bool:
        """Whether records are streamed directly to disk."""
        return self._stream_path is not None

    @property
    def is_closed(self) -> bool:
        """Whether the streaming file handle has been closed."""
        return self._closed

    @property
    def total_events(self) -> int:
        """Total number of logged events (preserved even when not buffered in memory)."""
        return self._total_events

    @property
    def records(self) -> list[dict[str, Any]]:
        """Return in-memory buffered records (empty list when streaming without buffering)."""
        return list(self._records)

    @property
    def counts_by_transformation(self) -> dict[str, int]:
        """Return counts grouped by transformation_name."""
        return dict(self._counts)

    def write_jsonl(self, output_path: Path) -> Path:
        """Persist transformation audit log atomically via temporary file + os.replace."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        if self._stream_path is not None:
            self.flush()
            if self._stream_path.resolve() == target.resolve():
                self.close()
                return target
            self.close()
            fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".jsonl", dir=str(target.parent))
            tmp_path = Path(tmp_name)
            try:
                os.close(fd)
                with self._stream_path.open("rb") as src, tmp_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.replace(tmp_path, target)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise
            return target

        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".jsonl", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                for record in self._records:
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return target
