"""Unit tests for Stage 1 streaming TransformationAuditLogger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.data_pipeline.transformation_logger import TransformationAuditLogger


def test_in_memory_logger_backward_compatibility(tmp_path: Path) -> None:
    """Default in-memory mode buffers records and writes valid JSONL atomically."""
    logger = TransformationAuditLogger(config_version="5C.1.0")
    logger.log(
        transformation_name="measurement_unit_standardization",
        input_source="icu/chartevents",
        record_id="hadm_id=101|itemid=223761",
        original_value=98.6,
        transformed_value=37.0,
        original_unit="degF",
        target_unit="degC",
        mapping_status="converted",
    )
    assert logger.is_streaming is False
    assert logger.total_events == 1
    assert len(logger.records) == 1
    assert logger.counts_by_transformation == {"measurement_unit_standardization": 1}

    out = tmp_path / "audit.jsonl"
    logger.write_jsonl(out)
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["mapping_status"] == "converted"
    assert lines[0]["transformed_value"] == 37.0


def test_streaming_logger_flush_close_memory_bounds_and_exception_cleanup(tmp_path: Path) -> None:
    """Streaming mode writes incrementally without unbounded RAM retention and closes safely."""
    log_path = tmp_path / "streamed_transformations.jsonl"

    with TransformationAuditLogger(
        config_version="12B.3.0",
        stream_path=log_path,
        flush_every=3,
    ) as audit:
        assert audit.is_streaming is True
        audit.log(
            transformation_name="measurement_unit_standardization",
            input_source="hosp/labevents",
            record_id="hadm_id=1|itemid=50912",
            original_value=176.8,
            transformed_value=2.0,
            original_unit="umol/L",
            target_unit="mg/dL",
            mapping_status="converted",
        )
        audit.log(
            transformation_name="measurement_unit_standardization",
            input_source="hosp/labevents",
            record_id="hadm_id=2|itemid=50912",
            original_value=1.5,
            transformed_value=None,
            original_unit=None,
            target_unit="mg/dL",
            missingness_status="present",
            out_of_range_status="missing_unit",
            mapping_status="missing_unit",
        )
        # Explicit flush makes already-logged records immediately readable on disk
        audit.flush()
        partial_lines = log_path.read_text(encoding="utf-8").splitlines()
        assert len(partial_lines) == 2

        # Streaming mode must NOT retain records in memory
        assert len(audit.records) == 0
        assert audit.total_events == 2

    assert audit.is_closed is True
    with pytest.raises(ValueError, match="closed"):
        audit.log(
            transformation_name="post_close",
            input_source="none",
            record_id="x",
        )

    # Exception safety: flushed events survive AND handle closes cleanly (file deletable/rewritable on Windows)
    exc_path = tmp_path / "exc_stream.jsonl"
    try:
        with TransformationAuditLogger(config_version="12B.3.0", stream_path=exc_path) as err_log:
            err_log.log(
                transformation_name="clinical_note_tokenization",
                input_source="mortality:clinical_notes",
                record_id="hadm_id=5|note_id=N5",
                original_value="Synthetic Patient John Doe\nSensitive multi-line note text should be redacted!",
                transformed_value="chunks=1|max_len=512",
                mapping_status="single_chunk",
            )
            err_log.flush()
            raise RuntimeError("Simulated batch crash")
    except RuntimeError:
        pass

    assert err_log.is_closed is True
    persisted = [json.loads(line) for line in exc_path.read_text(encoding="utf-8").splitlines()]
    assert len(persisted) == 1
    assert "Sensitive multi-line note text" not in json.dumps(persisted[0])
    assert str(persisted[0]["original_value"]).startswith("[REDACTED_LEN_")

    # Verify Windows file handle was genuinely released by renaming the closed file
    renamed = tmp_path / "exc_renamed.jsonl"
    exc_path.replace(renamed)
    assert renamed.is_file()
