"""Unit and integration tests for Phase 12B Part 1 chunked CSV/CSV.GZ ingestion."""

from __future__ import annotations

from pathlib import Path
import shutil

import pandas as pd
import pytest

from ml.data_pipeline.ingestion import (
    DEFAULT_CHUNK_SIZE,
    IngestionConfig,
    build_ingestion_config,
    ingest_clinical_data,
)
from ml.data_pipeline.synthetic_generator import PROJECT_ROOT
from ml.data_pipeline.temporal_gatekeeper import run_phase5b_governance_pipeline


def _build_mimic_iv_gzip_fixture(
    root: Path,
    *,
    num_events: int = 25,
    extra_unused_cols: bool = True,
    corrupt_chart_headers: bool = False,
) -> Path:
    hosp = root / "hosp"
    icu = root / "icu"
    note = root / "note"
    hosp.mkdir(parents=True, exist_ok=True)
    icu.mkdir(parents=True, exist_ok=True)
    note.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {"subject_id": 10, "gender": "F", "anchor_age": 52, "anchor_year": 2150, "anchor_year_group": "2014 - 2016", "dod": ""},
            {"subject_id": 11, "gender": "M", "anchor_age": 91, "anchor_year": 2170, "anchor_year_group": "2017 - 2019", "dod": ""},
            {"subject_id": 12, "gender": "F", "anchor_age": 64, "anchor_year": 2160, "anchor_year_group": "2017 - 2019", "dod": ""},
            {"subject_id": 13, "gender": "M", "anchor_age": 16, "anchor_year": 2165, "anchor_year_group": "2017 - 2019", "dod": ""},
        ]
    ).to_csv(hosp / "patients.csv.gz", index=False, compression="gzip")

    pd.DataFrame(
        [
            {"subject_id": 10, "hadm_id": 1001, "admittime": "2150-05-01 08:00:00", "dischtime": "2150-05-05 12:00:00", "deathtime": "", "admission_type": "EW EMER.", "hospital_expire_flag": 0},
            {"subject_id": 11, "hadm_id": 1002, "admittime": "2170-06-01 09:00:00", "dischtime": "2170-06-04 10:00:00", "deathtime": "2170-06-04 10:00:00", "admission_type": "URGENT", "hospital_expire_flag": 1},
            {"subject_id": 12, "hadm_id": 1003, "admittime": "2160-07-01 07:00:00", "dischtime": "2160-07-06 11:00:00", "deathtime": "", "admission_type": "ELECTIVE", "hospital_expire_flag": 0},
            {"subject_id": 13, "hadm_id": 1004, "admittime": "2165-08-01 07:00:00", "dischtime": "2165-08-03 11:00:00", "deathtime": "", "admission_type": "URGENT", "hospital_expire_flag": 0},
        ]
    ).to_csv(hosp / "admissions.csv.gz", index=False, compression="gzip")

    pd.DataFrame([{"itemid": 220045, "label": "Heart Rate", "category": "Routine Vital Signs"}]).to_csv(
        icu / "d_items.csv.gz", index=False, compression="gzip"
    )
    pd.DataFrame([{"itemid": 50912, "label": "Creatinine", "category": "Chemistry"}]).to_csv(
        hosp / "d_labitems.csv.gz", index=False, compression="gzip"
    )
    pd.DataFrame(
        [
            {"subject_id": 10, "hadm_id": 1001, "stay_id": 5001, "first_careunit": "MICU", "last_careunit": "MICU", "intime": "2150-05-01 09:00:00", "outtime": "2150-05-03 09:00:00", "los": 2.0},
            {"subject_id": 11, "hadm_id": 1002, "stay_id": 5002, "first_careunit": "MICU", "last_careunit": "MICU", "intime": "2170-06-01 10:00:00", "outtime": "2170-06-04 10:00:00", "los": 3.0},
        ]
    ).to_csv(icu / "icustays.csv.gz", index=False, compression="gzip")

    chart_rows = []
    lab_rows = []
    for i in range(num_events):
        is_post = i == num_events - 1
        sub = 10 if i % 2 == 0 else 11
        hadm = 1001 if sub == 10 else 1002
        stay = 5001 if sub == 10 else 5002
        base_dt = "2150-05-01" if sub == 10 else "2170-06-01"
        charttime = f"{base_dt} {10 + (i % 8):02d}:00:00" if not is_post else (
            "2150-05-03 12:00:00" if sub == 10 else "2170-06-03 12:00:00"
        )
        # Include an intentional malformed timestamp on row 3 and duplicate on rows 0 & 1
        if i == 3:
            charttime = "not-a-valid-timestamp"
        chart_row = {
            "subject_id": sub,
            "hadm_id": hadm,
            "stay_id": stay,
            "itemid": 999999 if (i >= 2 and i % 3 == 0) else 220045,
            "charttime": charttime,
            "valuenum": "" if i == 4 else float(75 + (i % 20)),
            "valueuom": "bpm",
        }
        if extra_unused_cols:
            chart_row["storetime"] = charttime
            chart_row["warning"] = 0
            chart_row["unused_large_comment"] = "ignored_by_projection"
        chart_rows.append(chart_row)

        lab_row = {
            "subject_id": sub,
            "hadm_id": hadm,
            "itemid": 50912 if i % 2 == 0 else 50931,
            "charttime": charttime,
            "valuenum": "" if i == 2 else float(1.0 + 0.1 * (i % 5)),
            "valueuom": "mg/dL",
            "flag": "",
        }
        if extra_unused_cols:
            lab_row["comments"] = "ignored_lab_comment"
            lab_row["ref_range_lower"] = 0.5
        lab_rows.append(lab_row)

    # Duplicate row 0 identically at row 1 for dedup tests
    chart_rows[1] = dict(chart_rows[0])
    lab_rows[1] = dict(lab_rows[0])

    chart_df = pd.DataFrame(chart_rows)
    if corrupt_chart_headers:
        chart_df = chart_df.rename(
            columns={"subject_id": " Subject_ID ", "hadm_id": "HADM_ID", "itemid": "ItemID", "valuenum": " ValueNum "}
        )
    chart_df.to_csv(icu / "chartevents.csv.gz", index=False, compression="gzip")

    pd.DataFrame(lab_rows).to_csv(hosp / "labevents.csv.gz", index=False, compression="gzip")

    pd.DataFrame(
        [{"subject_id": 10, "hadm_id": 1001, "seq_num": 1, "icd_code": "I509", "icd_version": 10}]
    ).to_csv(hosp / "diagnoses_icd.csv.gz", index=False, compression="gzip")

    pd.DataFrame(
        [{"subject_id": 10, "hadm_id": 1001, "starttime": "2150-05-01 11:00:00", "stoptime": "2150-05-03 11:00:00", "drug": "SynthLisinopril", "dose_val_rx": "10", "dose_unit_rx": "mg", "route": "PO"}]
    ).to_csv(hosp / "prescriptions.csv.gz", index=False, compression="gzip")

    pd.DataFrame(
        [{"subject_id": 10, "hadm_id": 1001, "note_type": "RR", "charttime": "2150-05-01 12:00:00", "text": "Synthetic pre-index chest imaging note."}]
    ).to_csv(note / "radiology.csv.gz", index=False, compression="gzip")

    return root


def test_chunk_size_consistency_on_synthetic_csv(tmp_path: Path) -> None:
    """Results remain identical across chunk_size=7, chunk_size=53, and default chunk size."""
    synth_dir = PROJECT_ROOT / "data" / "raw" / "synthetic"

    bundle_small = ingest_clinical_data("synthetic", synth_dir, chunk_size=7)
    bundle_medium = ingest_clinical_data("synthetic", synth_dir, chunk_size=53)
    bundle_default = ingest_clinical_data("synthetic", synth_dir, chunk_size=DEFAULT_CHUNK_SIZE)

    assert bundle_small.metadata["chunking_summary"]["CHARTEVENTS.csv"]["chunks_processed"] > 5
    assert bundle_default.metadata["chunking_summary"]["CHARTEVENTS.csv"]["chunks_processed"] == 1

    for table_attr in (
        "patients",
        "admissions",
        "chartevents",
        "labevents",
        "clinical_notes",
        "diagnoses",
        "prescriptions",
    ):
        pd.testing.assert_frame_equal(
            getattr(bundle_small, table_attr),
            getattr(bundle_default, table_attr),
        )
        pd.testing.assert_frame_equal(
            getattr(bundle_medium, table_attr),
            getattr(bundle_default, table_attr),
        )


def test_mimic_iv_gzip_multi_chunk_projection_normalization_and_consistency(tmp_path: Path) -> None:
    """Verify .csv.gz streaming, column projection, mixed-case headers, and cross-chunk equality."""
    mimic_dir = _build_mimic_iv_gzip_fixture(
        tmp_path / "mimic_gz",
        num_events=26,
        extra_unused_cols=True,
        corrupt_chart_headers=True,
    )

    bundle_c4 = ingest_clinical_data("mimic_iv", mimic_dir, note_dir=mimic_dir / "note", chunk_size=4)
    bundle_c1000 = ingest_clinical_data("mimic_iv", mimic_dir, note_dir=mimic_dir / "note", chunk_size=1000)

    chart_summary = bundle_c4.metadata["chunking_summary"]["icu/chartevents"]
    assert chart_summary["compression"] == "gzip"
    assert chart_summary["chunks_processed"] == 7  # ceil(26 / 4)
    assert chart_summary["rows_scanned"] == 26
    assert chart_summary["rows_retained"] == 26
    # Unused columns like storetime/unused_large_comment must not be projected
    assert "unused_large_comment" not in chart_summary["projected_columns"]
    assert "storetime" not in chart_summary["projected_columns"]

    # Deterministic fallback labevent_id and note_id across different chunk sizes
    pd.testing.assert_frame_equal(bundle_c4.chartevents, bundle_c1000.chartevents)
    pd.testing.assert_frame_equal(bundle_c4.labevents, bundle_c1000.labevents)
    pd.testing.assert_frame_equal(bundle_c4.clinical_notes, bundle_c1000.clinical_notes)

    # Malformed timestamp accumulated accurately across chunk boundaries (row 3 in chartevents & labevents)
    assert bundle_c4.metadata["malformed_values"]["icu/chartevents"]["charttime"] == 1
    assert bundle_c4.metadata["malformed_values"]["hosp/labevents"]["charttime"] == 1


def test_chunked_filtering_and_deduplication(tmp_path: Path) -> None:
    """Verify optional cohort/itemid pre-filtering and cross-chunk deduplication."""
    mimic_dir = _build_mimic_iv_gzip_fixture(tmp_path / "mimic_filter", num_events=20)
    cfg = IngestionConfig(
        chunk_size=5,
        filter_to_cohort_hadm_ids=True,
        allowed_itemids=frozenset({220045, 50912}),
        deduplicate_events=True,
    )
    bundle = ingest_clinical_data("mimic_iv", mimic_dir, ingestion_config=cfg)

    assert set(bundle.chartevents["itemid"].dropna().unique()) == {220045}
    assert set(bundle.labevents["itemid"].dropna().unique()) == {50912}
    # Row 0 & row 1 were identical duplicates across chunk 1
    assert bundle.metadata["chunking_summary"]["icu/chartevents"]["duplicates_dropped"] == 1
    assert bundle.metadata["chunking_summary"]["hosp/labevents"]["duplicates_dropped"] == 1


def test_empty_and_invalid_file_handling(tmp_path: Path) -> None:
    """Verify safe empty optional file handling vs explicit errors on corrupted/empty mandatory files."""
    mimic_dir = _build_mimic_iv_gzip_fixture(tmp_path / "mimic_empty", num_events=6)

    # Case 1: 0-byte optional chartevents & header-only labevents -> safe empty frames + warnings
    (mimic_dir / "icu" / "chartevents.csv.gz").write_bytes(b"")
    pd.DataFrame(columns=["labevent_id", "subject_id", "hadm_id", "itemid", "charttime", "valuenum"]).to_csv(
        mimic_dir / "hosp" / "labevents.csv.gz", index=False, compression="gzip"
    )
    bundle = ingest_clinical_data("mimic_iv", mimic_dir, chunk_size=3)
    assert bundle.chartevents.empty
    assert bundle.labevents.empty
    assert any("Empty optional table skipped" in w for w in bundle.metadata["warnings"])
    assert any("Header-only table with 0 data rows" in w for w in bundle.metadata["warnings"])

    # Case 2: Corrupted .csv.gz bytes fail cleanly with ValueError
    corrupt_dir = tmp_path / "mimic_corrupt"
    shutil.copytree(mimic_dir, corrupt_dir)
    (corrupt_dir / "icu" / "chartevents.csv.gz").write_bytes(b"not-valid-gzip-stream")
    with pytest.raises(ValueError, match="Invalid or corrupted CSV/CSV.GZ"):
        ingest_clinical_data("mimic_iv", corrupt_dir, chunk_size=3)

    # Case 3: 0-byte mandatory patients.csv.gz fails cleanly with ValueError
    empty_mand = tmp_path / "mimic_empty_pat"
    shutil.copytree(mimic_dir, empty_mand)
    (empty_mand / "hosp" / "patients.csv.gz").write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        ingest_clinical_data("mimic_iv", empty_mand, chunk_size=3)

    # Case 4: Invalid chunk_size fails validation cleanly
    with pytest.raises(ValueError, match="positive integer"):
        IngestionConfig(chunk_size=0)


def test_chunked_ingestion_preserves_splits_and_temporal_leakage_controls(tmp_path: Path) -> None:
    """Run full Phase 5B governance pipeline with small chunk_size=4 on gzipped MIMIC-IV fixtures."""
    mimic_dir = _build_mimic_iv_gzip_fixture(tmp_path / "mimic_gov", num_events=18)
    split_dir = tmp_path / "processed"
    audit_path = tmp_path / "governance" / "governance_audit.json"

    res_small = run_phase5b_governance_pipeline(
        data_source="mimic_iv",
        source_dir=mimic_dir,
        note_dir=mimic_dir / "note",
        split_output_dir=split_dir,
        audit_output_path=audit_path,
        chunk_size=4,
    )
    res_large = run_phase5b_governance_pipeline(
        data_source="mimic_iv",
        source_dir=mimic_dir,
        note_dir=mimic_dir / "note",
        split_output_dir=tmp_path / "processed_large",
        audit_output_path=tmp_path / "governance_large" / "governance_audit.json",
        chunk_size=5000,
    )

    assert res_small["audit"]["patient_overlap_verification"]["zero_patient_overlap_verified"] is True
    assert res_small["audit"]["adult_cohort_exclusions"]["underage_admissions_excluded"] == 1
    assert res_small["audit"]["competing_death_exclusions"]["readmission_30d"] == 1
    rejected_map = res_small["audit"]["temporal_rows_accepted_and_rejected"]["mortality"]["rejected_post_or_at_index"]
    assert rejected_map["chartevents"] >= 1
    assert rejected_map["labevents"] >= 1
    assert (
        res_small["audit"]["missing_timestamp_exclusions"]["mortality"]["chartevents"] == 1
    )
    assert res_small["audit"]["pipeline_execution_summary"]["chunking_summary"]["icu/chartevents"]["chunks_processed"] == 5

    pd.testing.assert_frame_equal(res_small["mortality"].chartevents, res_large["mortality"].chartevents)
    pd.testing.assert_frame_equal(res_small["mortality"].labevents, res_large["mortality"].labevents)

    # Verify YAML ingestion config builder
    cfg = build_ingestion_config(
        {
            "ingestion": {
                "default_chunk_size": 100_000,
                "chartevents_chunk_size": 50_000,
                "filter_to_configured_itemids": True,
            },
            "measurements": {"vitals": {220045: {}}, "labs": {50912: {}}},
        }
    )
    assert cfg.chunk_size_for("icu/chartevents") == 50_000
    assert cfg.chunk_size_for("hosp/patients") == 100_000
    assert cfg.allowed_itemids == frozenset({220045, 50912})
