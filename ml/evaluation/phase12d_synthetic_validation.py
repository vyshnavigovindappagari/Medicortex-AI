"""Phase 12D Advanced Synthetic Validation, Stress Testing, and Profiling Harness.

Strictly uses synthetic and synthetic MIMIC-IV-shaped fixtures inside isolated
temporary or audit directories. Never accesses real clinical data, never claims
clinical validation, and never modifies protected Phase 5C-9 artifacts.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
import gc
import json
from pathlib import Path
import random
import tempfile
import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd
import psutil

from ml.branch_a_risk.data_loader import load_endpoint_dataset
from ml.branch_a_risk.inference import BranchARiskPredictor
from ml.branch_b_medication.graph_builder import EDGE_PATIENT_DIAGNOSIS, GraphConfig, build_branch_b_graphs, build_inductive_patient_subgraph
from ml.branch_b_medication.graphsage_bpr import load_graphsage_bpr_checkpoint, predict_for_unseen_patient
from ml.branch_b_medication.pipeline import MedicationRecommendationPipeline
from ml.data_pipeline.feature_store_reader import (
    load_manifest,
    read_notes_split,
    read_structured_split,
    validate_source_isolation,
)
from ml.data_pipeline.ingestion import ingest_clinical_data
from ml.data_pipeline.partitioning import sha256_file
from ml.data_pipeline.preprocess import run_partitioned_preprocessing
from ml.data_pipeline.synthetic_generator import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    SYNTHETIC_DRUGS,
    SYNTHETIC_ICD9_CODES,
    generate_synthetic_mimic_dataset,
)
from ml.data_pipeline.transformation_logger import DEFAULT_PREPROCESSING_CONFIG_PATH
from ml.explainability.config import GnnExplainerConfig
from ml.explainability.gnn_explainer import explain_candidate_for_patient
from ml.explainability.integrated_gradients import (
    compute_chunk_integrated_gradients,
    load_saved_bert_classifier,
    redact_sensitive_token_sequence,
)
from ml.explainability.shap_explainer import _extract_positive_class_shap


DEFAULT_PHASE12D_REPORT_PATH = (
    PROJECT_ROOT / "ml_artifacts" / "audits" / "phase_12d" / "phase12d_validation_report.json"
)


def _fmt_dt(dt: datetime | None) -> str:
    if dt is None:
        return ""
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def generate_mimic_iv_shaped_stress_cohort(
    output_root: Path,
    *,
    num_patients: int = 100,
    events_per_admission: int = 8,
    seed: int = 42,
    compressed: bool = True,
) -> dict[str, Any]:
    """Generate a configurable synthetic MIMIC-IV-shaped CSV/CSV.GZ cohort in output_root.

    Includes synthetic adult cohorts, age-89+ capped patients (anchor_age >= 89),
    underage patients (<18, excluded by governance), multi-admission sequences,
    competing-risk deaths, pre/post-index vitals/labs/notes/medications/diagnoses,
    unknown/missing units, non-numeric stress tokens, and cross-chunk duplicates.
    """
    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    mimic_dir = Path(output_root) / "mimic_iv"
    hosp_dir = mimic_dir / "hosp"
    icu_dir = mimic_dir / "icu"
    note_dir = Path(output_root) / "mimic_iv_note"
    hosp_dir.mkdir(parents=True, exist_ok=True)
    icu_dir.mkdir(parents=True, exist_ok=True)
    note_dir.mkdir(parents=True, exist_ok=True)

    ext = ".csv.gz" if compressed else ".csv"
    comp = "gzip" if compressed else None

    anchor_base = datetime(2150, 1, 10, 8, 0, 0, tzinfo=timezone.utc)
    patients_rows: list[dict[str, Any]] = []
    admissions_rows: list[dict[str, Any]] = []
    icustays_rows: list[dict[str, Any]] = []
    chart_rows: list[dict[str, Any]] = []
    lab_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    rx_rows: list[dict[str, Any]] = []
    rad_note_rows: list[dict[str, Any]] = []
    disch_note_rows: list[dict[str, Any]] = []

    hadm_counter = 500001
    stay_counter = 700001
    labevent_counter = 1

    vital_specs = [
        (220045, "bpm", 78.0, 10.0),
        (220050, "mmHg", 118.0, 14.0),
        (220210, "insp/min", 18.0, 3.0),
        (220277, "%", 97.0, 2.0),
        (223762, "C", 36.9, 0.5),
    ]
    lab_specs = [
        (50912, "mg/dL", 1.1, 0.3),
        (50983, "mEq/L", 139.0, 3.5),
        (50971, "mEq/L", 4.2, 0.4),
        (51221, "%", 38.0, 4.0),
        (51301, "K/uL", 8.5, 2.5),
    ]

    for idx in range(num_patients):
        subject_id = 90001 + idx
        gender = "M" if idx % 2 == 0 else "F"
        anchor_year = 2150 + (idx % 12)
        if idx < max(2, num_patients // 15):
            anchor_age = int(np_rng.integers(10, 17))
        elif idx % 17 == 0:
            anchor_age = 91  # MIMIC-IV age-89+ capped convention
        else:
            anchor_age = int(np_rng.integers(22, 87))

        is_multi = (idx >= max(2, num_patients // 15)) and (idx % 3 == 0)
        n_adm = 2 if is_multi else 1
        dod_val = ""
        current_admit = anchor_base.replace(year=anchor_year) + timedelta(days=int(idx % 60))

        for adm_i in range(n_adm):
            hadm_id = hadm_counter
            hadm_counter += 1
            is_death = anchor_age >= 18 and adm_i == n_adm - 1 and (idx % 9 == 0)
            los_hours = int(np_rng.integers(36, 144))
            dischtime = current_admit + timedelta(hours=los_hours)
            deathtime = (
                current_admit + timedelta(hours=int(np_rng.integers(28, max(29, los_hours))))
                if is_death
                else None
            )
            if deathtime is not None:
                dischtime = deathtime
                dod_val = deathtime.strftime("%Y-%m-%d")

            admissions_rows.append(
                {
                    "subject_id": subject_id,
                    "hadm_id": hadm_id,
                    "admittime": _fmt_dt(current_admit),
                    "dischtime": _fmt_dt(dischtime),
                    "deathtime": _fmt_dt(deathtime),
                    "admission_type": "EW EMER." if adm_i == 0 else "URGENT",
                    "hospital_expire_flag": 1 if is_death else 0,
                }
            )

            stay_id: int | None = None
            if idx % 5 != 0:  # Mix ICU and non-ICU hospital admissions
                stay_id = stay_counter
                stay_counter += 1
                icustays_rows.append(
                    {
                        "subject_id": subject_id,
                        "hadm_id": hadm_id,
                        "stay_id": stay_id,
                        "first_careunit": "MICU",
                        "last_careunit": "MICU",
                        "intime": _fmt_dt(current_admit + timedelta(hours=1)),
                        "outtime": _fmt_dt(dischtime),
                        "los": round(los_hours / 24.0, 2),
                    }
                )

            # Generate pre-index and intentional post-index clinical measurements
            for ev_i in range(events_per_admission):
                if ev_i < max(2, events_per_admission - 2):
                    ev_time = current_admit + timedelta(hours=2 + ev_i * 2)
                else:
                    # Strictly >= 24h post-admit (post mortality index) & some post-discharge
                    offset = 25 + (ev_i * 4) if ev_i == events_per_admission - 2 else los_hours + 6
                    ev_time = current_admit + timedelta(hours=offset)

                itemid, uom, mean_v, std_v = vital_specs[ev_i % len(vital_specs)]
                val: Any = round(float(np_rng.normal(mean_v, std_v)), 2)
                eff_uom: Any = uom
                if idx % 19 == 0 and ev_i == 0:
                    eff_uom = "unknown_stress_unit"
                elif idx % 23 == 0 and ev_i == 0:
                    val = "bad_numeric"
                elif itemid == 220045 and idx % 29 == 0 and ev_i == 1:
                    val = 345.0  # Extreme physiological outlier preserved with flag

                chart_rows.append(
                    {
                        "subject_id": subject_id,
                        "hadm_id": hadm_id,
                        "stay_id": stay_id,
                        "itemid": itemid,
                        "charttime": _fmt_dt(ev_time),
                        "valuenum": val,
                        "valueuom": eff_uom,
                    }
                )

                l_itemid, l_uom, l_mean, l_std = lab_specs[ev_i % len(lab_specs)]
                lab_rows.append(
                    {
                        "labevent_id": labevent_counter,
                        "subject_id": subject_id,
                        "hadm_id": hadm_id,
                        "itemid": l_itemid,
                        "charttime": _fmt_dt(ev_time),
                        "valuenum": round(float(np_rng.normal(l_mean, l_std)), 2),
                        "valueuom": "" if (idx % 31 == 0 and ev_i == 0) else l_uom,
                    }
                )
                labevent_counter += 1

            # Diagnoses (pre-index primary + prior history compatibility)
            chosen_icd = SYNTHETIC_ICD9_CODES[idx % len(SYNTHETIC_ICD9_CODES)]
            diag_rows.append(
                {
                    "subject_id": subject_id,
                    "hadm_id": hadm_id,
                    "seq_num": 1,
                    "icd_code": chosen_icd,
                    "icd_version": 9,
                }
            )

            # Prescriptions (pre-index + post-24h for leakage tests)
            drug_name, dose, route, _ = SYNTHETIC_DRUGS[idx % len(SYNTHETIC_DRUGS)]
            rx_rows.append(
                {
                    "subject_id": subject_id,
                    "hadm_id": hadm_id,
                    "starttime": _fmt_dt(current_admit + timedelta(hours=3)),
                    "stoptime": _fmt_dt(dischtime),
                    "drug": drug_name,
                    "prod_strength": dose,
                    "route": route,
                }
            )
            rx_rows.append(
                {
                    "subject_id": subject_id,
                    "hadm_id": hadm_id,
                    "starttime": _fmt_dt(current_admit + timedelta(hours=28)),
                    "stoptime": _fmt_dt(dischtime + timedelta(hours=2)),
                    "drug": SYNTHETIC_DRUGS[(idx + 1) % len(SYNTHETIC_DRUGS)][0],
                    "prod_strength": "81 mg",
                    "route": "PO",
                }
            )

            # Notes: pre-index radiology + post-discharge summary
            rad_note_rows.append(
                {
                    "note_id": f"SYNTH-RAD-{hadm_id}",
                    "subject_id": subject_id,
                    "hadm_id": hadm_id,
                    "note_type": "RR",
                    "charttime": _fmt_dt(current_admit + timedelta(hours=5)),
                    "text": f"[SYNTHETIC_CLINICAL_NOTE] Stable chest radiograph; no acute pulmonary edema.",
                }
            )
            disch_note_rows.append(
                {
                    "note_id": f"SYNTH-DS-{hadm_id}",
                    "subject_id": subject_id,
                    "hadm_id": hadm_id,
                    "note_type": "DS",
                    "charttime": _fmt_dt(dischtime),
                    "text": f"[SYNTHETIC_DISCHARGE_SUMMARY] Final discharge disposition summary.",
                }
            )

            current_admit = dischtime + timedelta(days=int(py_rng.choice([10, 45])))

        patients_rows.append(
            {
                "subject_id": subject_id,
                "gender": gender,
                "anchor_age": anchor_age,
                "anchor_year": anchor_year,
                "anchor_year_group": "2017 - 2019",
                "dod": dod_val,
            }
        )

    pd.DataFrame(patients_rows).to_csv(hosp_dir / f"patients{ext}", index=False, compression=comp)
    pd.DataFrame(admissions_rows).to_csv(hosp_dir / f"admissions{ext}", index=False, compression=comp)
    pd.DataFrame(icustays_rows).to_csv(icu_dir / f"icustays{ext}", index=False, compression=comp)
    pd.DataFrame(chart_rows).to_csv(icu_dir / f"chartevents{ext}", index=False, compression=comp)
    pd.DataFrame(lab_rows).to_csv(hosp_dir / f"labevents{ext}", index=False, compression=comp)
    pd.DataFrame(diag_rows).to_csv(hosp_dir / f"diagnoses_icd{ext}", index=False, compression=comp)
    pd.DataFrame(rx_rows).to_csv(hosp_dir / f"prescriptions{ext}", index=False, compression=comp)
    pd.DataFrame(rad_note_rows).to_csv(note_dir / f"radiology{ext}", index=False, compression=comp)
    pd.DataFrame(disch_note_rows).to_csv(note_dir / f"discharge{ext}", index=False, compression=comp)

    return {
        "mimic_dir": mimic_dir,
        "note_dir": note_dir,
        "counts": {
            "patients": len(patients_rows),
            "admissions": len(admissions_rows),
            "icustays": len(icustays_rows),
            "chartevents": len(chart_rows),
            "labevents": len(lab_rows),
            "diagnoses_icd": len(diag_rows),
            "prescriptions": len(rx_rows),
            "radiology": len(rad_note_rows),
            "discharge": len(disch_note_rows),
        },
    }


def profile_cohort_pipeline(
    *,
    num_patients: int,
    data_source: str = "synthetic",
    chunk_size: int = 500,
    shard_size_rows: int = 100,
    admission_batch_size: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Run and profile chunked ingestion + partitioned csv_gz preprocessing in isolated temp dir."""
    proc = psutil.Process()
    with tempfile.TemporaryDirectory(prefix=f"mc_p12d_{data_source}_{num_patients}_") as tmp:
        tmp_path = Path(tmp)
        raw_dir = tmp_path / "raw"
        note_dir: Path | None = None

        t_gen_0 = time.perf_counter()
        if data_source == "synthetic":
            gen_counts = generate_synthetic_mimic_dataset(
                output_dir=raw_dir,
                config_path=DEFAULT_CONFIG_PATH,
                seed=seed,
                num_patients=num_patients,
            )
            source_dir = raw_dir
        elif data_source == "mimic_iv":
            gen_info = generate_mimic_iv_shaped_stress_cohort(
                raw_dir,
                num_patients=num_patients,
                seed=seed,
                compressed=True,
            )
            gen_counts = gen_info["counts"]
            source_dir = gen_info["mimic_dir"]
            note_dir = gen_info["note_dir"]
        else:
            raise ValueError(f"Unsupported data_source: {data_source!r}")
        gen_sec = time.perf_counter() - t_gen_0

        gc.collect()
        rss_before_mb = proc.memory_info().rss / (1024 * 1024)
        tracemalloc.start()

        t_ing_0 = time.perf_counter()
        bundle = ingest_clinical_data(
            data_source=data_source,
            source_dir=source_dir,
            note_dir=note_dir,
            chunk_size=chunk_size,
            stream_heavy_events=True,
        )
        ing_sec = time.perf_counter() - t_ing_0
        _, ing_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()

        out_base = tmp_path / "out"
        t_prep_0 = time.perf_counter()
        res = run_partitioned_preprocessing(
            split="all",
            task="all",
            data_source=data_source,
            source_dir=source_dir,
            note_dir=note_dir,
            pipeline_config_path=DEFAULT_CONFIG_PATH,
            preproc_config_path=DEFAULT_PREPROCESSING_CONFIG_PATH,
            processed_dir=out_base / "processed",
            artifacts_dir=out_base / "artifacts",
            logs_dir=out_base / "logs",
            governance_audit_path=out_base / "governance_audit.json",
            shard_size_rows=shard_size_rows,
            admission_batch_size=admission_batch_size,
            chunk_size=chunk_size,
            version_id=f"12D_{data_source}_{num_patients}",
        )
        prep_sec = time.perf_counter() - t_prep_0
        _, prep_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss_after_mb = proc.memory_info().rss / (1024 * 1024)

        manifest_path = Path(res["processed_manifest_path"])
        manifest = load_manifest(manifest_path)
        validate_source_isolation(manifest, expected_source=data_source)
        proc_dir = Path(res["processed_dir"])

        # Verify split isolation & SHA-256 readability across all splits and tasks
        split_overlap_total = 0
        shard_counts: dict[str, int] = {}
        feature_dims: dict[str, int] = {}
        for task_name in ("mortality", "readmission_30d"):
            subj_sets: dict[str, set[int]] = {}
            shard_sum = 0
            for split_name in ("train", "val", "test"):
                struct_res = read_structured_split(
                    processed_dir=proc_dir,
                    manifest=manifest,
                    endpoint=task_name,
                    split=split_name,
                    verify_checksums=True,
                )
                df_feat = struct_res["features"]
                df_lbl = struct_res["labels"]
                read_notes_split(
                    processed_dir=proc_dir,
                    manifest=manifest,
                    endpoint=task_name,
                    split=split_name,
                    load_tensors=True,
                    verify_checksums=True,
                )
                assert len(df_feat) == len(df_lbl)
                subj_sets[split_name] = (
                    set(df_feat["subject_id"].astype(int).tolist()) if not df_feat.empty else set()
                )
                shard_sum += len(manifest["tasks"][task_name]["structured_splits"][split_name]["shards"])
            overlap = (
                (subj_sets["train"] & subj_sets["val"])
                | (subj_sets["train"] & subj_sets["test"])
                | (subj_sets["val"] & subj_sets["test"])
            )
            split_overlap_total += len(overlap)
            shard_counts[task_name] = shard_sum
            feature_dims[task_name] = int(manifest["tasks"][task_name]["feature_count"])

        total_events = sum(
            int(gen_counts.get(k, 0))
            for k in (
                "CHARTEVENTS.csv",
                "LABEVENTS.csv",
                "NOTEEVENTS.csv",
                "DIAGNOSES_ICD.csv",
                "PRESCRIPTIONS.csv",
                "chartevents",
                "labevents",
                "diagnoses_icd",
                "prescriptions",
                "radiology",
                "discharge",
            )
        )

        del bundle
        gc.collect()

        return {
            "is_synthetic": True,
            "data_source": data_source,
            "num_patients_requested": num_patients,
            "chunk_size": chunk_size,
            "shard_size_rows": shard_size_rows,
            "input_counts": gen_counts,
            "total_event_rows": total_events,
            "generation_sec": round(gen_sec, 4),
            "ingestion_stream_sec": round(ing_sec, 4),
            "preprocessing_partitioned_sec": round(prep_sec, 4),
            "events_per_sec_preprocessing": round(total_events / max(prep_sec, 1e-6), 1),
            "tracemalloc_ingestion_peak_mb": round(ing_peak_bytes / (1024 * 1024), 2),
            "tracemalloc_preprocessing_peak_mb": round(prep_peak_bytes / (1024 * 1024), 2),
            "rss_before_mb": round(rss_before_mb, 2),
            "rss_after_mb": round(rss_after_mb, 2),
            "rss_delta_mb": round(rss_after_mb - rss_before_mb, 2),
            "split_overlap_count": split_overlap_total,
            "shard_counts": shard_counts,
            "feature_dims": feature_dims,
            "manifest_sha256": sha256_file(manifest_path),
        }


def run_model_and_xai_consistency_checks(
    *,
    processed_dir: Path | None = None,
    preproc_artifacts_dir: Path | None = None,
    governance_audit_path: Path | None = None,
    branch_a_artifacts_dir: Path | None = None,
    branch_b_checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Verify saved Branch A, Branch B, and XAI artifacts produce identical deterministic outputs."""
    ds_kwargs: dict[str, Any] = {}
    if processed_dir is not None:
        ds_kwargs["processed_dir"] = processed_dir
    if preproc_artifacts_dir is not None:
        ds_kwargs["artifacts_dir"] = preproc_artifacts_dir
    if governance_audit_path is not None:
        ds_kwargs["governance_audit_path"] = governance_audit_path
    ds_mort = load_endpoint_dataset("mortality", **ds_kwargs)

    predictor_kwargs: dict[str, Any] = {"load_bert": True}
    if branch_a_artifacts_dir is not None:
        predictor_kwargs["artifacts_root"] = branch_a_artifacts_dir
    predictor = BranchARiskPredictor("mortality", **predictor_kwargs)
    x_sample = ds_mort.test.x_s[:4]
    notes_sample: list[str | None] = ["Synthetic stable patient vitals without acute distress.", None, "", "Mild dyspnea."]

    p1 = predictor.predict(x_sample, notes_sample)
    p2 = predictor.predict(x_sample, notes_sample)

    max_diff_p_hat = float(np.max(np.abs(p1["p_hat"] - p2["p_hat"])))
    max_diff_p_gbm = float(np.max(np.abs(p1["p_gbm"] - p2["p_gbm"])))
    in_bounds = bool(np.all((p1["p_hat"] >= 0.0) & (p1["p_hat"] <= 1.0)))

    # SHAP prediction invariance + repeatability on 1st test vector
    import shap

    explainer = shap.TreeExplainer(predictor.lgb_model)
    p_before = predictor.lgb_model.predict_proba(x_sample)[:, 1]
    s1, _ = _extract_positive_class_shap(explainer.shap_values(x_sample), explainer.expected_value, len(x_sample), x_sample.shape[1])
    s2, _ = _extract_positive_class_shap(explainer.shap_values(x_sample), explainer.expected_value, len(x_sample), x_sample.shape[1])
    p_after = predictor.lgb_model.predict_proba(x_sample)[:, 1]
    shap_diff = float(np.max(np.abs(s1 - s2)))
    shap_invariance = float(np.max(np.abs(p_before - p_after)))

    # Integrated Gradients repeatability (saved Bio_ClinicalBERT)
    ig_tok, ig_model, _ = load_saved_bert_classifier(predictor.task_dir)
    ig_enc = ig_tok(
        "Patient 99999 reports fever and shortness of breath.",
        truncation=True,
        max_length=512,
        padding="max_length",
    )
    ig_chunk = {
        "note_id": "synth-ig-check",
        "chunk_index": 0,
        "input_ids": ig_enc["input_ids"],
        "attention_mask": ig_enc["attention_mask"],
    }
    ig1 = compute_chunk_integrated_gradients(ig_model, ig_tok, ig_chunk, n_steps=8)
    ig2 = compute_chunk_integrated_gradients(ig_model, ig_tok, ig_chunk, n_steps=8)
    ig_diff = abs(float(ig1["predicted_logit"]) - float(ig2["predicted_logit"]))
    ig_redacted = "[REDACTED_ID]" in redact_sensitive_token_sequence("Patient 99999 fever")

    # Branch B + GNNExplainer repeatability & safety screening enforcement
    med_pipe = (
        MedicationRecommendationPipeline(checkpoint_path=branch_b_checkpoint_path)
        if branch_b_checkpoint_path is not None
        else MedicationRecommendationPipeline()
    )
    r1 = med_pipe.recommend_candidates(
        diagnoses_icd=["4280", "42731"],
        historical_ingredient_ids=[1, 2],
        top_k=5,
    )
    r2 = med_pipe.recommend_candidates(
        diagnoses_icd=["4280", "42731"],
        historical_ingredient_ids=[1, 2],
        top_k=5,
    )
    bpr_match = [c["ingredient_name"] for c in r1["eligible_candidates"]] == [
        c["ingredient_name"] for c in r2["eligible_candidates"]
    ]

    b_model, b_bundle = load_graphsage_bpr_checkpoint(med_pipe.checkpoint_path)
    b_ds = build_branch_b_graphs(
        cfg=GraphConfig(
            task_name=str(b_bundle.get("task_name", "readmission_30d")),
            data_source=str(b_bundle.get("data_source", "synthetic")),
        )
    )
    pat_ctx = b_ds.splits["test"].patient_contexts[0]
    ranked_for_pat = predict_for_unseen_patient(
        b_model,
        diagnoses_icd=pat_ctx["diagnoses_icd"],
        historical_ingredient_ids=pat_ctx["historical_ingredient_ids"],
        diagnosis_vocab=b_bundle["diagnosis_vocab"],
        medication_vocab=b_bundle["medication_vocab"],
        medication_catalog=b_bundle["medication_catalog"],
        diag_med_edge_index=b_bundle["diag_med_edge_index"],
        patient_age=pat_ctx.get("age_at_admission", 60.0),
        gender=pat_ctx.get("gender"),
        is_age_89_plus=bool(pat_ctx.get("is_age_89_plus", False)),
    )
    top_cand = ranked_for_pat[0]
    gnn_cfg = GnnExplainerConfig(epochs=20, random_seed=42)
    g1 = explain_candidate_for_patient(
        b_model,
        diagnoses_icd=pat_ctx["diagnoses_icd"],
        historical_ingredient_ids=pat_ctx["historical_ingredient_ids"],
        diagnosis_vocab=b_bundle["diagnosis_vocab"],
        medication_vocab=b_bundle["medication_vocab"],
        medication_catalog=b_bundle["medication_catalog"],
        diag_med_edge_index=b_bundle["diag_med_edge_index"],
        target_ingredient_id=int(top_cand["ingredient_id"]),
        patient_age=pat_ctx.get("age_at_admission", 60.0),
        gender=pat_ctx.get("gender"),
        is_age_89_plus=bool(pat_ctx.get("is_age_89_plus", False)),
        cfg=gnn_cfg,
    )
    g2 = explain_candidate_for_patient(
        b_model,
        diagnoses_icd=pat_ctx["diagnoses_icd"],
        historical_ingredient_ids=pat_ctx["historical_ingredient_ids"],
        diagnosis_vocab=b_bundle["diagnosis_vocab"],
        medication_vocab=b_bundle["medication_vocab"],
        medication_catalog=b_bundle["medication_catalog"],
        diag_med_edge_index=b_bundle["diag_med_edge_index"],
        target_ingredient_id=int(top_cand["ingredient_id"]),
        patient_age=pat_ctx.get("age_at_admission", 60.0),
        gender=pat_ctx.get("gender"),
        is_age_89_plus=bool(pat_ctx.get("is_age_89_plus", False)),
        cfg=gnn_cfg,
    )
    gnn_score_inv = float(g1["prediction_invariance_diff"])
    gnn_repro = abs(float(g1["original_bpr_score"]) - float(g2["original_bpr_score"]))

    return {
        "is_synthetic": True,
        "branch_a_mortality_p_hat_max_diff": max_diff_p_hat,
        "branch_a_mortality_p_gbm_max_diff": max_diff_p_gbm,
        "branch_a_calibrated_in_0_1": in_bounds,
        "shap_max_diff": shap_diff,
        "shap_prediction_invariance_diff": shap_invariance,
        "integrated_gradients_logit_diff": ig_diff,
        "integrated_gradients_phi_redacted": ig_redacted,
        "branch_b_bpr_eligible_order_identical": bpr_match,
        "gnn_explainer_score_reproducibility_diff": gnn_repro,
        "gnn_explainer_prediction_invariance_diff": gnn_score_inv,
    }


def run_phase12d_validation_suite(
    *,
    synthetic_cohort_sizes: Sequence[int] = (60, 200, 400),
    mimic_iv_shaped_sizes: Sequence[int] = (60, 250),
    output_report_path: Path = DEFAULT_PHASE12D_REPORT_PATH,
) -> dict[str, Any]:
    """Execute full Phase 12D stress profiling and deterministic ML/XAI checks."""
    stress_runs: list[dict[str, Any]] = []
    for n in synthetic_cohort_sizes:
        stress_runs.append(
            profile_cohort_pipeline(
                num_patients=int(n),
                data_source="synthetic",
                chunk_size=400,
                shard_size_rows=100,
                admission_batch_size=50,
            )
        )
    for n in mimic_iv_shaped_sizes:
        stress_runs.append(
            profile_cohort_pipeline(
                num_patients=int(n),
                data_source="mimic_iv",
                chunk_size=400,
                shard_size_rows=100,
                admission_batch_size=50,
            )
        )

    model_xai = run_model_and_xai_consistency_checks()

    report = {
        "phase": "12D_advanced_synthetic_validation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_synthetic": True,
        "disclaimer": (
            "All stress tests and model checks use synthetic development data ONLY. "
            "No real clinical data accessed; not clinically validated."
        ),
        "stress_profiling_runs": stress_runs,
        "model_calibration_and_xai_consistency": model_xai,
    }
    output_report_path.parent.mkdir(parents=True, exist_ok=True)
    output_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 12D synthetic stress & validation profiling.")
    parser.add_argument(
        "--synthetic-sizes",
        default="60,200,400",
        help="Comma-separated patient counts for synthetic dataset profiling.",
    )
    parser.add_argument(
        "--mimic-iv-sizes",
        default="60,250",
        help="Comma-separated patient counts for MIMIC-IV-shaped gzip stress profiling.",
    )
    parser.add_argument(
        "--output-report",
        default=str(DEFAULT_PHASE12D_REPORT_PATH),
        help="Output JSON report path (must remain inside isolated audit dir).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    syn_sizes = [int(x.strip()) for x in str(args.synthetic_sizes).split(",") if x.strip()]
    m4_sizes = [int(x.strip()) for x in str(args.mimic_iv_sizes).split(",") if x.strip()]
    report = run_phase12d_validation_suite(
        synthetic_cohort_sizes=syn_sizes,
        mimic_iv_shaped_sizes=m4_sizes,
        output_report_path=Path(args.output_report),
    )
    print(json.dumps({"report_path": args.output_report, "runs": len(report["stress_profiling_runs"])}, indent=2))


if __name__ == "__main__":
    main()
