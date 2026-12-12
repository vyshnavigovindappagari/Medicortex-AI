"""Reproducible Phase 13 system latency, memory & DB profiling harness (synthetic fixtures only)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import time
import tracemalloc

from sqlalchemy import text

from backend.app.core.config import PROJECT_ROOT
from backend.app.core.database import SessionLocal
from backend.app.schemas.clinical_support import PatientClinicalInput
from backend.app.services.clinical_ml_service import (
    predict_risk_endpoints,
    recommend_medications_with_safety,
)
from backend.app.services.model_registry import get_model_registry
from ml.rag_knowledge import GroundedRagRetriever


def _benchmark_patient() -> PatientClinicalInput:
    return PatientClinicalInput(
        age_at_admission=68.0,
        gender="F",
        is_age_89_plus=False,
        has_icu_stay=True,
        icu_stay_count=1,
        vitals_and_labs={
            "heart_rate": 96.0,
            "systolic_bp": 118.0,
            "creatinine": 1.1,
            "inr": 2.2,
        },
        pre_index_diagnoses=[{"icd_code": "4019"}, {"icd_code": "42731"}],
        historical_medications=[
            {"ingredient_id": 1, "drug_name": "SynthWarfarin 5mg", "is_historical": True}
        ],
        active_ingredient_ids=[1],
        known_allergy_classes=[],
        candidate_dose_mg=500.0,
        candidate_route="PO",
        clinical_note_text="Patient admitted for hemodynamic monitoring and anticoagulation stabilization.",
    )


def run_benchmark() -> dict:
    tracemalloc.start()

    # 1. Model registry preload
    t0 = time.perf_counter()
    registry = get_model_registry()
    registry.preload_all()
    model_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    patient = _benchmark_patient()

    # 2. Branch A risk inference latency (3 iterations warm mean)
    risk_times_ms: list[float] = []
    risk_out = None
    for _ in range(3):
        ts = time.perf_counter()
        risk_out = predict_risk_endpoints(
            patient=patient,
            task="both",
            include_clinical_note=True,
            registry=registry,
            record_history=False,
        )
        risk_times_ms.append((time.perf_counter() - ts) * 1000.0)

    # 3. PostgreSQL latency + Branch B medication ranking & deterministic safety
    session = SessionLocal()
    try:
        td0 = time.perf_counter()
        ehr_count = int(session.execute(text("SELECT COUNT(*) FROM ehr.patients")).scalar_one())
        safety_count = int(session.execute(text("SELECT COUNT(*) FROM safety.ddi_rules")).scalar_one())
        db_ms = round((time.perf_counter() - td0) * 1000.0, 2)

        tm0 = time.perf_counter()
        med_out = recommend_medications_with_safety(
            patient=patient,
            top_k=5,
            rule_source_mode="auto",
            db=session,
            registry=registry,
        )
        med_ms = round((time.perf_counter() - tm0) * 1000.0, 2)
    finally:
        session.close()

    # 4. Offline Grounded RAG retrieval latency
    retriever = GroundedRagRetriever(PROJECT_ROOT, min_similarity=0.08)
    tr0 = time.perf_counter()
    rag_init_sources = retriever.list_sources()
    rag_init_ms = round((time.perf_counter() - tr0) * 1000.0, 2)

    tq0 = time.perf_counter()
    rag_res = retriever.query("How is temporal leakage prevented at admit+24h?", top_k=4)
    rag_query_ms = round((time.perf_counter() - tq0) * 1000.0, 2)

    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    report = {
        "benchmark_phase": "phase_13h",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_synthetic_benchmark": True,
        "clinical_disclaimer": (
            "Synthetic benchmark only. PhysioNet MIMIC-IV access is pending; metrics do not "
            "represent clinical validation."
        ),
        "timings_ms": {
            "model_registry_preload_ms": model_load_ms,
            "branch_a_both_endpoints_mean_ms": round(sum(risk_times_ms) / len(risk_times_ms), 2),
            "branch_a_both_endpoints_runs_ms": [round(x, 2) for x in risk_times_ms],
            "branch_b_recommend_and_safety_ms": med_ms,
            "postgresql_health_count_query_ms": db_ms,
            "rag_corpus_index_ms": rag_init_ms,
            "rag_grounded_query_ms": rag_query_ms,
        },
        "memory_traced_mb": {
            "current_mb": round(current_bytes / (1024 * 1024), 2),
            "peak_mb": round(peak_bytes / (1024 * 1024), 2),
        },
        "verified_counts": {
            "production_ehr_patients_rows": ehr_count,
            "production_safety_ddi_rules_rows": safety_count,
            "rag_indexed_sources": len(rag_init_sources),
            "rag_query_grounded": rag_res.grounded,
            "rag_citations_returned": len(rag_res.citations),
            "branch_b_eligible_candidates": len(med_out.eligible_candidates),
            "branch_b_flagged_candidates": len(med_out.flagged_candidates),
            "branch_a_mortality_calibrated_prob": risk_out.predictions["mortality"].calibrated_probability,
            "branch_a_readmission_calibrated_prob": risk_out.predictions["readmission_30d"].calibrated_probability,
        },
    }

    out_dir = PROJECT_ROOT / "ml_artifacts" / "audits" / "phase_13"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase13_validation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
