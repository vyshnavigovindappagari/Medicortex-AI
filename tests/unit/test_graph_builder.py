"""Unit tests for Phase 7 Branch B heterogeneous graph builder and leakage controls."""

from __future__ import annotations

from ml.branch_b_medication.config import GraphConfig
from ml.branch_b_medication.graph_builder import (
    EDGE_DIAGNOSIS_MEDICATION,
    EDGE_PATIENT_DIAGNOSIS,
    EDGE_PATIENT_MEDICATION,
    REQUIRED_EDGE_TYPES,
    REQUIRED_NODE_TYPES,
    build_branch_b_graphs,
    build_inductive_patient_subgraph,
)


def test_hetero_graph_node_edge_types_and_leakage_isolation() -> None:
    ds = build_branch_b_graphs(cfg=GraphConfig(task_name="readmission_30d", data_source="synthetic"))

    # Patient-level train/val/test separation
    tr_s = set(ds.splits["train"].subject_ids.tolist())
    va_s = set(ds.splits["val"].subject_ids.tolist())
    te_s = set(ds.splits["test"].subject_ids.tolist())
    assert len(tr_s) > 0 and len(va_s) > 0 and len(te_s) > 0
    assert tr_s.isdisjoint(va_s)
    assert tr_s.isdisjoint(te_s)
    assert va_s.isdisjoint(te_s)
    assert ds.leakage_audit["split_subject_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert ds.leakage_audit["gatekeeper_audit"]["blocked_billing_diagnoses"] > 0
    assert ds.leakage_audit["gatekeeper_audit"]["blocked_discharge_summaries"] > 0

    for split_name, bundle in ds.splits.items():
        data = bundle.data
        assert tuple(data.node_types) == REQUIRED_NODE_TYPES
        assert set(data.edge_types) == set(REQUIRED_EDGE_TYPES)
        # Never expose subject_id/hadm_id as patient node features
        assert data["patient"].x.shape[1] == 4
        for idx, sid in enumerate(bundle.subject_ids.tolist()):
            assert float(sid) not in data["patient"].x[idx].tolist()

        # Verify target medication edges are strictly masked from message passing
        pm_ei = data[EDGE_PATIENT_MEDICATION].edge_index
        obs_pairs = {(int(pm_ei[0, k]), int(pm_ei[1, k])) for k in range(pm_ei.shape[1])}
        assert obs_pairs.isdisjoint(set(bundle.target_edges))
        assert len(bundle.target_edges) > 0

        # Canonical medication nodes represent normalized ingredients only (no raw free-text)
        assert data["medication"].x.shape[0] == len(ds.medication_vocab)
        assert data[EDGE_PATIENT_DIAGNOSIS].edge_index.shape[1] > 0
        assert data[EDGE_DIAGNOSIS_MEDICATION].edge_index.shape[1] > 0


def test_unseen_patient_inductive_subgraph_without_retraining() -> None:
    ds = build_branch_b_graphs(cfg=GraphConfig(task_name="readmission_30d", data_source="synthetic"))
    subgraph = build_inductive_patient_subgraph(
        diagnoses_icd=["4019", "UNKNOWN_CODE"],
        historical_ingredient_ids=[1, 5],
        diagnosis_vocab=ds.diagnosis_vocab,
        medication_vocab=ds.medication_vocab,
        diag_med_edge_index=ds.diag_med_edge_index,
        patient_age=68.0,
        gender="F",
        is_age_89_plus=False,
    )
    assert tuple(subgraph.node_types) == REQUIRED_NODE_TYPES
    assert set(subgraph.edge_types) == set(REQUIRED_EDGE_TYPES)
    assert subgraph["patient"].x.shape == (1, 4)
    assert subgraph[EDGE_PATIENT_DIAGNOSIS].edge_index.shape == (2, 2)
    assert subgraph[EDGE_PATIENT_MEDICATION].edge_index.shape == (2, 2)


def test_future_prescriptions_excluded_from_graph(tmp_path) -> None:
    import shutil
    from pathlib import Path
    import pandas as pd

    src = Path("data/raw/synthetic")
    dst = tmp_path / "synthetic"
    shutil.copytree(src, dst)

    baseline = build_branch_b_graphs(cfg=GraphConfig(task_name="readmission_30d", data_source="synthetic"))
    target_hadm = int(baseline.splits["test"].hadm_ids[0])

    rx_path = dst / "PRESCRIPTIONS.csv"
    rx_df = pd.read_csv(rx_path)
    adm_df = pd.read_csv(dst / "ADMISSIONS.csv")
    chosen_adm = adm_df[adm_df["HADM_ID"].astype(int) == target_hadm].iloc[0]
    disch = pd.to_datetime(chosen_adm["DISCHTIME"])

    future_row = dict(rx_df.iloc[0])
    future_row["ROW_ID"] = int(rx_df["ROW_ID"].max()) + 999
    future_row["SUBJECT_ID"] = int(chosen_adm["SUBJECT_ID"])
    future_row["HADM_ID"] = target_hadm
    future_row["STARTDATE"] = (disch + pd.Timedelta(days=5)).strftime("%Y-%m-%d %H:%M:%S")
    future_row["ENDDATE"] = (disch + pd.Timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
    future_row["DRUG"] = "SynthContrastAgent 50ml"
    future_row["IS_HISTORICAL"] = False
    pd.concat([rx_df, pd.DataFrame([future_row])], ignore_index=True).to_csv(rx_path, index=False)

    ds = build_branch_b_graphs(
        cfg=GraphConfig(task_name="readmission_30d", data_source="synthetic"),
        source_dir=dst,
    )
    assert ds.leakage_audit["gatekeeper_audit"]["rejected_post_or_at_index_rows"]["prescriptions"] == 1
    hadm_ctx = next(
        c for c in ds.splits["test"].patient_contexts if c["hadm_id"] == target_hadm
    )
    assert 7 not in hadm_ctx["target_ingredient_ids"]
    assert 7 not in hadm_ctx["historical_ingredient_ids"]
