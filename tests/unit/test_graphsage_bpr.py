"""Unit tests for Phase 7 Branch B GraphSAGE encoder, BPR sampling, and checkpointing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ml.branch_b_medication.config import GraphConfig, GraphSageBprConfig
from ml.branch_b_medication.graph_builder import EDGE_PATIENT_MEDICATION, build_branch_b_graphs
from ml.branch_b_medication.graphsage_bpr import (
    HeteroGraphSAGEBPR,
    bpr_pairwise_loss,
    load_graphsage_bpr_checkpoint,
    predict_for_unseen_patient,
    sample_bpr_triplets,
    train_graphsage_bpr,
)


def test_bpr_triplet_sampling_avoids_positives_and_observed() -> None:
    targets = [(0, 1), (0, 2), (1, 3)]
    observed = [(0, 0), (1, 4)]
    rng = np.random.default_rng(42)
    u, pos, neg = sample_bpr_triplets(targets, observed, num_medications=8, negatives_per_positive=2, rng=rng)

    assert len(u) == len(pos) == len(neg) > 0
    known = {0: {0, 1, 2}, 1: {3, 4}}
    for ui, pi, ni in zip(u.tolist(), pos.tolist(), neg.tolist()):
        assert pi in known[ui]
        assert ni not in known[ui]

    loss = bpr_pairwise_loss(torch.tensor([1.5, 0.8]), torch.tensor([0.1, -0.3]))
    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0


def test_graphsage_bpr_training_reproducibility_and_checkpoint_loading(tmp_path: Path) -> None:
    ds = build_branch_b_graphs(cfg=GraphConfig(task_name="readmission_30d", data_source="synthetic"))
    m_cfg = GraphSageBprConfig(hidden_dim=16, embedding_dim=16, num_layers=2, epochs=12, random_seed=42)

    r1 = train_graphsage_bpr(ds, cfg=m_cfg, output_root=tmp_path / "run1")
    r2 = train_graphsage_bpr(ds, cfg=m_cfg, output_root=tmp_path / "run2")

    assert np.isfinite(r1["training_report"]["final_train_bpr_loss"])
    assert Path(r1["checkpoint_path"]).is_file()
    for path_str in r1["checkpoint_metadata"]["artifacts"].values():
        assert Path(path_str).is_file()

    tr_data = ds.splits["train"].data
    with torch.no_grad():
        h1 = r1["model"].encode(tr_data.x_dict, tr_data.edge_index_dict)
        h2 = r2["model"].encode(tr_data.x_dict, tr_data.edge_index_dict)

    assert h1["patient"].shape[1] == 16
    assert h1["medication"].shape == (len(ds.medication_vocab), 16)
    torch.testing.assert_close(h1["patient"], h2["patient"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h1["medication"], h2["medication"], rtol=1e-5, atol=1e-5)

    # Checkpoint reloads cleanly and scores unseen patient identically without retraining
    reloaded, payload = load_graphsage_bpr_checkpoint(Path(r1["checkpoint_path"]))
    preds_mem = predict_for_unseen_patient(
        r1["model"],
        diagnoses_icd=["4019", "42731"],
        historical_ingredient_ids=[1],
        diagnosis_vocab=ds.diagnosis_vocab,
        medication_vocab=ds.medication_vocab,
        medication_catalog=ds.medication_catalog,
        diag_med_edge_index=ds.diag_med_edge_index,
    )
    preds_disk = predict_for_unseen_patient(
        reloaded,
        diagnoses_icd=["4019", "42731"],
        historical_ingredient_ids=[1],
        diagnosis_vocab=payload["diagnosis_vocab"],
        medication_vocab=payload["medication_vocab"],
        medication_catalog=payload["medication_catalog"],
        diag_med_edge_index=payload["diag_med_edge_index"],
    )
    assert len(preds_disk) == len(ds.medication_vocab)
    for a, b in zip(preds_mem, preds_disk):
        assert a["ingredient_id"] == b["ingredient_id"]
        assert a["bpr_score"] == pytest.approx(b["bpr_score"], abs=1e-6)
