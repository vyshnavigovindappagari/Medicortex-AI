"""Inductive Heterogeneous GraphSAGE + Bayesian Personalized Ranking (BPR) for Branch B."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    BRANCH_B_ARTIFACTS_DIR,
    BRANCH_B_VERSION,
    CONTRAINDICATIONS_SAMPLE_PATH,
    DRUGBANK_SAMPLE_PATH,
    GraphConfig,
    GraphSageBprConfig,
)
from .graph_builder import (
    EDGE_DIAGNOSIS_MEDICATION,
    EDGE_PATIENT_DIAGNOSIS,
    EDGE_PATIENT_MEDICATION,
    HeteroGraphDataset,
    build_branch_b_graphs,
    build_inductive_patient_subgraph,
)


class _HeteroSageLayer(nn.Module):
    """Single heterogeneous GraphSAGE layer using mean aggregation per relation."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        from torch_geometric.nn import SAGEConv

        # Forward canonical relations
        self.conv_pat_diag = SAGEConv((in_dim, in_dim), out_dim, aggr="mean")
        self.conv_pat_med = SAGEConv((in_dim, in_dim), out_dim, aggr="mean")
        self.conv_diag_med = SAGEConv((in_dim, in_dim), out_dim, aggr="mean")

        # Inductive reverse aggregation so patient nodes aggregate their diagnoses & historical meds
        self.conv_diag_pat = SAGEConv((in_dim, in_dim), out_dim, aggr="mean")
        self.conv_med_pat = SAGEConv((in_dim, in_dim), out_dim, aggr="mean")
        self.conv_med_diag = SAGEConv((in_dim, in_dim), out_dim, aggr="mean")

        self.self_pat = nn.Linear(in_dim, out_dim)
        self.self_diag = nn.Linear(in_dim, out_dim)
        self.self_med = nn.Linear(in_dim, out_dim)

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        x_pat = x_dict["patient"]
        x_diag = x_dict["diagnosis"]
        x_med = x_dict["medication"]

        ei_pd = edge_index_dict[EDGE_PATIENT_DIAGNOSIS]
        ei_pm = edge_index_dict[EDGE_PATIENT_MEDICATION]
        ei_dm = edge_index_dict[EDGE_DIAGNOSIS_MEDICATION]

        # Patient updates: self + incoming from diagnoses + incoming from historical meds
        pat_parts = [self.self_pat(x_pat)]
        if ei_pd.numel() > 0:
            pat_parts.append(self.conv_diag_pat((x_diag, x_pat), ei_pd.flip(0)))
        if ei_pm.numel() > 0:
            pat_parts.append(self.conv_med_pat((x_med, x_pat), ei_pm.flip(0)))
        out_pat = torch.stack(pat_parts, dim=0).mean(dim=0)

        # Diagnosis updates: self + incoming from patients + incoming from associated meds
        diag_parts = [self.self_diag(x_diag)]
        if ei_pd.numel() > 0:
            diag_parts.append(self.conv_pat_diag((x_pat, x_diag), ei_pd))
        if ei_dm.numel() > 0:
            diag_parts.append(self.conv_med_diag((x_med, x_diag), ei_dm.flip(0)))
        out_diag = torch.stack(diag_parts, dim=0).mean(dim=0)

        # Medication updates: self + incoming from patients + incoming from diagnoses
        med_parts = [self.self_med(x_med)]
        if ei_pm.numel() > 0:
            med_parts.append(self.conv_pat_med((x_pat, x_med), ei_pm))
        if ei_dm.numel() > 0:
            med_parts.append(self.conv_diag_med((x_diag, x_med), ei_dm))
        out_med = torch.stack(med_parts, dim=0).mean(dim=0)

        return {"patient": out_pat, "diagnosis": out_diag, "medication": out_med}


class HeteroGraphSAGEBPR(nn.Module):
    """Multi-layer inductive GraphSAGE encoder scored with BPR inner products s_ui = h_u^T h_i."""

    def __init__(
        self,
        *,
        patient_in_dim: int,
        num_diagnoses: int,
        num_medications: int,
        hidden_dim: int = 64,
        embedding_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")

        self.patient_proj = nn.Linear(patient_in_dim, hidden_dim)
        self.diagnosis_proj = nn.Linear(num_diagnoses, hidden_dim)
        self.medication_proj = nn.Linear(num_medications, hidden_dim)

        self.layers = nn.ModuleList()
        for layer_idx in range(num_layers):
            in_d = hidden_dim
            out_d = embedding_dim if layer_idx == num_layers - 1 else hidden_dim
            self.layers.append(_HeteroSageLayer(in_d, out_d))

        self.dropout = dropout
        self.embedding_dim = embedding_dim

    def encode(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute node embeddings without requiring patient retraining."""
        h = {
            "patient": F.relu(self.patient_proj(x_dict["patient"])),
            "diagnosis": F.relu(self.diagnosis_proj(x_dict["diagnosis"])),
            "medication": F.relu(self.medication_proj(x_dict["medication"])),
        }
        for idx, layer in enumerate(self.layers):
            h = layer(h, edge_index_dict)
            if idx < len(self.layers) - 1:
                h = {k: F.dropout(F.relu(v), p=self.dropout, training=self.training) for k, v in h.items()}
        return h

    def score_all(
        self,
        h_patient: torch.Tensor,
        h_medication: torch.Tensor,
    ) -> torch.Tensor:
        """Compute s_ui = h_u^T h_i across all medications for each patient."""
        return torch.matmul(h_patient, h_medication.T)


def bpr_pairwise_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    """Bayesian Personalized Ranking loss: -mean(log(sigmoid(s_ui - s_uj)))."""
    return -F.logsigmoid(pos_scores - neg_scores).mean()


def sample_bpr_triplets(
    target_edges: list[tuple[int, int]],
    observed_edges: list[tuple[int, int]],
    num_medications: int,
    *,
    negatives_per_positive: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample valid (u, pos_i, neg_j) BPR triplets avoiding positive & historical items as negatives."""
    if not target_edges:
        raise ValueError("Cannot sample BPR triplets: target_edges is empty.")

    known_by_u: dict[int, set[int]] = {}
    for u, i in target_edges:
        known_by_u.setdefault(int(u), set()).add(int(i))
    for u, i in observed_edges:
        known_by_u.setdefault(int(u), set()).add(int(i))

    all_meds = set(range(num_medications))
    u_list: list[int] = []
    pos_list: list[int] = []
    neg_list: list[int] = []

    for u, pos_i in target_edges:
        excluded = known_by_u.get(int(u), set())
        neg_pool = sorted(all_meds - excluded)
        if not neg_pool:
            continue
        k = min(negatives_per_positive, len(neg_pool))
        sampled_negs = rng.choice(neg_pool, size=k, replace=False)
        for neg_j in sampled_negs:
            u_list.append(int(u))
            pos_list.append(int(pos_i))
            neg_list.append(int(neg_j))

    if not u_list:
        raise ValueError("No valid negative medication candidates available for BPR sampling.")

    return (
        torch.tensor(u_list, dtype=torch.long),
        torch.tensor(pos_list, dtype=torch.long),
        torch.tensor(neg_list, dtype=torch.long),
    )


def train_graphsage_bpr(
    dataset: HeteroGraphDataset,
    *,
    cfg: GraphSageBprConfig | None = None,
    output_root: Path = BRANCH_B_ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Train inductive GraphSAGE + BPR on training graph with strict target masking & val monitoring."""
    m_cfg = cfg or GraphSageBprConfig()
    torch.manual_seed(m_cfg.random_seed)
    np.random.seed(m_cfg.random_seed)
    rng = np.random.default_rng(m_cfg.random_seed)

    train_bundle = dataset.splits["train"]
    val_bundle = dataset.splits["val"]

    train_data = train_bundle.data
    val_data = val_bundle.data

    # Extract observed edges on train/val to guarantee BPR negative sampler excludes observed items
    tr_obs_ei = train_data[EDGE_PATIENT_MEDICATION].edge_index
    tr_obs_pairs = [
        (int(tr_obs_ei[0, k].item()), int(tr_obs_ei[1, k].item()))
        for k in range(tr_obs_ei.shape[1])
    ]
    va_obs_ei = val_data[EDGE_PATIENT_MEDICATION].edge_index
    va_obs_pairs = [
        (int(va_obs_ei[0, k].item()), int(va_obs_ei[1, k].item()))
        for k in range(va_obs_ei.shape[1])
    ]

    model = HeteroGraphSAGEBPR(
        patient_in_dim=int(train_data["patient"].x.shape[1]),
        num_diagnoses=len(dataset.diagnosis_vocab),
        num_medications=len(dataset.medication_vocab),
        hidden_dim=m_cfg.hidden_dim,
        embedding_dim=m_cfg.embedding_dim,
        num_layers=m_cfg.num_layers,
        dropout=m_cfg.dropout,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=m_cfg.learning_rate,
        weight_decay=m_cfg.weight_decay,
    )

    val_triplets: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    if val_bundle.target_edges:
        val_rng = np.random.default_rng(m_cfg.random_seed + 1)
        val_triplets = sample_bpr_triplets(
            val_bundle.target_edges,
            va_obs_pairs,
            len(dataset.medication_vocab),
            negatives_per_positive=m_cfg.negatives_per_positive,
            rng=val_rng,
        )

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, m_cfg.epochs + 1):
        model.train()
        u_idx, pos_idx, neg_idx = sample_bpr_triplets(
            train_bundle.target_edges,
            tr_obs_pairs,
            len(dataset.medication_vocab),
            negatives_per_positive=m_cfg.negatives_per_positive,
            rng=rng,
        )

        optimizer.zero_grad()
        h = model.encode(train_data.x_dict, train_data.edge_index_dict)
        h_u = h["patient"][u_idx]
        h_pos = h["medication"][pos_idx]
        h_neg = h["medication"][neg_idx]

        pos_scores = (h_u * h_pos).sum(dim=-1)
        neg_scores = (h_u * h_neg).sum(dim=-1)
        loss = bpr_pairwise_loss(pos_scores, neg_scores)
        loss.backward()
        optimizer.step()

        train_loss_val = float(loss.item())
        val_loss_val: float | None = None
        if val_triplets is not None:
            model.eval()
            with torch.no_grad():
                vh = model.encode(val_data.x_dict, val_data.edge_index_dict)
                vu, vp, vn = val_triplets
                v_pos = (vh["patient"][vu] * vh["medication"][vp]).sum(dim=-1)
                v_neg = (vh["patient"][vu] * vh["medication"][vn]).sum(dim=-1)
                val_loss_val = float(bpr_pairwise_loss(v_pos, v_neg).item())
                if val_loss_val < best_val_loss:
                    best_val_loss = val_loss_val
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        history.append(
            {
                "epoch": epoch,
                "train_bpr_loss": round(train_loss_val, 6),
                "val_bpr_loss": round(val_loss_val, 6) if val_loss_val is not None else None,
            }
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    output_root.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_root / "graphsage_bpr.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": {
                "patient_in_dim": int(train_data["patient"].x.shape[1]),
                "num_diagnoses": len(dataset.diagnosis_vocab),
                "num_medications": len(dataset.medication_vocab),
                "hidden_dim": m_cfg.hidden_dim,
                "embedding_dim": m_cfg.embedding_dim,
                "num_layers": m_cfg.num_layers,
                "dropout": m_cfg.dropout,
            },
            "diagnosis_vocab": dataset.diagnosis_vocab,
            "diagnosis_names": dataset.diagnosis_names,
            "medication_vocab": dataset.medication_vocab,
            "medication_catalog": dataset.medication_catalog,
            "diag_med_edge_index": dataset.diag_med_edge_index.cpu(),
            "task_name": dataset.task_name,
            "data_source": dataset.data_source,
            "is_synthetic": dataset.is_synthetic,
            "branch_b_version": BRANCH_B_VERSION,
        },
        ckpt_path,
    )

    # Save structured JSON artifacts requested by Section 6
    (output_root / "graph_metadata.json").write_text(
        json.dumps(dataset.leakage_audit, indent=2) + "\n", encoding="utf-8"
    )
    (output_root / "medication_vocabulary.json").write_text(
        json.dumps(
            {
                "num_medications": len(dataset.medication_catalog),
                "vocab_ing_id_to_idx": {str(k): v for k, v in dataset.medication_vocab.items()},
                "ingredients": dataset.medication_catalog,
                "notice": "Canonical normalized ingredient nodes only; reference fixtures are synthetic test data.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_root / "diagnosis_vocabulary.json").write_text(
        json.dumps(
            {
                "num_diagnoses": len(dataset.diagnosis_vocab),
                "vocab_icd_to_idx": dataset.diagnosis_vocab,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    model_cfg_dict = {
        "branch_b_version": BRANCH_B_VERSION,
        "task_name": dataset.task_name,
        "encoder": "HeteroGraphSAGE",
        "aggr": "mean",
        "ranking_objective": "BPR (Bayesian Personalized Ranking)",
        "score_function": "dot_product(h_u, h_i)",
        "optimizer": "Adam",
        "learning_rate": m_cfg.learning_rate,
        "weight_decay": m_cfg.weight_decay,
        "hidden_dim": m_cfg.hidden_dim,
        "embedding_dim": m_cfg.embedding_dim,
        "num_layers": m_cfg.num_layers,
        "dropout": m_cfg.dropout,
        "epochs": m_cfg.epochs,
        "negatives_per_positive": m_cfg.negatives_per_positive,
        "random_seed": m_cfg.random_seed,
    }
    (output_root / "model_config.json").write_text(
        json.dumps(model_cfg_dict, indent=2) + "\n", encoding="utf-8"
    )
    training_report = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "branch_b_version": BRANCH_B_VERSION,
        "task_name": dataset.task_name,
        "data_source": dataset.data_source,
        "is_synthetic": dataset.is_synthetic,
        "initial_train_bpr_loss": history[0]["train_bpr_loss"],
        "final_train_bpr_loss": history[-1]["train_bpr_loss"],
        "best_val_bpr_loss": round(best_val_loss, 6) if best_state is not None else None,
        "history": history,
        "limitations": [
            "Trained on synthetic development fixtures; not clinically validated."
            if dataset.is_synthetic
            else "Trained on governed MIMIC-IV cohort.",
            "Unobserved medications in BPR are negative samples, never clinically proven inappropriate.",
        ],
    }
    (output_root / "training_report.json").write_text(
        json.dumps(training_report, indent=2) + "\n", encoding="utf-8"
    )
    ckpt_meta = {
        "checkpoint_path": str(ckpt_path),
        "branch_b_version": BRANCH_B_VERSION,
        "task_name": dataset.task_name,
        "data_source": dataset.data_source,
        "is_synthetic": dataset.is_synthetic,
        "artifacts": {
            "checkpoint_pt": str(ckpt_path),
            "graph_metadata_json": str(output_root / "graph_metadata.json"),
            "medication_vocabulary_json": str(output_root / "medication_vocabulary.json"),
            "diagnosis_vocabulary_json": str(output_root / "diagnosis_vocabulary.json"),
            "model_config_json": str(output_root / "model_config.json"),
            "training_report_json": str(output_root / "training_report.json"),
        },
    }
    (output_root / "checkpoint_metadata.json").write_text(
        json.dumps(ckpt_meta, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "model": model,
        "checkpoint_path": str(ckpt_path),
        "training_report": training_report,
        "checkpoint_metadata": ckpt_meta,
    }


def load_graphsage_bpr_checkpoint(checkpoint_path: Path) -> tuple[HeteroGraphSAGEBPR, dict[str, Any]]:
    """Load trained HeteroGraphSAGEBPR model and vocabulary bundle from disk."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    arch = payload["architecture"]
    model = HeteroGraphSAGEBPR(
        patient_in_dim=int(arch["patient_in_dim"]),
        num_diagnoses=int(arch["num_diagnoses"]),
        num_medications=int(arch["num_medications"]),
        hidden_dim=int(arch["hidden_dim"]),
        embedding_dim=int(arch["embedding_dim"]),
        num_layers=int(arch["num_layers"]),
        dropout=float(arch["dropout"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


def predict_for_unseen_patient(
    model: HeteroGraphSAGEBPR,
    *,
    diagnoses_icd: list[str],
    historical_ingredient_ids: list[int],
    diagnosis_vocab: Mapping[str, int],
    medication_vocab: Mapping[int, int],
    medication_catalog: list[dict[str, Any]],
    diag_med_edge_index: Any,
    patient_age: float | None = 60.0,
    gender: str | None = None,
    is_age_89_plus: bool = False,
) -> list[dict[str, Any]]:
    """Run inductive inference for an unseen patient without retraining the encoder."""
    subgraph = build_inductive_patient_subgraph(
        diagnoses_icd=diagnoses_icd,
        historical_ingredient_ids=historical_ingredient_ids,
        diagnosis_vocab=diagnosis_vocab,
        medication_vocab=medication_vocab,
        diag_med_edge_index=diag_med_edge_index,
        patient_age=patient_age,
        gender=gender,
        is_age_89_plus=is_age_89_plus,
    )
    model.eval()
    with torch.no_grad():
        h = model.encode(subgraph.x_dict, subgraph.edge_index_dict)
        scores = model.score_all(h["patient"], h["medication"]).squeeze(0).cpu().numpy()

    idx_to_meta = {medication_vocab[int(item["ingredient_id"])]: item for item in medication_catalog}
    ranked_indices = np.argsort(-scores, kind="mergesort")
    ranked: list[dict[str, Any]] = []
    for rank_pos, med_idx in enumerate(ranked_indices.tolist(), start=1):
        meta = idx_to_meta[int(med_idx)]
        ranked.append(
            {
                "rank": rank_pos,
                "ingredient_id": int(meta["ingredient_id"]),
                "ingredient_name": str(meta["ingredient_name"]),
                "drugbank_id": meta.get("drugbank_id"),
                "rxnorm_cui": meta.get("rxnorm_cui"),
                "bpr_score": float(scores[med_idx]),
            }
        )
    return ranked


def extract_candidate_graph_drivers(
    *,
    diagnoses_icd: list[str],
    historical_ingredient_ids: list[int],
    diagnosis_vocab: Mapping[str, int],
    medication_vocab: Mapping[int, int],
    medication_catalog: list[dict[str, Any]],
    diag_med_edge_index: Any,
    target_ingredient_id: int,
) -> dict[str, Any]:
    """Inspect real subgraph connections linking a patient's diagnoses/meds to a candidate."""
    normalized_diags = [d.strip().upper() for d in diagnoses_icd if d and d.strip()]
    matched_diagnoses = [d for d in normalized_diags if d in diagnosis_vocab]
    unmapped_diagnoses = [d for d in normalized_diags if d not in diagnosis_vocab]

    idx_to_diag = {idx: code for code, idx in diagnosis_vocab.items()}
    ing_id_to_name = {
        int(item["ingredient_id"]): str(item["ingredient_name"])
        for item in medication_catalog
    }

    matched_hist_meds = [
        {"ingredient_id": int(ing_id), "ingredient_name": ing_id_to_name.get(int(ing_id), f"ingredient_{ing_id}")}
        for ing_id in historical_ingredient_ids
        if int(ing_id) in medication_vocab
    ]

    matched_diag_med_links: list[dict[str, Any]] = []
    target_med_idx = medication_vocab.get(int(target_ingredient_id))
    if target_med_idx is not None and diag_med_edge_index is not None and matched_diagnoses:
        patient_diag_indices = {int(diagnosis_vocab[d]) for d in matched_diagnoses}
        if hasattr(diag_med_edge_index, "shape") and int(diag_med_edge_index.shape[1]) > 0:
            src_list = diag_med_edge_index[0].tolist()
            dst_list = diag_med_edge_index[1].tolist()
            seen_codes: set[str] = set()
            for u_idx, v_idx in zip(src_list, dst_list):
                if int(v_idx) == int(target_med_idx) and int(u_idx) in patient_diag_indices:
                    code = idx_to_diag.get(int(u_idx), str(u_idx))
                    if code not in seen_codes:
                        seen_codes.add(code)
                        matched_diag_med_links.append(
                            {"icd_code": code, "target_ingredient_id": int(target_ingredient_id)}
                        )

    return {
        "matched_diagnoses": matched_diagnoses,
        "unmapped_diagnoses": unmapped_diagnoses,
        "matched_historical_medications": matched_hist_meds,
        "matched_diag_med_links": matched_diag_med_links,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Branch B GraphSAGE + BPR medication ranker.")
    parser.add_argument("--task", default="readmission_30d", choices=["readmission_30d", "mortality"])
    parser.add_argument("--source", default="synthetic", choices=["synthetic", "mimic_iv"])
    parser.add_argument("--output-dir", type=Path, default=BRANCH_B_ARTIFACTS_DIR)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args(argv)

    dataset = build_branch_b_graphs(
        cfg=GraphConfig(task_name=args.task, data_source=args.source),
        drugbank_path=DRUGBANK_SAMPLE_PATH,
        contraindications_path=CONTRAINDICATIONS_SAMPLE_PATH,
    )
    res = train_graphsage_bpr(
        dataset,
        cfg=GraphSageBprConfig(epochs=args.epochs),
        output_root=args.output_dir,
    )
    rep = res["training_report"]
    print(
        f"[GraphSAGE+BPR:{args.task}] source={args.source} | "
        f"train_loss={rep['initial_train_bpr_loss']}->{rep['final_train_bpr_loss']} | "
        f"best_val={rep['best_val_bpr_loss']} | saved={res['checkpoint_path']}"
    )
    return 0


if __name__ == "__main__":
    from ml.branch_b_medication.graphsage_bpr import main as _pkg_main

    raise SystemExit(_pkg_main())
