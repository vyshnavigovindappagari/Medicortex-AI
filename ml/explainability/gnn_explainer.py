"""Heterogeneous GNNExplainer for Branch B GraphSAGE + BPR medication ranking."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ml.branch_b_medication.config import (
    CONTRAINDICATIONS_SAMPLE_PATH,
    DRUGBANK_SAMPLE_PATH,
    GraphConfig,
)
from ml.branch_b_medication.graph_builder import (
    EDGE_DIAGNOSIS_MEDICATION,
    EDGE_PATIENT_DIAGNOSIS,
    EDGE_PATIENT_MEDICATION,
    HeteroGraphDataset,
    build_branch_b_graphs,
    build_inductive_patient_subgraph,
)
from ml.branch_b_medication.graphsage_bpr import (
    HeteroGraphSAGEBPR,
    load_graphsage_bpr_checkpoint,
)
from ml.branch_b_medication.pipeline import MedicationRecommendationPipeline
from ml.branch_b_medication.safety_screener import PatientClinicalState, SafetyScreener

from .config import (
    BRANCH_B_ARTIFACTS_DIR,
    GNN_EXPLAINER_DIR,
    GnnExplainerConfig,
    PHASE_8_VERSION,
)
from .narrative import build_gnn_narrative


def _weighted_sage_forward(
    conv: Any,
    x_src: torch.Tensor,
    x_dst: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
) -> torch.Tensor:
    """Weighted-mean SAGEConv forward equivalent to unmasked PyG SAGEConv(aggr='mean')."""
    if edge_index.numel() == 0:
        return conv.lin_r(x_dst)
    msg = conv.lin_l(x_src[edge_index[0]]) * edge_weight.unsqueeze(-1)
    agg = torch.zeros(x_dst.shape[0], msg.shape[1], dtype=msg.dtype, device=msg.device)
    agg.index_add_(0, edge_index[1], msg)
    deg = torch.zeros(x_dst.shape[0], dtype=msg.dtype, device=msg.device)
    deg.index_add_(0, edge_index[1], edge_weight)
    return agg / deg.clamp(min=1e-9).unsqueeze(-1) + conv.lin_r(x_dst)


def _masked_encode_score(
    model: HeteroGraphSAGEBPR,
    x_dict: dict[str, torch.Tensor],
    edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
    edge_weights: dict[tuple[str, str, str], torch.Tensor],
    node_masks: dict[str, torch.Tensor],
    target_med_idx: int,
) -> torch.Tensor:
    """Compute target candidate BPR score s_ui under soft node-feature and edge masks."""
    x_pat = x_dict["patient"] * node_masks["patient"]
    x_diag = x_dict["diagnosis"] * node_masks["diagnosis"]
    x_med = x_dict["medication"] * node_masks["medication"]

    h = {
        "patient": F.relu(model.patient_proj(x_pat)),
        "diagnosis": F.relu(model.diagnosis_proj(x_diag)),
        "medication": F.relu(model.medication_proj(x_med)),
    }

    ei_pd = edge_index_dict[EDGE_PATIENT_DIAGNOSIS]
    ei_pm = edge_index_dict[EDGE_PATIENT_MEDICATION]
    ei_dm = edge_index_dict[EDGE_DIAGNOSIS_MEDICATION]

    w_pd = edge_weights[EDGE_PATIENT_DIAGNOSIS]
    w_pm = edge_weights[EDGE_PATIENT_MEDICATION]
    w_dm = edge_weights[EDGE_DIAGNOSIS_MEDICATION]

    for layer_idx, layer in enumerate(model.layers):
        xp, xd, xm = h["patient"], h["diagnosis"], h["medication"]

        pat_parts = [layer.self_pat(xp)]
        if ei_pd.numel() > 0:
            pat_parts.append(_weighted_sage_forward(layer.conv_diag_pat, xd, xp, ei_pd.flip(0), w_pd))
        if ei_pm.numel() > 0:
            pat_parts.append(_weighted_sage_forward(layer.conv_med_pat, xm, xp, ei_pm.flip(0), w_pm))
        out_pat = torch.stack(pat_parts, dim=0).mean(dim=0)

        diag_parts = [layer.self_diag(xd)]
        if ei_pd.numel() > 0:
            diag_parts.append(_weighted_sage_forward(layer.conv_pat_diag, xp, xd, ei_pd, w_pd))
        if ei_dm.numel() > 0:
            diag_parts.append(_weighted_sage_forward(layer.conv_med_diag, xm, xd, ei_dm.flip(0), w_dm))
        out_diag = torch.stack(diag_parts, dim=0).mean(dim=0)

        med_parts = [layer.self_med(xm)]
        if ei_pm.numel() > 0:
            med_parts.append(_weighted_sage_forward(layer.conv_pat_med, xp, xm, ei_pm, w_pm))
        if ei_dm.numel() > 0:
            med_parts.append(_weighted_sage_forward(layer.conv_diag_med, xd, xm, ei_dm, w_dm))
        out_med = torch.stack(med_parts, dim=0).mean(dim=0)

        h = {"patient": out_pat, "diagnosis": out_diag, "medication": out_med}
        if layer_idx < len(model.layers) - 1:
            h = {k: F.relu(v) for k, v in h.items()}

    return (h["patient"][0] * h["medication"][target_med_idx]).sum()


def explain_candidate_for_patient(
    model: HeteroGraphSAGEBPR,
    *,
    diagnoses_icd: list[str],
    historical_ingredient_ids: list[int],
    diagnosis_vocab: dict[str, int],
    medication_vocab: dict[int, int],
    medication_catalog: list[dict[str, Any]],
    diag_med_edge_index: torch.Tensor,
    target_ingredient_id: int,
    patient_age: float | None = 60.0,
    gender: str | None = None,
    is_age_89_plus: bool = False,
    cfg: GnnExplainerConfig | None = None,
) -> dict[str, Any]:
    """Run GNNExplainer edge & feature mask optimization for a patient-candidate pair."""
    g_cfg = cfg or GnnExplainerConfig()
    torch.manual_seed(g_cfg.random_seed)
    np.random.seed(g_cfg.random_seed)

    target_med_idx = medication_vocab[int(target_ingredient_id)]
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
    # Freeze all model weights permanently during explanation optimization
    saved_requires_grad = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    try:
        with torch.no_grad():
            h_orig = model.encode(subgraph.x_dict, subgraph.edge_index_dict)
            orig_score = float((h_orig["patient"][0] * h_orig["medication"][target_med_idx]).sum().item())

        edge_logits: dict[tuple[str, str, str], torch.nn.Parameter] = {}
        for rel in (EDGE_PATIENT_DIAGNOSIS, EDGE_PATIENT_MEDICATION, EDGE_DIAGNOSIS_MEDICATION):
            n_edges = int(subgraph[rel].edge_index.shape[1])
            init_val = torch.randn(n_edges) * 0.1 + 1.0 if n_edges > 0 else torch.zeros(0)
            edge_logits[rel] = torch.nn.Parameter(init_val)

        node_feat_logits = {
            "patient": torch.nn.Parameter(torch.ones_like(subgraph["patient"].x) * 1.0),
            "diagnosis": torch.nn.Parameter(torch.ones(1, subgraph["diagnosis"].x.shape[1]) * 1.0),
            "medication": torch.nn.Parameter(torch.ones(1, subgraph["medication"].x.shape[1]) * 1.0),
        }

        params = [p for p in [*edge_logits.values(), *node_feat_logits.values()] if p.numel() > 0]
        optimizer = torch.optim.Adam(params, lr=g_cfg.learning_rate)

        eps = 1e-7
        for _ in range(g_cfg.epochs):
            optimizer.zero_grad()
            ew = {rel: torch.sigmoid(p) for rel, p in edge_logits.items()}
            nm = {k: torch.sigmoid(p) for k, p in node_feat_logits.items()}

            pred_score = _masked_encode_score(
                model, subgraph.x_dict, subgraph.edge_index_dict, ew, nm, target_med_idx
            )
            # Fidelity to factual model prediction + sparsity & low-entropy mask regularization
            fidelity_loss = (pred_score - orig_score) ** 2
            size_reg = torch.tensor(0.0)
            ent_reg = torch.tensor(0.0)
            for w in ew.values():
                if w.numel() > 0:
                    size_reg = size_reg + g_cfg.edge_size_reg * w.mean()
                    wc = w.clamp(eps, 1.0 - eps)
                    ent_reg = ent_reg + g_cfg.edge_ent_reg * (
                        -wc * torch.log(wc) - (1.0 - wc) * torch.log(1.0 - wc)
                    ).mean()
            for m in nm.values():
                size_reg = size_reg + g_cfg.node_feat_size_reg * m.mean()

            loss = fidelity_loss + size_reg + ent_reg
            loss.backward()
            optimizer.step()

        # Verify original model prediction remains completely unchanged
        with torch.no_grad():
            h_after = model.encode(subgraph.x_dict, subgraph.edge_index_dict)
            score_after = float((h_after["patient"][0] * h_after["medication"][target_med_idx]).sum().item())

        inv_to_diag = {idx: code for code, idx in diagnosis_vocab.items()}
        inv_to_med = {medication_vocab[int(item["ingredient_id"])]: item for item in medication_catalog}

        edge_attributions: list[dict[str, Any]] = []
        edge_masks_np: dict[tuple[str, str, str], np.ndarray] = {}
        for rel in (EDGE_PATIENT_DIAGNOSIS, EDGE_PATIENT_MEDICATION, EDGE_DIAGNOSIS_MEDICATION):
            ei = subgraph[rel].edge_index
            w = torch.sigmoid(edge_logits[rel]).detach().numpy()
            edge_masks_np[rel] = w
            for e_idx in range(int(ei.shape[1])):
                u_i = int(ei[0, e_idx].item())
                v_i = int(ei[1, e_idx].item())
                if rel == EDGE_PATIENT_DIAGNOSIS:
                    src_label = "patient"
                    dst_label = f"diagnosis:{inv_to_diag.get(v_i, str(v_i))}"
                elif rel == EDGE_PATIENT_MEDICATION:
                    src_label = "patient"
                    dst_meta = inv_to_med[v_i]
                    dst_label = f"medication:{dst_meta['ingredient_name']} (id={dst_meta['ingredient_id']})"
                else:
                    src_label = f"diagnosis:{inv_to_diag.get(u_i, str(u_i))}"
                    dst_meta = inv_to_med[v_i]
                    dst_label = f"medication:{dst_meta['ingredient_name']} (id={dst_meta['ingredient_id']})"
                edge_attributions.append(
                    {
                        "edge_type": list(rel),
                        "edge_index_in_relation": e_idx,
                        "source": src_label,
                        "target": dst_label,
                        "importance": float(w[e_idx]),
                    }
                )

        edge_attributions.sort(key=lambda r: -r["importance"])
        top_edges = edge_attributions[: g_cfg.top_k_edges]

        # Faithfulness deletion probe: drop top-K attributed edges and measure score shift
        with torch.no_grad():
            drop_weights = {
                rel: torch.ones(int(subgraph[rel].edge_index.shape[1]))
                for rel in (EDGE_PATIENT_DIAGNOSIS, EDGE_PATIENT_MEDICATION, EDGE_DIAGNOSIS_MEDICATION)
            }
            for item in top_edges[: min(3, len(top_edges))]:
                rel = tuple(item["edge_type"])
                drop_weights[rel][int(item["edge_index_in_relation"])] = 0.0
            full_masks = {k: torch.ones_like(v) for k, v in subgraph.x_dict.items()}
            masked_drop_score = float(
                _masked_encode_score(
                    model,
                    subgraph.x_dict,
                    subgraph.edge_index_dict,
                    drop_weights,
                    full_masks,
                    target_med_idx,
                ).item()
            )

        pat_feat_names = ["bias", "age_scaled", "gender_is_female", "is_age_89_plus"]
        pat_feat_mask = torch.sigmoid(node_feat_logits["patient"]).detach().squeeze(0).tolist()
        patient_feature_importances = [
            {"feature_name": fname, "importance": float(imp)}
            for fname, imp in zip(pat_feat_names, pat_feat_mask)
        ]
        patient_feature_importances.sort(key=lambda r: -r["importance"])

        target_meta = inv_to_med[target_med_idx]
        gnn_narr = build_gnn_narrative(
            target_ingredient_name=str(target_meta["ingredient_name"]),
            target_ingredient_id=int(target_meta["ingredient_id"]),
            bpr_score=orig_score,
            top_graph_relationships=top_edges,
            patient_feature_importances=patient_feature_importances,
            top_edge_deletion_abs_delta=abs(orig_score - masked_drop_score),
        )
        return {
            "explainer": "HeteroGNNExplainer",
            "target_ingredient_id": int(target_meta["ingredient_id"]),
            "target_ingredient_name": str(target_meta["ingredient_name"]),
            "original_bpr_score": orig_score,
            "score_after_xai": score_after,
            "prediction_invariance_diff": abs(orig_score - score_after),
            "top_edge_deletion_score": masked_drop_score,
            "top_edge_deletion_abs_delta": abs(orig_score - masked_drop_score),
            "top_graph_relationships": top_edges,
            "patient_feature_importances": patient_feature_importances,
            "narrative": gnn_narr,
        }
    finally:
        for p, prev in zip(model.parameters(), saved_requires_grad):
            p.requires_grad_(prev)


def explain_branch_b_test_cohort(
    *,
    dataset: HeteroGraphDataset | None = None,
    checkpoint_path: Path = BRANCH_B_ARTIFACTS_DIR / "graphsage_bpr.pt",
    output_dir: Path = GNN_EXPLAINER_DIR,
    cfg: GnnExplainerConfig | None = None,
    safety_screener: SafetyScreener | None = None,
    max_patients: int | None = None,
) -> dict[str, Any]:
    """Explain held-out test medication rankings with GraphSAGE+BPR while preserving safety."""
    g_cfg = cfg or GnnExplainerConfig()
    model, bundle = load_graphsage_bpr_checkpoint(checkpoint_path)
    ds = dataset or build_branch_b_graphs(
        cfg=GraphConfig(
            task_name=str(bundle.get("task_name", "readmission_30d")),
            data_source=str(bundle.get("data_source", "synthetic")),
        ),
        drugbank_path=DRUGBANK_SAMPLE_PATH,
        contraindications_path=CONTRAINDICATIONS_SAMPLE_PATH,
    )
    screener = (
        safety_screener
        if safety_screener is not None
        else SafetyScreener.from_synthetic_reference_csvs()
    )
    pipeline = MedicationRecommendationPipeline(
        checkpoint_path=checkpoint_path,
        safety_screener=screener,
    )

    test_bundle = ds.splits["test"]
    contexts = test_bundle.patient_contexts
    if max_patients is not None:
        contexts = contexts[:max_patients]

    patient_explanations: list[dict[str, Any]] = []
    deletion_deltas: list[float] = []
    max_pred_diff = 0.0

    for ctx in contexts:
        hist_ings = [int(x) for x in ctx["historical_ingredient_ids"]]
        diags = list(ctx["diagnoses_icd"])
        state = PatientClinicalState(
            active_ingredient_ids=hist_ings,
            known_allergy_classes=[],
            diagnoses_icd=diags,
            labs={"creatinine": ctx.get("creatinine"), "inr": ctx.get("inr")},
            candidate_dose_mg=None,
            candidate_route=ctx["observed_routes"][0] if ctx.get("observed_routes") else None,
        )
        rec = pipeline.recommend_candidates(
            diagnoses_icd=diags,
            historical_ingredient_ids=hist_ings,
            patient_state=state,
            patient_age=ctx.get("age_at_admission"),
            gender=ctx.get("gender"),
            is_age_89_plus=bool(ctx.get("is_age_89_plus", False)),
            top_k=3,
        )

        # Explain top-ranked candidate regardless of safety bucket, NEVER altering safety decision
        top_cand = rec["all_screened_candidates"][0]
        gnn_exp = explain_candidate_for_patient(
            model,
            diagnoses_icd=diags,
            historical_ingredient_ids=hist_ings,
            diagnosis_vocab=bundle["diagnosis_vocab"],
            medication_vocab=bundle["medication_vocab"],
            medication_catalog=bundle["medication_catalog"],
            diag_med_edge_index=bundle["diag_med_edge_index"],
            target_ingredient_id=int(top_cand["candidate_ingredient_id"]),
            patient_age=ctx.get("age_at_admission"),
            gender=ctx.get("gender"),
            is_age_89_plus=bool(ctx.get("is_age_89_plus", False)),
            cfg=g_cfg,
        )
        max_pred_diff = max(max_pred_diff, gnn_exp["prediction_invariance_diff"])
        deletion_deltas.append(gnn_exp["top_edge_deletion_abs_delta"])

        patient_explanations.append(
            {
                "subject_id": int(ctx["subject_id"]),
                "hadm_id": int(ctx["hadm_id"]),
                "split_group": "test",
                "candidate_explained": {
                    "ingredient_id": top_cand["candidate_ingredient_id"],
                    "ingredient_name": top_cand["candidate_ingredient_name"],
                    "rank": top_cand["candidate_rank"],
                    "bpr_score": top_cand["model_score"],
                },
                "graph_explanation": gnn_exp,
                "safety_decision_preserved": {
                    "ddi_status": top_cand["ddi_status"],
                    "contraindication_status": top_cand["contraindication_status"],
                    "final_eligibility_decision": top_cand["final_eligibility_decision"],
                    "is_eligible": top_cand["is_eligible"],
                    "missing_clinical_information": top_cand["missing_clinical_information"],
                    "overridden_by_xai": False,
                },
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "test_graph_explanations.json"
    summary_path = output_dir / "summary.json"

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase_8_version": PHASE_8_VERSION,
        "explainer": "HeteroGNNExplainer",
        "task_name": ds.task_name,
        "data_source": ds.data_source,
        "is_synthetic": ds.is_synthetic,
        "is_synthetic_rules": screener.is_synthetic_rules,
        "target_medication_edges_masked": True,
        "prediction_invariance_max_diff": max_pred_diff,
        "mean_top_edge_deletion_delta": float(np.mean(deletion_deltas)) if deletion_deltas else 0.0,
        "patient_explanations": patient_explanations,
    }
    summary = {
        "generated_at_utc": payload["generated_at_utc"],
        "phase_8_version": PHASE_8_VERSION,
        "task_name": ds.task_name,
        "is_synthetic": ds.is_synthetic,
        "explained_admissions": len(patient_explanations),
        "prediction_invariance_max_diff": max_pred_diff,
        "mean_top_edge_deletion_delta": payload["mean_top_edge_deletion_delta"],
        "safety_decisions_overridden": 0,
        "artifacts": {
            "test_graph_explanations_json": str(out_path),
            "summary_json": str(summary_path),
        },
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return {
        "patient_explanations": patient_explanations,
        "prediction_invariance_max_diff": max_pred_diff,
        "mean_top_edge_deletion_delta": payload["mean_top_edge_deletion_delta"],
        "artifacts": summary["artifacts"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate GNNExplainer graph explanations for Branch B.")
    parser.add_argument("--checkpoint", type=Path, default=BRANCH_B_ARTIFACTS_DIR / "graphsage_bpr.pt")
    parser.add_argument("--output-dir", type=Path, default=GNN_EXPLAINER_DIR)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args(argv)

    res = explain_branch_b_test_cohort(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        cfg=GnnExplainerConfig(epochs=args.epochs),
    )
    print(
        f"[GNNExplainer] admissions={len(res['patient_explanations'])} | "
        f"mean_deletion_delta={res['mean_top_edge_deletion_delta']:.4f} | "
        f"invariance_diff={res['prediction_invariance_max_diff']:.2e}"
    )
    return 0


if __name__ == "__main__":
    from ml.explainability.gnn_explainer import main as _pkg_main

    raise SystemExit(_pkg_main())
