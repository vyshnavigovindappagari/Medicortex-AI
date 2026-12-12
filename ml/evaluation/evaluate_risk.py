"""Branch A clinical risk evaluation, ablations, missing-modality, and subgroup reports."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.branch_a_risk.config import (
    BRANCH_A_ARTIFACTS_DIR,
    BRANCH_A_VERSION,
    ENDPOINTS,
    EVALUATIONS_DIR,
    PREPROCESSING_ARTIFACTS_DIR,
    PROCESSED_DIR,
)
from ml.branch_a_risk.data_loader import EndpointDataset, load_endpoint_dataset
from ml.branch_a_risk.late_fusion_mlp import build_fusion_features, build_late_fusion_network


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute required metrics while safely handling single-class or tiny splits."""
    y_t = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (p >= threshold).astype(np.int64)

    n_total = int(len(y_t))
    n_pos = int((y_t == 1).sum())
    n_neg = int((y_t == 0).sum())
    single_class = len(np.unique(y_t)) < 2

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else None

    if single_class:
        auroc = None
        auprc = None
        undefined_reason = "Only one class present in split; AUROC/AUPRC undefined."
    else:
        auroc = float(roc_auc_score(y_t, p))
        auprc = float(average_precision_score(y_t, p))
        undefined_reason = None

    return {
        "sample_count": n_total,
        "positive_count": n_pos,
        "negative_count": n_neg,
        "threshold": threshold,
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": float(precision_score(y_t, y_pred, zero_division=0)),
        "recall": float(recall_score(y_t, y_pred, zero_division=0)),
        "f1": float(f1_score(y_t, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_t, y_pred)) if not single_class and len(np.unique(y_pred)) > 1 else 0.0,
        "brier_score": float(brier_score_loss(y_t, p)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "undefined_reason": undefined_reason,
    }


def _evaluate_subgroups(
    metadata_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    x_s: np.ndarray | None = None,
    feature_columns: list[str] | None = None,
    min_subgroup_size: int = 10,
) -> dict[str, Any]:
    """Compute subgroup metrics only when sample size and class balance suffice."""
    results: dict[str, Any] = {}
    for col in ("gender_is_female", "is_age_89_plus_flag", "has_icu_stay"):
        if col in metadata_df.columns:
            series = metadata_df[col]
        elif x_s is not None and feature_columns is not None and col in feature_columns:
            series = pd.Series(x_s[:, feature_columns.index(col)])
        else:
            continue
        col_res: dict[str, Any] = {}
        for val in sorted(series.dropna().unique()):
            mask = (series == val).to_numpy(dtype=bool)
            n_sub = int(mask.sum())
            y_sub = y_true[mask]
            if n_sub < min_subgroup_size or len(np.unique(y_sub)) < 2:
                col_res[str(val)] = {
                    "status": "insufficient_sample_size",
                    "sample_count": n_sub,
                    "positive_count": int((y_sub == 1).sum()),
                }
            else:
                col_res[str(val)] = {
                    "status": "evaluated",
                    **compute_classification_metrics(y_sub, y_prob[mask]),
                }
        results[col] = col_res
    return results


def evaluate_endpoint(
    dataset: EndpointDataset,
    *,
    branch_a_dir: Path = BRANCH_A_ARTIFACTS_DIR,
    eval_dir: Path = EVALUATIONS_DIR,
) -> dict[str, Any]:
    """Evaluate LightGBM, optional Bio_ClinicalBERT, Late-Fusion MLP, calibration, and ablations."""
    task_dir = branch_a_dir / dataset.task_name
    pred_dir = task_dir / "predictions"

    lgb_val = pd.read_csv(pred_dir / "lightgbm_val.csv")
    lgb_test = pd.read_csv(pred_dir / "lightgbm_test.csv")
    fus_val = pd.read_csv(pred_dir / "calibrated_val.csv")
    fus_test = pd.read_csv(pred_dir / "calibrated_test.csv")

    bert_val_path = pred_dir / "clinical_bert_val.csv"
    bert_test_path = pred_dir / "clinical_bert_test.csv"
    bert_meta_path = task_dir / "clinical_bert" / "metadata.json"
    has_bert = bert_val_path.is_file() and bert_test_path.is_file() and bert_meta_path.is_file()

    y_val = dataset.val.y
    y_test = dataset.test.y

    # 1. Ablation comparison
    ablation: dict[str, Any] = {
        "lightgbm_only": {
            "status": "evaluated",
            "val": compute_classification_metrics(y_val, lgb_val["p_gbm"].to_numpy()),
            "test": compute_classification_metrics(y_test, lgb_test["p_gbm"].to_numpy()),
        },
        "bio_clinicalbert_only": None,
        "late_fusion_mlp_raw": {
            "status": "evaluated",
            "val": compute_classification_metrics(y_val, fus_val["raw_prob"].to_numpy()),
            "test": compute_classification_metrics(y_test, fus_test["raw_prob"].to_numpy()),
        },
        "late_fusion_mlp_calibrated": {
            "status": "evaluated",
            "val": compute_classification_metrics(y_val, fus_val["p_hat"].to_numpy()),
            "test": compute_classification_metrics(y_test, fus_test["p_hat"].to_numpy()),
        },
    }

    if has_bert:
        b_val = pd.read_csv(bert_val_path)
        b_test = pd.read_csv(bert_test_path)
        b_meta = json.loads(bert_meta_path.read_text(encoding="utf-8"))
        ablation["bio_clinicalbert_only"] = {
            "status": "evaluated" if b_meta.get("genuine_bio_clinicalbert_trained") else "smoke_test_only",
            "genuine_bio_clinicalbert": bool(b_meta.get("genuine_bio_clinicalbert_trained")),
            "val": compute_classification_metrics(y_val, b_val["p_text"].to_numpy()),
            "test": compute_classification_metrics(y_test, b_test["p_text"].to_numpy()),
        }
    else:
        ablation["bio_clinicalbert_only"] = {
            "status": "unavailable",
            "reason": "Bio_ClinicalBERT predictions not generated.",
        }

    # 2. Missing-modality evaluation on test split using saved MLP + calibrator
    ckpt = torch.load(
        task_dir / "late_fusion" / "late_fusion_mlp.pt",
        map_location="cpu",
        weights_only=True,
    )
    mlp = build_late_fusion_network(
        input_dim=int(ckpt["input_dim"]),
        hidden_dims=tuple(ckpt["hidden_dims"]),
        dropout=float(ckpt["dropout"]),
    )
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()
    calibrator = joblib.load(task_dir / "calibration" / "calibrator.joblib")

    text_dim = int(ckpt["text_dim"])
    p_gbm_test = lgb_test["p_gbm"].to_numpy(dtype=np.float64)
    emb_test_path = task_dir / "clinical_bert" / "embeddings_test.npz"
    if emb_test_path.is_file():
        with np.load(emb_test_path) as emb_npz:
            z_t_test = emb_npz["z_t"].astype(np.float32)
    else:
        z_t_test = np.zeros((len(y_test), text_dim), dtype=np.float32)

    def _run_fusion(x_arr: np.ndarray, p_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
        zf = build_fusion_features(x_arr, p_arr, z_arr)
        with torch.no_grad():
            raw = torch.sigmoid(mlp(torch.tensor(zf, dtype=torch.float32)).squeeze(-1)).numpy()
        return calibrator.predict_calibrated(raw)

    x_test_no_notes = dataset.test.x_s.copy()
    if "clinical_note_missing" in dataset.feature_columns:
        x_test_no_notes[:, dataset.feature_columns.index("clinical_note_missing")] = 1.0
    if "clinical_note_count" in dataset.feature_columns:
        x_test_no_notes[:, dataset.feature_columns.index("clinical_note_count")] = 0.0

    missing_modality = {
        "both_modalities_available": compute_classification_metrics(
            y_test, _run_fusion(dataset.test.x_s, p_gbm_test, z_t_test)
        ),
        "missing_clinical_notes_and_text_embeddings": compute_classification_metrics(
            y_test,
            _run_fusion(x_test_no_notes, p_gbm_test, np.zeros_like(z_t_test)),
        ),
        "missing_structured_features_text_only_probe": compute_classification_metrics(
            y_test,
            _run_fusion(
                np.zeros_like(dataset.test.x_s),
                np.full_like(p_gbm_test, 0.5),
                z_t_test,
            ),
        ),
    }

    cal_meta = json.loads(
        (task_dir / "calibration" / "metadata.json").read_text(encoding="utf-8")
    )
    subgroups = _evaluate_subgroups(
        dataset.test.metadata_df,
        y_test,
        fus_test["p_hat"].to_numpy(),
        x_s=dataset.test.x_s,
        feature_columns=dataset.feature_columns,
    )

    small_sample_warning = (
        "Synthetic cohort sample sizes are small; metrics are for software verification only "
        "and do not represent clinical performance or real-world generalization."
        if dataset.is_synthetic or len(y_test) < 100
        else None
    )

    endpoint_report = {
        "endpoint": dataset.task_name,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "branch_a_version": BRANCH_A_VERSION,
        "data_source": dataset.data_source,
        "is_synthetic": dataset.is_synthetic,
        "small_sample_warning": small_sample_warning,
        "sample_counts": {
            "train": int(len(dataset.train.y)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "calibration": {
            "method": cal_meta["method"],
            "status": cal_meta["status"],
            "val_samples": cal_meta["val_samples"],
            "reliability_note": cal_meta["reliability_note"],
            "brier_before_val": ablation["late_fusion_mlp_raw"]["val"]["brier_score"],
            "brier_after_val": ablation["late_fusion_mlp_calibrated"]["val"]["brier_score"],
            "brier_before_test": ablation["late_fusion_mlp_raw"]["test"]["brier_score"],
            "brier_after_test": ablation["late_fusion_mlp_calibrated"]["test"]["brier_score"],
        },
        "test_metrics": ablation["late_fusion_mlp_calibrated"]["test"],
        "ablation": ablation,
        "missing_modality": missing_modality,
        "subgroups_test": subgroups,
    }

    eval_dir.mkdir(parents=True, exist_ok=True)
    out_file = (
        eval_dir / "mortality_metrics.json"
        if dataset.task_name == "mortality"
        else eval_dir / "readmission_metrics.json"
    )
    out_file.write_text(json.dumps(endpoint_report, indent=2) + "\n", encoding="utf-8")
    return endpoint_report


def evaluate_all_endpoints(
    tasks: tuple[str, ...] = ENDPOINTS,
    *,
    processed_dir: Path = PROCESSED_DIR,
    preproc_artifacts_dir: Path = PREPROCESSING_ARTIFACTS_DIR,
    branch_a_dir: Path = BRANCH_A_ARTIFACTS_DIR,
    eval_dir: Path = EVALUATIONS_DIR,
) -> dict[str, Any]:
    """Evaluate requested endpoints and save aggregate ablation/missing-modality reports."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    reports: dict[str, Any] = {}
    ablation_all: dict[str, Any] = {}
    missing_all: dict[str, Any] = {}

    for task_name in tasks:
        ds = load_endpoint_dataset(
            task_name,
            processed_dir=processed_dir,
            artifacts_dir=preproc_artifacts_dir,
        )
        rep = evaluate_endpoint(ds, branch_a_dir=branch_a_dir, eval_dir=eval_dir)
        reports[task_name] = rep
        ablation_all[task_name] = rep["ablation"]
        missing_all[task_name] = rep["missing_modality"]

    (eval_dir / "ablation_results.json").write_text(
        json.dumps(ablation_all, indent=2) + "\n", encoding="utf-8"
    )
    (eval_dir / "missing_modality_results.json").write_text(
        json.dumps(missing_all, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "branch_a_version": BRANCH_A_VERSION,
        "endpoints": {
            k: {
                "data_source": v["data_source"],
                "is_synthetic": v["is_synthetic"],
                "sample_counts": v["sample_counts"],
                "test_metrics": v["test_metrics"],
                "calibration": v["calibration"],
            }
            for k, v in reports.items()
        },
    }
    (eval_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Branch A risk models.")
    parser.add_argument("--task", default="all", choices=["all", *ENDPOINTS])
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--preproc-artifacts-dir", type=Path, default=PREPROCESSING_ARTIFACTS_DIR)
    parser.add_argument("--branch-a-dir", type=Path, default=BRANCH_A_ARTIFACTS_DIR)
    parser.add_argument("--eval-dir", type=Path, default=EVALUATIONS_DIR)
    args = parser.parse_args(argv)

    tasks = ENDPOINTS if args.task == "all" else (args.task,)
    summary = evaluate_all_endpoints(
        tasks=tasks,
        processed_dir=args.processed_dir,
        preproc_artifacts_dir=args.preproc_artifacts_dir,
        branch_a_dir=args.branch_a_dir,
        eval_dir=args.eval_dir,
    )
    for ep, info in summary["endpoints"].items():
        tm = info["test_metrics"]
        print(
            f"[Evaluate:{ep}] test_n={tm['sample_count']} | auroc={tm['auroc']} | "
            f"auprc={tm['auprc']} | brier={tm['brier_score']:.4f} | cal={info['calibration']['status']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
