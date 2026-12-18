"""SHAP explainability for Branch A LightGBM structured risk models."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap

from ml.branch_a_risk.config import ENDPOINTS
from ml.branch_a_risk.data_loader import EndpointDataset, load_endpoint_dataset

from .config import (
    BRANCH_A_ARTIFACTS_DIR,
    PHASE_8_VERSION,
    SHAP_DIR,
    ShapConfig,
)
from .narrative import build_shap_narrative


def _extract_positive_class_shap(
    raw_shap: Any,
    raw_expected: Any,
    n_samples: int,
    n_features: int,
) -> tuple[np.ndarray, float]:
    """Normalize TreeExplainer outputs across SHAP versions to (N, F) + float base."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=np.float64)
        if isinstance(raw_expected, (list, tuple, np.ndarray)):
            ev_arr = np.asarray(raw_expected, dtype=np.float64).ravel()
            base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
        else:
            base_val = float(raw_expected)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)
        if arr.ndim == 3 and arr.shape == (n_samples, n_features, 2):
            arr = arr[:, :, 1]
        ev_arr = np.asarray(raw_expected, dtype=np.float64).ravel()
        base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])

    if arr.shape != (n_samples, n_features):
        raise ValueError(
            f"Unexpected SHAP array shape {arr.shape}; expected ({n_samples}, {n_features})."
        )
    return arr, base_val


def explain_lightgbm_endpoint(
    dataset: EndpointDataset,
    *,
    lgb_model: Any | None = None,
    cfg: ShapConfig | None = None,
    branch_a_dir: Path = BRANCH_A_ARTIFACTS_DIR,
    output_dir: Path = SHAP_DIR,
) -> dict[str, Any]:
    """Generate global feature importance and test patient SHAP explanations without retraining."""
    s_cfg = cfg or ShapConfig()
    task_dir = branch_a_dir / dataset.task_name
    model = (
        lgb_model
        if lgb_model is not None
        else joblib.load(task_dir / "lightgbm" / "lightgbm_model.joblib")
    )

    feature_names = list(dataset.feature_columns)
    explainer = shap.TreeExplainer(model)

    # Prediction invariance check before vs after explainer initialization
    p_train_before = model.predict_proba(dataset.train.x_s)[:, 1].astype(np.float64)
    p_test_before = model.predict_proba(dataset.test.x_s)[:, 1].astype(np.float64)

    # Global importance strictly computed on training cohort (never using test patients)
    raw_train_shap = explainer.shap_values(dataset.train.x_s)
    train_shap, base_value = _extract_positive_class_shap(
        raw_train_shap,
        explainer.expected_value,
        len(dataset.train.x_s),
        len(feature_names),
    )
    mean_abs_shap = np.mean(np.abs(train_shap), axis=0)
    sorted_global_idx = np.argsort(-mean_abs_shap, kind="mergesort")
    global_importance = [
        {
            "rank": rank,
            "feature_name": feature_names[idx],
            "mean_abs_shap": float(mean_abs_shap[idx]),
            "mean_signed_shap": float(np.mean(train_shap[:, idx])),
        }
        for rank, idx in enumerate(sorted_global_idx.tolist(), start=1)
    ]

    # Patient-level explanations on held-out test admissions
    raw_test_shap = explainer.shap_values(dataset.test.x_s)
    test_shap, test_base = _extract_positive_class_shap(
        raw_test_shap,
        explainer.expected_value,
        len(dataset.test.x_s),
        len(feature_names),
    )

    p_train_after = model.predict_proba(dataset.train.x_s)[:, 1].astype(np.float64)
    p_test_after = model.predict_proba(dataset.test.x_s)[:, 1].astype(np.float64)
    max_pred_diff = float(
        max(
            np.max(np.abs(p_train_before - p_train_after)) if len(p_train_before) else 0.0,
            np.max(np.abs(p_test_before - p_test_after)) if len(p_test_before) else 0.0,
        )
    )

    # Additivity error against LightGBM raw margin scores
    test_margins = model.predict(dataset.test.x_s, raw_score=True).astype(np.float64)
    reconstructed_margins = test_base + np.sum(test_shap, axis=1)
    max_additivity_error = (
        float(np.max(np.abs(test_margins - reconstructed_margins)))
        if len(test_margins)
        else 0.0
    )

    patient_explanations: list[dict[str, Any]] = []
    for i in range(len(dataset.test.hadm_ids)):
        row_shap = test_shap[i]
        row_x = dataset.test.x_s[i]
        order = np.argsort(-np.abs(row_shap), kind="mergesort")
        top_feats = [
            {
                "feature_name": feature_names[f_idx],
                "standardized_feature_value": float(row_x[f_idx]),
                "shap_value": float(row_shap[f_idx]),
                "direction": "increases_risk" if row_shap[f_idx] >= 0 else "decreases_risk",
            }
            for f_idx in order[: s_cfg.top_k_features].tolist()
        ]
        patient_explanations.append(
            {
                "subject_id": int(dataset.test.subject_ids[i]),
                "hadm_id": int(dataset.test.hadm_ids[i]),
                "split_group": "test",
                "predicted_prob": float(p_test_after[i]),
                "raw_margin": float(test_margins[i]),
                "shap_base_value": float(test_base),
                "top_contributing_features": top_feats,
                "narrative": build_shap_narrative(
                    endpoint=dataset.task_name,
                    predicted_p_gbm=float(p_test_after[i]),
                    shap_base_value=float(test_base),
                    top_contributing_features=top_feats,
                ),
            }
        )

    out_task_dir = output_dir / dataset.task_name
    out_task_dir.mkdir(parents=True, exist_ok=True)

    global_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase_8_version": PHASE_8_VERSION,
        "endpoint": dataset.task_name,
        "explainer": "shap.TreeExplainer",
        "computed_on_split": "train",
        "data_source": dataset.data_source,
        "is_synthetic": dataset.is_synthetic,
        "sample_count": int(len(dataset.train.x_s)),
        "feature_count": len(feature_names),
        "feature_schema_hash": dataset.feature_schema_hash,
        "shap_base_value": float(base_value),
        "global_feature_importance": global_importance,
        "synthetic_disclaimer": (
            "Synthetic development data explanations for software verification only; not clinical evidence."
            if dataset.is_synthetic
            else None
        ),
    }
    patient_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase_8_version": PHASE_8_VERSION,
        "endpoint": dataset.task_name,
        "explainer": "shap.TreeExplainer",
        "explained_split": "test",
        "data_source": dataset.data_source,
        "is_synthetic": dataset.is_synthetic,
        "prediction_invariance_max_diff": max_pred_diff,
        "max_local_additivity_error": max_additivity_error,
        "patient_explanations": patient_explanations,
    }

    global_path = out_task_dir / "global_feature_importance.json"
    patient_path = out_task_dir / "test_patient_explanations.json"
    global_path.write_text(json.dumps(global_payload, indent=2) + "\n", encoding="utf-8")
    patient_path.write_text(json.dumps(patient_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "endpoint": dataset.task_name,
        "global_importance": global_importance,
        "patient_explanations": patient_explanations,
        "train_shap_values": train_shap,
        "test_shap_values": test_shap,
        "base_value": float(base_value),
        "prediction_invariance_max_diff": max_pred_diff,
        "max_local_additivity_error": max_additivity_error,
        "artifacts": {
            "global_feature_importance_json": str(global_path),
            "test_patient_explanations_json": str(patient_path),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate SHAP explanations for Branch A LightGBM.")
    parser.add_argument("--task", default="all", choices=["all", *ENDPOINTS])
    parser.add_argument("--branch-a-dir", type=Path, default=BRANCH_A_ARTIFACTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=SHAP_DIR)
    args = parser.parse_args(argv)

    tasks = ENDPOINTS if args.task == "all" else (args.task,)
    for task_name in tasks:
        ds = load_endpoint_dataset(task_name)
        res = explain_lightgbm_endpoint(
            ds, branch_a_dir=args.branch_a_dir, output_dir=args.output_dir
        )
        top1 = res["global_importance"][0]
        print(
            f"[SHAP:{task_name}] train_n={len(ds.train.x_s)} test_n={len(ds.test.x_s)} | "
            f"top1={top1['feature_name']} ({top1['mean_abs_shap']:.4f}) | "
            f"additivity_err={res['max_local_additivity_error']:.2e}"
        )
    return 0


if __name__ == "__main__":
    from ml.explainability.shap_explainer import main as _pkg_main

    raise SystemExit(_pkg_main())
