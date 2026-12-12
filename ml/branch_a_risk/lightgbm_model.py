"""LightGBM structured baseline and patient-grouped Out-of-Fold (OOF) probability generator."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from .config import (
    BRANCH_A_ARTIFACTS_DIR,
    BRANCH_A_VERSION,
    ENDPOINTS,
    LightGBMConfig,
    PREPROCESSING_ARTIFACTS_DIR,
    PROCESSED_DIR,
)
from .data_loader import EndpointDataset, load_endpoint_dataset


def _select_oof_splitter(
    y_train: np.ndarray,
    subject_ids: np.ndarray,
    requested_folds: int,
    random_state: int,
) -> tuple[Any, int, str | None]:
    """Select patient-grouped CV splitter, adapting folds transparently for small cohorts."""
    unique_subjects = int(len(np.unique(subject_ids)))
    unique_classes, class_counts = np.unique(y_train, return_counts=True)
    if len(unique_classes) < 2:
        raise ValueError(
            "Cannot generate LightGBM OOF probabilities: training split has only one target class."
        )
    if unique_subjects < 2:
        raise ValueError(
            "Cannot generate patient-grouped OOF probabilities: fewer than 2 unique patients in training split."
        )

    min_class_subjects = min(
        int(len(np.unique(subject_ids[y_train == cls]))) for cls in unique_classes
    )
    effective_folds = min(requested_folds, unique_subjects, max(2, min_class_subjects))
    reduction_reason: str | None = None
    if effective_folds < requested_folds:
        reduction_reason = (
            f"Reduced OOF folds from {requested_folds} to {effective_folds} "
            f"(unique_train_patients={unique_subjects}, min_class_patients={min_class_subjects})."
        )

    if min_class_subjects >= effective_folds:
        splitter = StratifiedGroupKFold(
            n_splits=effective_folds, shuffle=True, random_state=random_state
        )
    else:
        splitter = GroupKFold(n_splits=effective_folds)
        if reduction_reason is None:
            reduction_reason = "Used GroupKFold due to low minority-class patient count."
    return splitter, effective_folds, reduction_reason


def _build_lgb_classifier(
    cfg: LightGBMConfig,
    scale_pos_weight: float,
) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        num_leaves=cfg.num_leaves,
        max_depth=cfg.max_depth,
        min_child_samples=cfg.min_child_samples,
        subsample=cfg.subsample,
        subsample_freq=1,
        colsample_bytree=cfg.colsample_bytree,
        reg_alpha=cfg.reg_alpha,
        reg_lambda=cfg.reg_lambda,
        scale_pos_weight=scale_pos_weight,
        random_state=cfg.random_state,
        n_jobs=1,
        deterministic=True,
        verbose=-1,
    )


def train_lightgbm_for_endpoint(
    dataset: EndpointDataset,
    *,
    cfg: LightGBMConfig | None = None,
    output_root: Path = BRANCH_A_ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Train LightGBM structured baseline and generate patient-grouped OOF probabilities."""
    lgb_cfg = cfg or LightGBMConfig()
    x_train, y_train, sub_train = dataset.train.x_s, dataset.train.y, dataset.train.subject_ids
    x_val, y_val = dataset.val.x_s, dataset.val.y
    x_test, y_test = dataset.test.x_s, dataset.test.y

    splitter, n_folds, reduction_reason = _select_oof_splitter(
        y_train, sub_train, lgb_cfg.requested_oof_folds, lgb_cfg.random_state
    )

    oof_probs = np.full((len(y_train),), np.nan, dtype=np.float64)
    fold_ids = np.full((len(y_train),), -1, dtype=np.int64)
    fold_summaries: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, oof_idx) in enumerate(splitter.split(x_train, y_train, sub_train)):
        tr_subjects = set(sub_train[tr_idx].tolist())
        oof_subjects = set(sub_train[oof_idx].tolist())
        if not tr_subjects.isdisjoint(oof_subjects):
            raise AssertionError(f"Patient leakage detected in OOF fold {fold_idx}!")

        y_fold_tr = y_train[tr_idx]
        n_pos_fold = int((y_fold_tr == 1).sum())
        n_neg_fold = int((y_fold_tr == 0).sum())
        if n_pos_fold == 0 or n_neg_fold == 0:
            raise ValueError(
                f"OOF fold {fold_idx} for {dataset.task_name} lacks class diversity "
                f"(pos={n_pos_fold}, neg={n_neg_fold})."
            )

        spw_fold = float(n_neg_fold) / float(max(1, n_pos_fold))
        fold_model = _build_lgb_classifier(lgb_cfg, scale_pos_weight=spw_fold)
        fold_model.fit(x_train[tr_idx], y_fold_tr)

        probs = fold_model.predict_proba(x_train[oof_idx])[:, 1]
        oof_probs[oof_idx] = probs
        fold_ids[oof_idx] = fold_idx
        fold_summaries.append(
            {
                "fold": fold_idx,
                "train_rows": int(len(tr_idx)),
                "oof_rows": int(len(oof_idx)),
                "train_patients": len(tr_subjects),
                "oof_patients": len(oof_subjects),
                "train_pos": n_pos_fold,
                "train_neg": n_neg_fold,
            }
        )

    if np.isnan(oof_probs).any():
        raise RuntimeError(f"Incomplete OOF predictions generated for {dataset.task_name}.")

    # Train final LightGBM model strictly on training split (val/test patients excluded)
    n_pos_train = int((y_train == 1).sum())
    n_neg_train = int((y_train == 0).sum())
    spw_full = float(n_neg_train) / float(max(1, n_pos_train))
    final_model = _build_lgb_classifier(lgb_cfg, scale_pos_weight=spw_full)
    final_model.fit(x_train, y_train)

    p_val = final_model.predict_proba(x_val)[:, 1]
    p_test = final_model.predict_proba(x_test)[:, 1]

    # Persist artifacts
    task_dir = output_root / dataset.task_name
    lgb_dir = task_dir / "lightgbm"
    pred_dir = task_dir / "predictions"
    lgb_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    model_path = lgb_dir / "lightgbm_model.joblib"
    joblib.dump(final_model, model_path)

    oof_df = pd.DataFrame(
        {
            "subject_id": dataset.train.subject_ids,
            "hadm_id": dataset.train.hadm_ids,
            "fold_id": fold_ids,
            "p_gbm": oof_probs,
            "y_true": y_train,
        }
    )
    val_df = pd.DataFrame(
        {
            "subject_id": dataset.val.subject_ids,
            "hadm_id": dataset.val.hadm_ids,
            "p_gbm": p_val,
            "y_true": y_val,
        }
    )
    test_df = pd.DataFrame(
        {
            "subject_id": dataset.test.subject_ids,
            "hadm_id": dataset.test.hadm_ids,
            "p_gbm": p_test,
            "y_true": y_test,
        }
    )

    oof_path = pred_dir / "lightgbm_oof_train.csv"
    val_path = pred_dir / "lightgbm_val.csv"
    test_path = pred_dir / "lightgbm_test.csv"
    oof_df.to_csv(oof_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    metadata = {
        "model_name": "lightgbm_structured_baseline",
        "branch_a_version": BRANCH_A_VERSION,
        "endpoint": dataset.task_name,
        "data_source": dataset.data_source,
        "is_synthetic": dataset.is_synthetic,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": lgb_cfg.random_state,
        "feature_schema_hash": dataset.feature_schema_hash,
        "feature_count": len(dataset.feature_columns),
        "feature_columns": dataset.feature_columns,
        "hyperparameters": {
            "objective": "binary",
            "n_estimators": lgb_cfg.n_estimators,
            "learning_rate": lgb_cfg.learning_rate,
            "num_leaves": lgb_cfg.num_leaves,
            "max_depth": lgb_cfg.max_depth,
            "min_child_samples": lgb_cfg.min_child_samples,
            "subsample": lgb_cfg.subsample,
            "colsample_bytree": lgb_cfg.colsample_bytree,
            "reg_alpha": lgb_cfg.reg_alpha,
            "reg_lambda": lgb_cfg.reg_lambda,
            "scale_pos_weight": spw_full,
        },
        "class_distribution": {
            "train": {"pos": n_pos_train, "neg": n_neg_train},
            "val": {"pos": int((y_val == 1).sum()), "neg": int((y_val == 0).sum())},
            "test": {"pos": int((y_test == 1).sum()), "neg": int((y_test == 0).sum())},
        },
        "oof_config": {
            "grouping_variable": "subject_id",
            "requested_folds": lgb_cfg.requested_oof_folds,
            "effective_folds": n_folds,
            "reduction_reason": reduction_reason,
            "patient_overlap_verified": True,
            "folds": fold_summaries,
        },
        "package_versions": {
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "artifacts": {
            "model_joblib": str(model_path),
            "oof_train_csv": str(oof_path),
            "val_predictions_csv": str(val_path),
            "test_predictions_csv": str(test_path),
        },
    }
    meta_path = lgb_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return {
        "model": final_model,
        "metadata": metadata,
        "metadata_path": str(meta_path),
        "oof_probs": oof_probs,
        "val_probs": p_val,
        "test_probs": p_test,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Branch A LightGBM structured baseline.")
    parser.add_argument("--task", default="all", choices=["all", *ENDPOINTS])
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--preproc-artifacts-dir", type=Path, default=PREPROCESSING_ARTIFACTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=BRANCH_A_ARTIFACTS_DIR)
    args = parser.parse_args(argv)

    tasks = ENDPOINTS if args.task == "all" else (args.task,)
    for task_name in tasks:
        ds = load_endpoint_dataset(
            task_name,
            processed_dir=args.processed_dir,
            artifacts_dir=args.preproc_artifacts_dir,
        )
        res = train_lightgbm_for_endpoint(ds, output_root=args.output_dir)
        meta = res["metadata"]
        print(
            f"[LightGBM:{task_name}] train={len(ds.train.y)} (pos={meta['class_distribution']['train']['pos']}) | "
            f"OOF folds={meta['oof_config']['effective_folds']} | saved={meta['artifacts']['model_joblib']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
