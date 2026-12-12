"""Late-Fusion Multilayer Perceptron combining z_f = [x_s; p_GBM; z_t]."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import (
    BRANCH_A_ARTIFACTS_DIR,
    BRANCH_A_VERSION,
    ENDPOINTS,
    LateFusionConfig,
    PREPROCESSING_ARTIFACTS_DIR,
    PROCESSED_DIR,
)
from .data_loader import EndpointDataset, load_endpoint_dataset


def build_fusion_features(
    x_s: np.ndarray,
    p_gbm: np.ndarray,
    z_t: np.ndarray,
) -> np.ndarray:
    """Validate shapes and concatenate z_f = [x_s; p_GBM; z_t]."""
    if x_s.ndim != 2 or z_t.ndim != 2:
        raise ValueError(f"Expected 2D x_s and z_t, got shapes {x_s.shape} and {z_t.shape}.")
    if p_gbm.ndim != 1:
        raise ValueError(f"Expected 1D p_gbm, got shape {p_gbm.shape}.")
    if not (len(x_s) == len(p_gbm) == len(z_t)):
        raise ValueError(
            f"Sample count mismatch: x_s={len(x_s)}, p_gbm={len(p_gbm)}, z_t={len(z_t)}."
        )
    z_f = np.concatenate([x_s, p_gbm[:, None], z_t], axis=1).astype(np.float32)
    if np.isnan(z_f).any() or np.isinf(z_f).any():
        raise ValueError("NaN or Inf values found in fused feature matrix z_f.")
    return z_f


def build_late_fusion_network(
    input_dim: int,
    hidden_dims: tuple[int, ...] = (128, 64),
    dropout: float = 0.25,
) -> Any:
    """Construct PyTorch MLP with binary logit output."""
    import torch.nn as nn

    layers: list[nn.Module] = []
    prev_dim = input_dim
    for h_dim in hidden_dims:
        layers.append(nn.Linear(prev_dim, h_dim))
        layers.append(nn.ReLU())
        if dropout > 0.0:
            layers.append(nn.Dropout(p=dropout))
        prev_dim = h_dim
    layers.append(nn.Linear(prev_dim, 1))
    return nn.Sequential(*layers)


def _load_aligned_p_gbm_and_z_t(
    dataset: EndpointDataset,
    task_artifacts_dir: Path,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load OOF train / val / test p_GBM and Bio_ClinicalBERT z_t aligned by hadm_id."""
    pred_dir = task_artifacts_dir / "predictions"
    bert_dir = task_artifacts_dir / "clinical_bert"

    oof_df = pd.read_csv(pred_dir / "lightgbm_oof_train.csv").set_index("hadm_id")
    val_df = pd.read_csv(pred_dir / "lightgbm_val.csv").set_index("hadm_id")
    test_df = pd.read_csv(pred_dir / "lightgbm_test.csv").set_index("hadm_id")

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split_name, sp_data, gbm_df in (
        ("train", dataset.train, oof_df),
        ("val", dataset.val, val_df),
        ("test", dataset.test, test_df),
    ):
        p_gbm = gbm_df.loc[sp_data.hadm_ids, "p_gbm"].to_numpy(dtype=np.float64)
        with np.load(bert_dir / f"embeddings_{split_name}.npz") as emb_npz:
            emb_hadms = emb_npz["hadm_id"].astype(np.int64)
            emb_z = emb_npz["z_t"].astype(np.float32)
        idx_map = {int(h): i for i, h in enumerate(emb_hadms)}
        ordered_indices = [idx_map[int(h)] for h in sp_data.hadm_ids]
        z_t = emb_z[ordered_indices]
        out[split_name] = (p_gbm, z_t)

    return out


def train_late_fusion_mlp(
    dataset: EndpointDataset,
    *,
    p_gbm_by_split: dict[str, np.ndarray] | None = None,
    z_t_by_split: dict[str, np.ndarray] | None = None,
    cfg: LateFusionConfig | None = None,
    output_root: Path = BRANCH_A_ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Train Late-Fusion MLP strictly on training split (using OOF p_GBM and z_t)."""
    import torch
    import torch.nn as nn

    mlp_cfg = cfg or LateFusionConfig()
    torch.manual_seed(mlp_cfg.random_seed)
    np.random.seed(mlp_cfg.random_seed)

    task_dir = output_root / dataset.task_name
    if p_gbm_by_split is None or z_t_by_split is None:
        loaded = _load_aligned_p_gbm_and_z_t(dataset, task_dir)
        p_gbm_by_split = {k: v[0] for k, v in loaded.items()}
        z_t_by_split = {k: v[1] for k, v in loaded.items()}

    z_f_train = build_fusion_features(dataset.train.x_s, p_gbm_by_split["train"], z_t_by_split["train"])
    z_f_val = build_fusion_features(dataset.val.x_s, p_gbm_by_split["val"], z_t_by_split["val"])
    z_f_test = build_fusion_features(dataset.test.x_s, p_gbm_by_split["test"], z_t_by_split["test"])

    y_train = dataset.train.y
    y_val = dataset.val.y
    y_test = dataset.test.y

    input_dim = int(z_f_train.shape[1])
    model = build_late_fusion_network(
        input_dim=input_dim,
        hidden_dims=mlp_cfg.hidden_dims,
        dropout=mlp_cfg.dropout,
    )

    # Internal patient-grouped split inside training set (official val reserved for calibration!)
    sub_train = dataset.train.subject_ids
    if len(np.unique(sub_train)) >= 4:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=mlp_cfg.random_seed)
        fit_idx, inner_val_idx = next(gss.split(z_f_train, y_train, groups=sub_train))
    else:
        fit_idx = np.arange(len(z_f_train))
        inner_val_idx = np.array([], dtype=int)

    n_pos = int((y_train[fit_idx] == 1).sum())
    n_neg = int((y_train[fit_idx] == 0).sum())
    pos_weight = torch.tensor([float(n_neg) / float(max(1, n_pos))], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=mlp_cfg.learning_rate, weight_decay=mlp_cfg.weight_decay
    )

    x_fit_t = torch.tensor(z_f_train[fit_idx], dtype=torch.float32)
    y_fit_t = torch.tensor(y_train[fit_idx], dtype=torch.float32)
    x_inner_t = torch.tensor(z_f_train[inner_val_idx], dtype=torch.float32) if len(inner_val_idx) else None
    y_inner_t = torch.tensor(y_train[inner_val_idx], dtype=torch.float32) if len(inner_val_idx) else None

    history: list[dict[str, Any]] = []
    best_state: dict[str, Any] | None = None
    best_inner_loss = float("inf")
    rng = np.random.default_rng(mlp_cfg.random_seed)

    for epoch in range(mlp_cfg.epochs):
        model.train()
        perm = rng.permutation(len(x_fit_t))
        epoch_loss = 0.0
        steps = 0
        for start in range(0, len(perm), mlp_cfg.batch_size):
            b_idx = perm[start : start + mlp_cfg.batch_size]
            optimizer.zero_grad()
            logits = model(x_fit_t[b_idx]).squeeze(-1)
            loss = criterion(logits, y_fit_t[b_idx])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            steps += 1
        train_loss = epoch_loss / max(1, steps)

        inner_loss: float | None = None
        if x_inner_t is not None and y_inner_t is not None:
            model.eval()
            with torch.no_grad():
                inner_logits = model(x_inner_t).squeeze(-1)
                inner_loss = float(criterion(inner_logits, y_inner_t).item())
            if inner_loss < best_inner_loss:
                best_inner_loss = inner_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 6),
                "internal_val_loss": round(inner_loss, 6) if inner_loss is not None else None,
            }
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    def _predict(z_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(z_f, dtype=torch.float32)).squeeze(-1)
            probs = torch.sigmoid(logits)
            return logits.numpy().astype(np.float64), probs.numpy().astype(np.float64)

    logits_tr, probs_tr = _predict(z_f_train)
    logits_val, probs_val = _predict(z_f_val)
    logits_test, probs_test = _predict(z_f_test)

    fusion_dir = task_dir / "late_fusion"
    pred_dir = task_dir / "predictions"
    fusion_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = fusion_dir / "late_fusion_mlp.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": input_dim,
            "structured_dim": int(dataset.train.x_s.shape[1]),
            "text_dim": int(z_t_by_split["train"].shape[1]),
            "hidden_dims": list(mlp_cfg.hidden_dims),
            "dropout": mlp_cfg.dropout,
        },
        ckpt_path,
    )

    for sp_name, sp_data, l_arr, p_arr in (
        ("train", dataset.train, logits_tr, probs_tr),
        ("val", dataset.val, logits_val, probs_val),
        ("test", dataset.test, logits_test, probs_test),
    ):
        pd.DataFrame(
            {
                "subject_id": sp_data.subject_ids,
                "hadm_id": sp_data.hadm_ids,
                "raw_logit": l_arr,
                "raw_prob": p_arr,
                "y_true": sp_data.y,
            }
        ).to_csv(pred_dir / f"late_fusion_{sp_name}.csv", index=False)

    small_cohort_note = (
        "Synthetic cohort is small; treat MLP metrics as smoke/experimental validation only."
        if len(y_train) < 100
        else None
    )

    metadata = {
        "model_name": "late_fusion_mlp",
        "branch_a_version": BRANCH_A_VERSION,
        "endpoint": dataset.task_name,
        "data_source": dataset.data_source,
        "is_synthetic": dataset.is_synthetic,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": mlp_cfg.random_seed,
        "feature_schema_hash": dataset.feature_schema_hash,
        "dimensions": {
            "structured_dim": int(dataset.train.x_s.shape[1]),
            "p_gbm_dim": 1,
            "text_embedding_dim": int(z_t_by_split["train"].shape[1]),
            "total_fusion_dim": input_dim,
        },
        "hyperparameters": {
            "hidden_dims": list(mlp_cfg.hidden_dims),
            "dropout": mlp_cfg.dropout,
            "learning_rate": mlp_cfg.learning_rate,
            "weight_decay": mlp_cfg.weight_decay,
            "epochs": mlp_cfg.epochs,
            "batch_size": mlp_cfg.batch_size,
            "loss": "BCEWithLogitsLoss",
            "optimizer": "Adam",
        },
        "leakage_controls": {
            "train_p_gbm_is_oof": True,
            "official_val_reserved_for_calibration": True,
            "test_untouched_during_training": True,
        },
        "sample_counts": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "small_cohort_warning": small_cohort_note,
        "final_train_loss": history[-1]["train_loss"],
        "final_internal_val_loss": history[-1]["internal_val_loss"],
        "artifacts": {
            "checkpoint_pt": str(ckpt_path),
            "val_predictions_csv": str(pred_dir / "late_fusion_val.csv"),
            "test_predictions_csv": str(pred_dir / "late_fusion_test.csv"),
        },
    }
    meta_path = fusion_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return {
        "model": model,
        "metadata": metadata,
        "metadata_path": str(meta_path),
        "probs_train": probs_tr,
        "probs_val": probs_val,
        "probs_test": probs_test,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Branch A Late-Fusion MLP.")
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
        res = train_late_fusion_mlp(ds, output_root=args.output_dir)
        meta = res["metadata"]
        print(
            f"[LateFusionMLP:{task_name}] fusion_dim={meta['dimensions']['total_fusion_dim']} | "
            f"train_loss={meta['final_train_loss']} | saved={meta['artifacts']['checkpoint_pt']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
