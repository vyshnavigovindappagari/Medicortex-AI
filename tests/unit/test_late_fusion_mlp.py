"""Unit tests for Phase 6 Branch A Late-Fusion MLP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.branch_a_risk.config import LateFusionConfig
from ml.branch_a_risk.data_loader import EndpointDataset, EndpointSplitData, compute_feature_schema_hash
from ml.branch_a_risk.late_fusion_mlp import (
    build_fusion_features,
    build_late_fusion_network,
    train_late_fusion_mlp,
)


def _make_fusion_dataset() -> tuple[EndpointDataset, dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(7)
    feat_cols = [f"f_{i}" for i in range(5)]

    def _split(name: str, n: int, start_sub: int) -> tuple[EndpointSplitData, np.ndarray, np.ndarray]:
        x = rng.normal(size=(n, 5)).astype(np.float32)
        p = np.clip(1.0 / (1.0 + np.exp(-x[:, 0])), 0.01, 0.99)
        z = rng.normal(size=(n, 8)).astype(np.float32)
        z[-1] = 0.0  # Simulate missing clinical note zero embedding
        y = (x[:, 0] > 0).astype(np.int64)
        y[0] = 0
        y[1] = 1
        subs = np.arange(start_sub, start_sub + n, dtype=np.int64)
        hadms = subs * 10
        sp = EndpointSplitData(
            split_name=name,
            subject_ids=subs,
            hadm_ids=hadms,
            x_s=x,
            y=y,
            missing_note_flag=np.array([0] * (n - 1) + [1], dtype=np.int64),
            cleaned_notes=pd.DataFrame(),
            admission_note_summary=pd.DataFrame(),
            metadata_df=pd.DataFrame({"subject_id": subs, "hadm_id": hadms}),
        )
        return sp, p, z

    tr, p_tr, z_tr = _split("train", 16, 100)
    va, p_va, z_va = _split("val", 6, 200)
    te, p_te, z_te = _split("test", 6, 300)
    ds = EndpointDataset(
        task_name="readmission_30d",
        feature_columns=feat_cols,
        feature_schema_hash=compute_feature_schema_hash(feat_cols),
        data_source="synthetic",
        is_synthetic=True,
        train=tr,
        val=va,
        test=te,
        manifest={"source_dataset": "synthetic"},
    )
    return ds, {"train": p_tr, "val": p_va, "test": p_te}, {"train": z_tr, "val": z_va, "test": z_te}


def test_build_fusion_features_dimensions_and_nan_rejection() -> None:
    x = np.ones((4, 5), dtype=np.float32)
    p = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    z = np.zeros((4, 8), dtype=np.float32)

    fused = build_fusion_features(x, p, z)
    assert fused.shape == (4, 5 + 1 + 8)
    assert fused.dtype == np.float32

    with pytest.raises(ValueError, match="NaN or Inf"):
        x_bad = x.copy()
        x_bad[0, 0] = np.nan
        build_fusion_features(x_bad, p, z)


def test_late_fusion_mlp_training_checkpoint_and_reproducibility(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    ds, p_dict, z_dict = _make_fusion_dataset()
    cfg = LateFusionConfig(hidden_dims=(16, 8), dropout=0.1, epochs=10, batch_size=4, random_seed=42)

    r1 = train_late_fusion_mlp(ds, p_gbm_by_split=p_dict, z_t_by_split=z_dict, cfg=cfg, output_root=tmp_path / "r1")
    r2 = train_late_fusion_mlp(ds, p_gbm_by_split=p_dict, z_t_by_split=z_dict, cfg=cfg, output_root=tmp_path / "r2")

    assert r1["metadata"]["dimensions"] == {
        "structured_dim": 5,
        "p_gbm_dim": 1,
        "text_embedding_dim": 8,
        "total_fusion_dim": 14,
    }
    assert r1["metadata"]["hyperparameters"]["loss"] == "BCEWithLogitsLoss"
    assert r1["metadata"]["hyperparameters"]["optimizer"] == "Adam"
    assert r1["metadata"]["leakage_controls"]["train_p_gbm_is_oof"] is True

    np.testing.assert_allclose(r1["probs_test"], r2["probs_test"], rtol=0, atol=1e-6)
    assert ((r1["probs_test"] >= 0.0) & (r1["probs_test"] <= 1.0)).all()

    # Checkpoint load reproduces saved test predictions
    ckpt = torch.load(Path(r1["metadata"]["artifacts"]["checkpoint_pt"]), map_location="cpu", weights_only=True)
    reloaded = build_late_fusion_network(
        input_dim=int(ckpt["input_dim"]),
        hidden_dims=tuple(ckpt["hidden_dims"]),
        dropout=float(ckpt["dropout"]),
    )
    reloaded.load_state_dict(ckpt["state_dict"])
    reloaded.eval()

    z_f_test = build_fusion_features(ds.test.x_s, p_dict["test"], z_dict["test"])
    with torch.no_grad():
        probs_reloaded = torch.sigmoid(reloaded(torch.tensor(z_f_test)).squeeze(-1)).numpy()
    np.testing.assert_allclose(probs_reloaded, r1["probs_test"], rtol=0, atol=1e-6)
