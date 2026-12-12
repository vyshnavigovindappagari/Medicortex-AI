"""Unit tests for Phase 6 Branch A LightGBM structured baseline & patient-grouped OOF."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.branch_a_risk.config import LightGBMConfig
from ml.branch_a_risk.data_loader import EndpointDataset, EndpointSplitData, compute_feature_schema_hash
from ml.branch_a_risk.lightgbm_model import train_lightgbm_for_endpoint


def _make_synthetic_dataset(
    *,
    val_label_flip: bool = False,
    test_feature_shift: float = 0.0,
) -> EndpointDataset:
    rng = np.random.default_rng(42)
    feature_cols = [f"feat_{i}" for i in range(8)]

    def _make_split(name: str, sub_ids: list[int], adm_ids: list[int], shift: float = 0.0) -> EndpointSplitData:
        n = len(adm_ids)
        x = rng.normal(loc=shift, scale=1.0, size=(n, len(feature_cols))).astype(np.float32)
        y = ((x[:, 0] + 0.5 * x[:, 1]) > 0).astype(np.int64)
        # Ensure both classes exist in every split
        y[0] = 0
        y[1] = 1
        meta_df = pd.DataFrame(
            {
                "subject_id": sub_ids,
                "hadm_id": adm_ids,
                "split_group": name,
            }
        )
        return EndpointSplitData(
            split_name=name,
            subject_ids=np.array(sub_ids, dtype=np.int64),
            hadm_ids=np.array(adm_ids, dtype=np.int64),
            x_s=x,
            y=y,
            missing_note_flag=np.zeros(n, dtype=np.int64),
            cleaned_notes=pd.DataFrame(columns=["note_id", "subject_id", "hadm_id", "note_type", "charttime", "cleaned_text"]),
            admission_note_summary=pd.DataFrame({"subject_id": sub_ids, "hadm_id": adm_ids}),
            metadata_df=meta_df,
        )

    # 10 unique patients across 20 train admissions (2 admissions per patient)
    train_subs = [100 + (i // 2) for i in range(20)]
    train_adms = [2000 + i for i in range(20)]
    train_sp = _make_split("train", train_subs, train_adms)
    val_sp = _make_split("val", [301, 302, 303, 304, 305, 306], [4001, 4002, 4003, 4004, 4005, 4006])
    if val_label_flip:
        val_sp.y = 1 - val_sp.y
    test_sp = _make_split(
        "test",
        [501, 502, 503, 504, 505, 506],
        [6001, 6002, 6003, 6004, 6005, 6006],
        shift=test_feature_shift,
    )

    return EndpointDataset(
        task_name="mortality",
        feature_columns=feature_cols,
        feature_schema_hash=compute_feature_schema_hash(feature_cols),
        data_source="synthetic",
        is_synthetic=True,
        train=train_sp,
        val=val_sp,
        test=test_sp,
        manifest={"source_dataset": "synthetic"},
    )


def test_lightgbm_oof_patient_grouping_and_coverage(tmp_path: Path) -> None:
    ds = _make_synthetic_dataset()
    cfg = LightGBMConfig(n_estimators=25, min_child_samples=2, requested_oof_folds=5)
    res = train_lightgbm_for_endpoint(ds, cfg=cfg, output_root=tmp_path)

    oof = res["oof_probs"]
    meta = res["metadata"]

    # Every training admission receives a valid OOF probability
    assert oof.shape == (len(ds.train.y),)
    assert not np.isnan(oof).any()
    assert ((oof >= 0.0) & (oof <= 1.0)).all()

    # Zero patient overlap across OOF folds
    assert meta["oof_config"]["patient_overlap_verified"] is True
    assert meta["oof_config"]["grouping_variable"] == "subject_id"
    assert meta["oof_config"]["effective_folds"] >= 2
    assert meta["feature_columns"] == ds.feature_columns
    assert meta["feature_schema_hash"] == ds.feature_schema_hash


def test_lightgbm_no_val_or_test_leakage_into_oof_or_model(tmp_path: Path) -> None:
    ds_base = _make_synthetic_dataset()
    ds_mutated = _make_synthetic_dataset(val_label_flip=True, test_feature_shift=50.0)
    cfg = LightGBMConfig(n_estimators=25, min_child_samples=2, requested_oof_folds=4)

    res_base = train_lightgbm_for_endpoint(ds_base, cfg=cfg, output_root=tmp_path / "run1")
    res_mut = train_lightgbm_for_endpoint(ds_mutated, cfg=cfg, output_root=tmp_path / "run2")

    np.testing.assert_allclose(res_base["oof_probs"], res_mut["oof_probs"], rtol=0, atol=1e-12)
    probe_base = res_base["model"].predict_proba(ds_base.train.x_s)[:, 1]
    probe_mut = res_mut["model"].predict_proba(ds_base.train.x_s)[:, 1]
    np.testing.assert_allclose(probe_base, probe_mut, rtol=0, atol=1e-12)


def test_lightgbm_reproducibility_and_artifacts(tmp_path: Path) -> None:
    ds = _make_synthetic_dataset()
    cfg = LightGBMConfig(n_estimators=20, min_child_samples=2, requested_oof_folds=3)

    r1 = train_lightgbm_for_endpoint(ds, cfg=cfg, output_root=tmp_path / "a")
    r2 = train_lightgbm_for_endpoint(ds, cfg=cfg, output_root=tmp_path / "b")

    np.testing.assert_allclose(r1["oof_probs"], r2["oof_probs"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(r1["val_probs"], r2["val_probs"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(r1["test_probs"], r2["test_probs"], rtol=0, atol=1e-12)

    assert Path(r1["metadata"]["artifacts"]["model_joblib"]).is_file()
    assert Path(r1["metadata"]["artifacts"]["oof_train_csv"]).is_file()
    assert Path(r1["metadata"]["artifacts"]["val_predictions_csv"]).is_file()
    assert Path(r1["metadata"]["artifacts"]["test_predictions_csv"]).is_file()
