"""Unit tests for Phase 8 Branch A LightGBM SHAP explanations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.branch_a_risk.config import LightGBMConfig
from ml.branch_a_risk.data_loader import EndpointDataset, EndpointSplitData, compute_feature_schema_hash
from ml.branch_a_risk.lightgbm_model import train_lightgbm_for_endpoint
from ml.explainability.config import ShapConfig
from ml.explainability.shap_explainer import explain_lightgbm_endpoint


def _make_lgb_dataset() -> EndpointDataset:
    rng = np.random.default_rng(42)
    cols = [f"clinical_feat_{i}" for i in range(6)]

    def _split(name: str, subs: list[int], adms: list[int]) -> EndpointSplitData:
        n = len(adms)
        x = rng.normal(size=(n, len(cols))).astype(np.float32)
        y = ((x[:, 0] + 0.8 * x[:, 1]) > 0).astype(np.int64)
        y[0] = 0
        y[1] = 1
        return EndpointSplitData(
            split_name=name,
            subject_ids=np.array(subs, dtype=np.int64),
            hadm_ids=np.array(adms, dtype=np.int64),
            x_s=x,
            y=y,
            missing_note_flag=np.zeros(n, dtype=np.int64),
            cleaned_notes=pd.DataFrame(),
            admission_note_summary=pd.DataFrame(),
            metadata_df=pd.DataFrame({"subject_id": subs, "hadm_id": adms}),
        )

    return EndpointDataset(
        task_name="mortality",
        feature_columns=cols,
        feature_schema_hash=compute_feature_schema_hash(cols),
        data_source="synthetic",
        is_synthetic=True,
        train=_split("train", [10 + (i // 2) for i in range(18)], [100 + i for i in range(18)]),
        val=_split("val", [201, 202, 203, 204], [2001, 2002, 2003, 2004]),
        test=_split("test", [301, 302, 303, 304], [3001, 3002, 3003, 3004]),
        manifest={"source_dataset": "synthetic"},
    )


def test_shap_global_patient_additivity_invariance_and_reproducibility(tmp_path: Path) -> None:
    ds = _make_lgb_dataset()
    branch_a_dir = tmp_path / "branch_a"
    train_lightgbm_for_endpoint(
        ds,
        cfg=LightGBMConfig(n_estimators=20, min_child_samples=2, requested_oof_folds=3),
        output_root=branch_a_dir,
    )

    out1 = tmp_path / "shap1"
    out2 = tmp_path / "shap2"
    r1 = explain_lightgbm_endpoint(ds, cfg=ShapConfig(top_k_features=4), branch_a_dir=branch_a_dir, output_dir=out1)
    r2 = explain_lightgbm_endpoint(ds, cfg=ShapConfig(top_k_features=4), branch_a_dir=branch_a_dir, output_dir=out2)

    assert r1["prediction_invariance_max_diff"] == 0.0
    assert r1["max_local_additivity_error"] < 1e-6
    np.testing.assert_allclose(r1["test_shap_values"], r2["test_shap_values"], atol=1e-12)
    assert len(r1["global_importance"]) == 6
    assert len(r1["patient_explanations"]) == len(ds.test.hadm_ids)
    assert all(len(p["top_contributing_features"]) == 4 for p in r1["patient_explanations"])

    global_json = json.loads(Path(r1["artifacts"]["global_feature_importance_json"]).read_text(encoding="utf-8"))
    assert global_json["computed_on_split"] == "train"
    assert global_json["is_synthetic"] is True
