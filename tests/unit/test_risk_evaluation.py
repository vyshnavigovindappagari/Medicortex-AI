"""Unit tests for Phase 6 Branch A clinical risk evaluation, ablations, and missing modalities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.branch_a_risk.calibration import calibrate_endpoint_predictions
from ml.branch_a_risk.config import LateFusionConfig, LightGBMConfig
from ml.branch_a_risk.data_loader import EndpointDataset, EndpointSplitData, compute_feature_schema_hash
from ml.branch_a_risk.late_fusion_mlp import train_late_fusion_mlp
from ml.branch_a_risk.lightgbm_model import train_lightgbm_for_endpoint
from ml.evaluation.evaluate_risk import compute_classification_metrics, evaluate_endpoint


def _make_eval_dataset() -> EndpointDataset:
    rng = np.random.default_rng(123)
    feat_cols = [
        "feat_0",
        "feat_1",
        "gender_is_female",
        "is_age_89_plus_flag",
        "has_icu_stay",
        "clinical_note_missing",
        "clinical_note_count",
    ]

    def _split(name: str, sub_ids: list[int], adm_ids: list[int]) -> EndpointSplitData:
        n = len(adm_ids)
        x = rng.normal(size=(n, len(feat_cols))).astype(np.float32)
        x[:, 2] = np.array([i % 2 for i in range(n)], dtype=np.float32)
        x[:, 3] = 0.0
        x[:, 4] = 1.0
        x[:, 5] = 0.0
        x[:, 6] = 1.0
        y = (x[:, 0] > 0).astype(np.int64)
        y[0] = 0
        y[1] = 1
        return EndpointSplitData(
            split_name=name,
            subject_ids=np.array(sub_ids, dtype=np.int64),
            hadm_ids=np.array(adm_ids, dtype=np.int64),
            x_s=x,
            y=y,
            missing_note_flag=np.zeros(n, dtype=np.int64),
            cleaned_notes=pd.DataFrame(),
            admission_note_summary=pd.DataFrame(),
            metadata_df=pd.DataFrame({"subject_id": sub_ids, "hadm_id": adm_ids}),
        )

    return EndpointDataset(
        task_name="mortality",
        feature_columns=feat_cols,
        feature_schema_hash=compute_feature_schema_hash(feat_cols),
        data_source="synthetic",
        is_synthetic=True,
        train=_split("train", [10 + (i // 2) for i in range(16)], [100 + i for i in range(16)]),
        val=_split("val", [201, 202, 203, 204, 205, 206], [2001, 2002, 2003, 2004, 2005, 2006]),
        test=_split("test", [301, 302, 303, 304, 305, 306], [3001, 3002, 3003, 3004, 3005, 3006]),
        manifest={"source_dataset": "synthetic"},
    )


def test_compute_metrics_and_single_class_handling() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    p = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    m = compute_classification_metrics(y, p)
    for key in (
        "auroc",
        "auprc",
        "sensitivity",
        "specificity",
        "precision",
        "recall",
        "f1",
        "mcc",
        "brier_score",
        "confusion_matrix",
    ):
        assert key in m
    assert m["auroc"] == pytest.approx(1.0)
    assert m["auprc"] == pytest.approx(1.0)

    m_single = compute_classification_metrics(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
    assert m_single["auroc"] is None
    assert m_single["auprc"] is None
    assert m_single["undefined_reason"] is not None


def test_evaluate_endpoint_generates_ablation_missing_modality_and_warnings(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    ds = _make_eval_dataset()
    branch_a_dir = tmp_path / "branch_a"
    eval_dir = tmp_path / "evaluations"

    lgb_res = train_lightgbm_for_endpoint(
        ds,
        cfg=LightGBMConfig(n_estimators=15, min_child_samples=2, requested_oof_folds=3),
        output_root=branch_a_dir,
    )
    z_zero = {
        "train": np.zeros((len(ds.train.y), 8), dtype=np.float32),
        "val": np.zeros((len(ds.val.y), 8), dtype=np.float32),
        "test": np.zeros((len(ds.test.y), 8), dtype=np.float32),
    }
    train_late_fusion_mlp(
        ds,
        p_gbm_by_split={
            "train": lgb_res["oof_probs"],
            "val": lgb_res["val_probs"],
            "test": lgb_res["test_probs"],
        },
        z_t_by_split=z_zero,
        cfg=LateFusionConfig(hidden_dims=(16,), dropout=0.0, epochs=5, batch_size=4),
        output_root=branch_a_dir,
    )
    calibrate_endpoint_predictions("mortality", method="platt", output_root=branch_a_dir)

    report = evaluate_endpoint(ds, branch_a_dir=branch_a_dir, eval_dir=eval_dir)

    assert report["is_synthetic"] is True
    assert report["small_sample_warning"] is not None
    assert "lightgbm_only" in report["ablation"]
    assert report["ablation"]["bio_clinicalbert_only"]["status"] == "unavailable"
    assert "late_fusion_mlp_calibrated" in report["ablation"]
    assert "both_modalities_available" in report["missing_modality"]
    assert "missing_clinical_notes_and_text_embeddings" in report["missing_modality"]
    assert "missing_structured_features_text_only_probe" in report["missing_modality"]
    assert report["subgroups_test"]["gender_is_female"]["0.0"]["status"] == "insufficient_sample_size"
    assert (eval_dir / "mortality_metrics.json").is_file()
    parsed = json.loads((eval_dir / "mortality_metrics.json").read_text(encoding="utf-8"))
    assert parsed["endpoint"] == "mortality"

    from ml.branch_a_risk.inference import BranchARiskPredictor

    predictor = BranchARiskPredictor("mortality", artifacts_root=branch_a_dir, load_bert=False)
    preds = predictor.predict(ds.test.x_s)
    assert preds["p_hat"].shape == (len(ds.test.y),)
    assert ((preds["p_hat"] >= 0.0) & (preds["p_hat"] <= 1.0)).all()


def test_run_branch_a_stops_and_records_blocker_when_bert_unavailable(
    tmp_path: Path,
    isolated_ml_workspace: dict,
) -> None:
    from ml.branch_a_risk.config import BranchAConfig, ClinicalBertConfig
    from ml.branch_a_risk.run_branch_a import run_branch_a

    cfg = BranchAConfig(
        clinical_bert=ClinicalBertConfig(model_name="nonexistent-org/missing-bert")
    )
    report = run_branch_a(
        tasks=("mortality",),
        processed_dir=isolated_ml_workspace["processed_dir"],
        preproc_artifacts_dir=isolated_ml_workspace["preproc_dir"],
        governance_audit_path=isolated_ml_workspace["governance_audit_path"],
        output_root=tmp_path / "branch_a",
        eval_dir=tmp_path / "evals",
        local_files_only=True,
        cfg=cfg,
    )
    assert report["overall_status"] == "incomplete_blocked"
    assert report["endpoints"]["mortality"]["status"] == "incomplete_blocked"
    assert "late_fusion_mlp" not in report["endpoints"]["mortality"]["stages"]
    assert Path(report["report_json_path"]).is_file()
    assert Path(report["report_md_path"]).is_file()
