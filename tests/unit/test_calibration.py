"""Unit tests for Phase 6 Branch A validation-only probability calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.branch_a_risk.calibration import (
    calibrate_endpoint_predictions,
    fit_validation_calibrator,
)


def test_platt_and_isotonic_calibration_bounds() -> None:
    raw_val = np.array([0.05, 0.1, 0.2, 0.35, 0.65, 0.8, 0.9, 0.95], dtype=np.float64)
    y_val = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    probe = np.array([0.0, 0.15, 0.5, 0.85, 1.0], dtype=np.float64)

    for method in ("platt", "isotonic"):
        calibrator, info = fit_validation_calibrator(raw_val, y_val, method=method)
        assert info["status"] in ("fitted", "experimental_small_sample")
        out = calibrator.predict_calibrated(probe)
        assert out.shape == probe.shape
        assert ((out >= 0.0) & (out <= 1.0)).all()
        assert out[-1] >= out[0]


def test_single_class_validation_returns_unavailable_safely() -> None:
    raw_val = np.array([0.2, 0.4, 0.7], dtype=np.float64)
    y_val = np.array([0, 0, 0], dtype=np.int64)

    calibrator, info = fit_validation_calibrator(raw_val, y_val, method="platt")
    assert info["status"] == "unavailable_single_class"
    out = calibrator.predict_calibrated(np.array([0.1, 0.9]))
    np.testing.assert_allclose(out, [0.1, 0.9])


def test_calibrate_endpoint_predictions_uses_validation_only(tmp_path: Path) -> None:
    pred_dir = tmp_path / "mortality" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        {
            "subject_id": [1, 2, 3, 4, 5, 6],
            "hadm_id": [11, 12, 13, 14, 15, 16],
            "raw_logit": [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0],
            "raw_prob": [0.12, 0.27, 0.38, 0.62, 0.73, 0.88],
            "y_true": [0, 0, 0, 1, 1, 1],
        }
    ).to_csv(pred_dir / "late_fusion_val.csv", index=False)

    pd.DataFrame(
        {
            "subject_id": [7, 8],
            "hadm_id": [17, 18],
            "raw_logit": [-1.5, 1.5],
            "raw_prob": [0.18, 0.82],
            "y_true": [1, 0],  # Intentionally inverted on test to ensure test never fits calibrator
        }
    ).to_csv(pred_dir / "late_fusion_test.csv", index=False)

    res = calibrate_endpoint_predictions("mortality", method="platt", output_root=tmp_path)
    meta = res["metadata"]
    assert meta["fitted_on_split"] == "val"
    assert meta["val_samples"] == 6
    # On monotone Platt fit trained on val, test[1] (0.82) must still calibrate >= test[0] (0.18)
    assert res["p_hat_test"][1] >= res["p_hat_test"][0]
    assert Path(meta["artifacts"]["calibrator_joblib"]).is_file()
    assert Path(meta["artifacts"]["calibrated_test_csv"]).is_file()
