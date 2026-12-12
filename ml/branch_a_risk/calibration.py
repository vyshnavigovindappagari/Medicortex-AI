"""Validation-only probability calibration (Platt Scaling & Isotonic Regression)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .config import (
    BRANCH_A_ARTIFACTS_DIR,
    BRANCH_A_VERSION,
    CalibrationConfig,
    ENDPOINTS,
)


def _clip_probs(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)


def _to_logits(probs: np.ndarray) -> np.ndarray:
    p = _clip_probs(probs)
    return np.log(p / (1.0 - p)).reshape(-1, 1)


@dataclass
class ProbabilityCalibrator:
    """Serializable probability calibrator fitted strictly on validation predictions."""

    method: str
    status: str
    fitted_model: Any | None

    def predict_calibrated(self, raw_probs: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities strictly bounded in [0.0, 1.0]."""
        p = np.clip(np.asarray(raw_probs, dtype=np.float64), 0.0, 1.0)
        if self.fitted_model is None or self.status == "unavailable_single_class":
            return p
        if self.method == "platt":
            out = self.fitted_model.predict_proba(_to_logits(p))[:, 1]
        elif self.method == "isotonic":
            out = self.fitted_model.predict(_clip_probs(p))
        else:
            raise ValueError(f"Unsupported calibration method: {self.method!r}")
        return np.clip(np.asarray(out, dtype=np.float64), 0.0, 1.0)


def fit_validation_calibrator(
    val_raw_probs: np.ndarray,
    val_y: np.ndarray,
    *,
    method: Literal["platt", "isotonic"] = "platt",
    min_samples_per_class: int = 2,
) -> tuple[ProbabilityCalibrator, dict[str, Any]]:
    """Fit Platt or Isotonic calibrator strictly on the validation split."""
    if method not in ("platt", "isotonic"):
        raise ValueError(f"Unsupported calibration method: {method!r}")

    y_arr = np.asarray(val_y, dtype=np.int64)
    p_arr = np.asarray(val_raw_probs, dtype=np.float64)
    if len(y_arr) != len(p_arr):
        raise ValueError("Validation probabilities and labels must have equal length.")

    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    min_cls = min(n_pos, n_neg)

    if len(np.unique(y_arr)) < 2:
        calibrator = ProbabilityCalibrator(
            method=method, status="unavailable_single_class", fitted_model=None
        )
        info = {
            "status": "unavailable_single_class",
            "reliability_note": "Validation split has only one class; calibration unavailable.",
            "val_samples": int(len(y_arr)),
            "val_pos": n_pos,
            "val_neg": n_neg,
        }
        return calibrator, info

    if min_cls < min_samples_per_class or len(y_arr) < 20:
        status = "experimental_small_sample"
        note = (
            f"Validation cohort is small (n={len(y_arr)}, pos={n_pos}, neg={n_neg}); "
            "calibration fitted for pipeline verification only and not statistically reliable."
        )
    else:
        status = "fitted"
        note = "Calibrator fitted on validation split."

    if method == "platt":
        lr = LogisticRegression(solver="lbfgs")
        lr.fit(_to_logits(p_arr), y_arr)
        fitted_model: Any = lr
    else:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(_clip_probs(p_arr), y_arr)
        fitted_model = iso

    calibrator = ProbabilityCalibrator(method=method, status=status, fitted_model=fitted_model)
    info = {
        "status": status,
        "reliability_note": note,
        "val_samples": int(len(y_arr)),
        "val_pos": n_pos,
        "val_neg": n_neg,
    }
    return calibrator, info


def calibrate_endpoint_predictions(
    task_name: str,
    *,
    method: Literal["platt", "isotonic"] = "platt",
    cfg: CalibrationConfig | None = None,
    output_root: Path = BRANCH_A_ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Fit validation-only calibrator for an endpoint and calibrate val/test outputs."""
    cal_cfg = cfg or CalibrationConfig(method=method)
    task_dir = output_root / task_name
    pred_dir = task_dir / "predictions"
    cal_dir = task_dir / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)

    val_df = pd.read_csv(pred_dir / "late_fusion_val.csv")
    test_df = pd.read_csv(pred_dir / "late_fusion_test.csv")

    calibrator, fit_info = fit_validation_calibrator(
        val_df["raw_prob"].to_numpy(dtype=np.float64),
        val_df["y_true"].to_numpy(dtype=np.int64),
        method=method,
        min_samples_per_class=cal_cfg.min_samples_per_class,
    )

    p_hat_val = calibrator.predict_calibrated(val_df["raw_prob"].to_numpy(dtype=np.float64))
    p_hat_test = calibrator.predict_calibrated(test_df["raw_prob"].to_numpy(dtype=np.float64))

    assert ((p_hat_val >= 0.0) & (p_hat_val <= 1.0)).all()
    assert ((p_hat_test >= 0.0) & (p_hat_test <= 1.0)).all()

    cal_path = cal_dir / "calibrator.joblib"
    joblib.dump(calibrator, cal_path)

    val_out = val_df.copy()
    val_out["p_hat"] = p_hat_val
    test_out = test_df.copy()
    test_out["p_hat"] = p_hat_test

    val_cal_path = pred_dir / "calibrated_val.csv"
    test_cal_path = pred_dir / "calibrated_test.csv"
    val_out.to_csv(val_cal_path, index=False)
    test_out.to_csv(test_cal_path, index=False)

    metadata = {
        "model_name": "validation_probability_calibrator",
        "branch_a_version": BRANCH_A_VERSION,
        "endpoint": task_name,
        "method": method,
        "fitted_at_utc": datetime.now(timezone.utc).isoformat(),
        "fitted_on_split": "val",
        **fit_info,
        "artifacts": {
            "calibrator_joblib": str(cal_path),
            "calibrated_val_csv": str(val_cal_path),
            "calibrated_test_csv": str(test_cal_path),
        },
    }
    meta_path = cal_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return {
        "calibrator": calibrator,
        "metadata": metadata,
        "p_hat_val": p_hat_val,
        "p_hat_test": p_hat_test,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit validation-only probability calibration.")
    parser.add_argument("--task", default="all", choices=["all", *ENDPOINTS])
    parser.add_argument("--method", default="platt", choices=["platt", "isotonic"])
    parser.add_argument("--output-dir", type=Path, default=BRANCH_A_ARTIFACTS_DIR)
    args = parser.parse_args(argv)

    tasks = ENDPOINTS if args.task == "all" else (args.task,)
    for task_name in tasks:
        res = calibrate_endpoint_predictions(
            task_name, method=args.method, output_root=args.output_dir
        )
        meta = res["metadata"]
        print(
            f"[Calibration:{task_name}] method={meta['method']} | status={meta['status']} | "
            f"val_n={meta['val_samples']} (pos={meta['val_pos']}, neg={meta['val_neg']})"
        )
    return 0


if __name__ == "__main__":
    from ml.branch_a_risk.calibration import main as _pkg_main

    raise SystemExit(_pkg_main())
