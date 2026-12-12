"""Centralized singleton ModelRegistry loading all Phase 5-8 checkpoints once and caching safely."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import shap
import torch
import yaml

from ml.branch_a_risk.config import ENDPOINTS
from ml.branch_a_risk.late_fusion_mlp import build_late_fusion_network
from ml.branch_b_medication.graphsage_bpr import load_graphsage_bpr_checkpoint
from ml.data_pipeline.partitioning import compute_feature_schema_hash
from ml.explainability.integrated_gradients import load_saved_bert_classifier

from ..core.config import PROJECT_ROOT, settings


@dataclass
class BranchAEndpointBundle:
    """Loaded inference, preprocessing, calibration, and SHAP artifacts for one risk endpoint."""

    endpoint: str
    lgb_model: Any
    lgb_meta: dict[str, Any]
    shap_explainer: Any
    bert_tokenizer: Any
    bert_classifier: Any
    bert_meta: dict[str, Any]
    mlp_model: Any
    mlp_meta: dict[str, Any]
    calibrator: Any
    cal_meta: dict[str, Any]
    imputer: Any
    scaler: Any
    structured_meta: dict[str, Any]
    comorbidity_prefixes: dict[str, list[str]]


@dataclass
class BranchBBundle:
    """Loaded inductive GraphSAGE + BPR checkpoint and vocabularies."""

    model: Any
    payload: dict[str, Any]
    checkpoint_meta: dict[str, Any]


class ModelRegistry:
    """Thread-safe lazy singleton caching saved ML/XAI artifacts without modifying checkpoints."""

    def __init__(self, ml_artifacts_dir: Path | None = None) -> None:
        raw_dir = Path(settings.ML_ARTIFACTS_DIR)
        self.ml_artifacts_dir = (
            ml_artifacts_dir
            if ml_artifacts_dir is not None
            else (raw_dir if raw_dir.is_absolute() else (PROJECT_ROOT / raw_dir).resolve())
        )
        self._lock = Lock()
        self._branch_a: dict[str, BranchAEndpointBundle] = {}
        self._branch_b: BranchBBundle | None = None
        self._loaded_at_utc = datetime.now(timezone.utc)
        self._preproc_cfg: dict[str, Any] | None = None

    def _load_preprocessing_cfg(self) -> dict[str, Any]:
        if self._preproc_cfg is None:
            cfg_path = PROJECT_ROOT / "ml" / "config" / "preprocessing_config.yaml"
            self._preproc_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        return self._preproc_cfg

    def get_branch_a(self, endpoint: str) -> BranchAEndpointBundle:
        """Return cached Branch A models, preprocessors, calibrator, and SHAP explainer."""
        if endpoint not in ENDPOINTS:
            raise ValueError(f"Unsupported risk endpoint: {endpoint!r}")
        if endpoint in self._branch_a:
            return self._branch_a[endpoint]

        with self._lock:
            if endpoint in self._branch_a:
                return self._branch_a[endpoint]

            a_dir = self.ml_artifacts_dir / "branch_a" / endpoint
            p_dir = self.ml_artifacts_dir / "preprocessing" / endpoint

            lgb_model = joblib.load(a_dir / "lightgbm" / "lightgbm_model.joblib")
            lgb_meta = json.loads(
                (a_dir / "lightgbm" / "metadata.json").read_text(encoding="utf-8")
            )
            shap_explainer = shap.TreeExplainer(lgb_model)

            tokenizer, bert_clf, bert_meta = load_saved_bert_classifier(a_dir)

            ckpt = torch.load(
                a_dir / "late_fusion" / "late_fusion_mlp.pt",
                map_location="cpu",
                weights_only=True,
            )
            mlp_model = build_late_fusion_network(
                input_dim=int(ckpt["input_dim"]),
                hidden_dims=tuple(ckpt["hidden_dims"]),
                dropout=float(ckpt["dropout"]),
            )
            mlp_model.load_state_dict(ckpt["state_dict"])
            mlp_model.eval()
            mlp_meta = json.loads(
                (a_dir / "late_fusion" / "metadata.json").read_text(encoding="utf-8")
            )

            calibrator = joblib.load(a_dir / "calibration" / "calibrator.joblib")
            cal_meta = json.loads(
                (a_dir / "calibration" / "metadata.json").read_text(encoding="utf-8")
            )

            imputer = joblib.load(p_dir / "imputer.joblib")
            scaler = joblib.load(p_dir / "scaler.joblib")
            structured_meta = json.loads(
                (p_dir / "structured_metadata.json").read_text(encoding="utf-8")
            )
            feature_cols = list(structured_meta.get("feature_columns", []))
            serving_hash = compute_feature_schema_hash(feature_cols)
            lgb_hash = str(lgb_meta.get("feature_schema_hash", ""))
            mlp_hash = str(mlp_meta.get("feature_schema_hash", ""))
            if (lgb_hash and serving_hash != lgb_hash) or (mlp_hash and serving_hash != mlp_hash):
                raise ValueError(
                    f"Training-serving feature schema mismatch for {endpoint}: "
                    f"preproc={serving_hash}, lgb={lgb_hash}, mlp={mlp_hash}"
                )
            if len(feature_cols) != int(lgb_meta.get("feature_count", len(feature_cols))):
                raise ValueError(
                    f"Feature dimension mismatch for {endpoint}: expected {lgb_meta.get('feature_count')}, got {len(feature_cols)}"
                )
            preproc_cfg = self._load_preprocessing_cfg()
            comorb = {
                str(k): list(v)
                for k, v in preproc_cfg.get("structured", {})
                .get("comorbidity_icd_prefixes", {})
                .items()
            }

            bundle = BranchAEndpointBundle(
                endpoint=endpoint,
                lgb_model=lgb_model,
                lgb_meta=lgb_meta,
                shap_explainer=shap_explainer,
                bert_tokenizer=tokenizer,
                bert_classifier=bert_clf,
                bert_meta=bert_meta,
                mlp_model=mlp_model,
                mlp_meta=mlp_meta,
                calibrator=calibrator,
                cal_meta=cal_meta,
                imputer=imputer,
                scaler=scaler,
                structured_meta=structured_meta,
                comorbidity_prefixes=comorb,
            )
            self._branch_a[endpoint] = bundle
            return bundle

    def get_branch_b(self) -> BranchBBundle:
        """Return cached inductive GraphSAGE + BPR model and vocabularies."""
        if self._branch_b is not None:
            return self._branch_b

        with self._lock:
            if self._branch_b is not None:
                return self._branch_b
            b_dir = self.ml_artifacts_dir / "branch_b"
            model, payload = load_graphsage_bpr_checkpoint(b_dir / "graphsage_bpr.pt")
            ckpt_meta = json.loads(
                (b_dir / "checkpoint_metadata.json").read_text(encoding="utf-8")
            )
            self._branch_b = BranchBBundle(
                model=model,
                payload=payload,
                checkpoint_meta=ckpt_meta,
            )
            return self._branch_b

    def preload_all(self) -> None:
        """Eagerly load and cache all Phase 6 and Phase 7 checkpoints."""
        for ep in ENDPOINTS:
            self.get_branch_a(ep)
        self.get_branch_b()

    def status(self) -> dict[str, Any]:
        """Return non-sensitive diagnostic status of available and cached models."""
        a_status: dict[str, Any] = {}
        for ep in ENDPOINTS:
            ep_dir = self.ml_artifacts_dir / "branch_a" / ep
            loaded = ep in self._branch_a
            a_status[ep] = {
                "loaded_in_memory": loaded,
                "checkpoints_present": (
                    (ep_dir / "lightgbm" / "lightgbm_model.joblib").is_file()
                    and (ep_dir / "clinical_bert" / "model_checkpoint" / "clinical_bert_classifier.pt").is_file()
                    and (ep_dir / "late_fusion" / "late_fusion_mlp.pt").is_file()
                    and (ep_dir / "calibration" / "calibrator.joblib").is_file()
                ),
                "feature_count": (
                    len(self._branch_a[ep].structured_meta["feature_columns"])
                    if loaded
                    else None
                ),
                "genuine_bio_clinicalbert": (
                    bool(self._branch_a[ep].bert_meta.get("genuine_bio_clinicalbert_trained"))
                    if loaded
                    else None
                ),
            }
        b_dir = self.ml_artifacts_dir / "branch_b"
        b_loaded = self._branch_b is not None
        b_status = {
            "loaded_in_memory": b_loaded,
            "checkpoint_present": (b_dir / "graphsage_bpr.pt").is_file(),
            "num_medications": (
                len(self._branch_b.payload["medication_vocab"]) if b_loaded else None
            ),
            "num_diagnoses": (
                len(self._branch_b.payload["diagnosis_vocab"]) if b_loaded else None
            ),
        }
        return {
            "loaded_at_utc": self._loaded_at_utc,
            "artifacts_dir": str(self.ml_artifacts_dir),
            "is_synthetic": True,
            "branch_a": a_status,
            "branch_b": b_status,
        }

    def metadata_summary(self) -> dict[str, Any]:
        """Return traceable model, preprocessing, calibration, and limitation metadata."""
        self.preload_all()
        branch_a_meta: dict[str, Any] = {}
        for ep in ENDPOINTS:
            bundle = self.get_branch_a(ep)
            cols = list(bundle.structured_meta.get("feature_columns", []))
            branch_a_meta[ep] = {
                "endpoint": ep,
                "model_version": str(bundle.lgb_meta.get("branch_a_version", "6.1.0")),
                "preprocessing_version": str(bundle.structured_meta.get("config_version", "5C.1.0")),
                "feature_schema_hash": compute_feature_schema_hash(cols),
                "feature_count": len(cols),
                "data_source": str(bundle.lgb_meta.get("data_source", "synthetic")),
                "is_synthetic": bool(bundle.lgb_meta.get("is_synthetic", True)),
                "trained_at_utc": bundle.lgb_meta.get("trained_at_utc"),
                "clinical_bert_genuine": bool(bundle.bert_meta.get("genuine_bio_clinicalbert_trained", False)),
                "calibration_method": str(bundle.cal_meta.get("method", "platt")),
                "calibration_status": str(bundle.cal_meta.get("status", "experimental_small_sample")),
                "limitations": [
                    "Trained on synthetic development fixtures (is_synthetic=True); not clinically validated.",
                    "Genuine MIMIC-IV credentialed access is pending; outputs must not guide real patient care.",
                    "Strict pre-index features only (admit+24h mortality; discharge readmission_30d).",
                ],
            }

        b_bundle = self.get_branch_b()
        b_meta = {
            "branch_b_version": str(b_bundle.checkpoint_meta.get("branch_b_version", "7.1.0")),
            "task_name": str(b_bundle.checkpoint_meta.get("task_name", "readmission_30d")),
            "data_source": str(b_bundle.checkpoint_meta.get("data_source", "synthetic")),
            "is_synthetic": bool(b_bundle.checkpoint_meta.get("is_synthetic", True)),
            "num_medications": len(b_bundle.payload.get("medication_vocab", {})),
            "num_diagnoses": len(b_bundle.payload.get("diagnosis_vocab", {})),
            "safety_rule_separation": "Deterministic post-processing SafetyScreener never overridden by BPR scores.",
        }
        return {
            "registry_loaded_at_utc": self._loaded_at_utc,
            "is_synthetic": True,
            "clinical_disclaimer": (
                "Research software trained on synthetic data only (is_synthetic=True). "
                "PhysioNet MIMIC-IV access is pending; not cleared for clinical diagnosis or prescribing."
            ),
            "branch_a": branch_a_meta,
            "branch_b": b_meta,
        }


_DEFAULT_REGISTRY: ModelRegistry | None = None
_REGISTRY_LOCK = Lock()


def get_model_registry() -> ModelRegistry:
    """Return process-wide cached ModelRegistry singleton."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        with _REGISTRY_LOCK:
            if _DEFAULT_REGISTRY is None:
                _DEFAULT_REGISTRY = ModelRegistry()
    return _DEFAULT_REGISTRY
