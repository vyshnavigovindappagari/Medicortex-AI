"""Phase 6 Branch A: Multimodal Clinical Risk Prediction & Probability Calibration."""

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BRANCH_A_ARTIFACTS_DIR": ("ml.branch_a_risk.config", "BRANCH_A_ARTIFACTS_DIR"),
    "BRANCH_A_VERSION": ("ml.branch_a_risk.config", "BRANCH_A_VERSION"),
    "BranchAConfig": ("ml.branch_a_risk.config", "BranchAConfig"),
    "BranchARiskPredictor": ("ml.branch_a_risk.inference", "BranchARiskPredictor"),
    "CLINICAL_BERT_MODEL_NAME": ("ml.branch_a_risk.config", "CLINICAL_BERT_MODEL_NAME"),
    "CalibrationConfig": ("ml.branch_a_risk.config", "CalibrationConfig"),
    "ClinicalBertConfig": ("ml.branch_a_risk.config", "ClinicalBertConfig"),
    "ENDPOINTS": ("ml.branch_a_risk.config", "ENDPOINTS"),
    "EVALUATIONS_DIR": ("ml.branch_a_risk.config", "EVALUATIONS_DIR"),
    "EndpointDataset": ("ml.branch_a_risk.data_loader", "EndpointDataset"),
    "EndpointSplitData": ("ml.branch_a_risk.data_loader", "EndpointSplitData"),
    "LateFusionConfig": ("ml.branch_a_risk.config", "LateFusionConfig"),
    "LightGBMConfig": ("ml.branch_a_risk.config", "LightGBMConfig"),
    "PretrainedModelUnavailableError": (
        "ml.branch_a_risk.clinical_bert_model",
        "PretrainedModelUnavailableError",
    ),
    "ProbabilityCalibrator": ("ml.branch_a_risk.calibration", "ProbabilityCalibrator"),
    "aggregate_chunk_embeddings_to_admissions": (
        "ml.branch_a_risk.clinical_bert_model",
        "aggregate_chunk_embeddings_to_admissions",
    ),
    "build_fusion_features": ("ml.branch_a_risk.late_fusion_mlp", "build_fusion_features"),
    "calibrate_endpoint_predictions": (
        "ml.branch_a_risk.calibration",
        "calibrate_endpoint_predictions",
    ),
    "compute_feature_schema_hash": ("ml.branch_a_risk.data_loader", "compute_feature_schema_hash"),
    "fit_validation_calibrator": ("ml.branch_a_risk.calibration", "fit_validation_calibrator"),
    "load_endpoint_dataset": ("ml.branch_a_risk.data_loader", "load_endpoint_dataset"),
    "run_branch_a": ("ml.branch_a_risk.run_branch_a", "run_branch_a"),
    "train_and_extract_clinical_bert": (
        "ml.branch_a_risk.clinical_bert_model",
        "train_and_extract_clinical_bert",
    ),
    "train_late_fusion_mlp": ("ml.branch_a_risk.late_fusion_mlp", "train_late_fusion_mlp"),
    "train_lightgbm_for_endpoint": (
        "ml.branch_a_risk.lightgbm_model",
        "train_lightgbm_for_endpoint",
    ),
    "uniform_mean_pool": ("ml.branch_a_risk.clinical_bert_model", "uniform_mean_pool"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = import_module(mod_name)
    return getattr(mod, attr_name)
