"""Phase 8 Explainable AI (XAI) across Branch A (SHAP & IG) and Branch B (GNNExplainer)."""

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "EXPLAINABILITY_DIR": ("ml.explainability.config", "EXPLAINABILITY_DIR"),
    "GNN_EXPLAINER_DIR": ("ml.explainability.config", "GNN_EXPLAINER_DIR"),
    "GnnExplainerConfig": ("ml.explainability.config", "GnnExplainerConfig"),
    "IG_DIR": ("ml.explainability.config", "IG_DIR"),
    "IntegratedGradientsConfig": ("ml.explainability.config", "IntegratedGradientsConfig"),
    "PATIENT_REPORTS_DIR": ("ml.explainability.config", "PATIENT_REPORTS_DIR"),
    "PHASE_8_EVAL_DIR": ("ml.explainability.config", "PHASE_8_EVAL_DIR"),
    "PHASE_8_VERSION": ("ml.explainability.config", "PHASE_8_VERSION"),
    "SHAP_DIR": ("ml.explainability.config", "SHAP_DIR"),
    "ShapConfig": ("ml.explainability.config", "ShapConfig"),
    "XaiConfig": ("ml.explainability.config", "XaiConfig"),
    "compute_chunk_integrated_gradients": (
        "ml.explainability.integrated_gradients",
        "compute_chunk_integrated_gradients",
    ),
    "explain_branch_b_test_cohort": (
        "ml.explainability.gnn_explainer",
        "explain_branch_b_test_cohort",
    ),
    "explain_candidate_for_patient": (
        "ml.explainability.gnn_explainer",
        "explain_candidate_for_patient",
    ),
    "explain_clinical_bert_endpoint": (
        "ml.explainability.integrated_gradients",
        "explain_clinical_bert_endpoint",
    ),
    "explain_lightgbm_endpoint": (
        "ml.explainability.shap_explainer",
        "explain_lightgbm_endpoint",
    ),
    "generate_unified_patient_reports": (
        "ml.explainability.unified_report",
        "generate_unified_patient_reports",
    ),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = import_module(mod_name)
    return getattr(mod, attr_name)
