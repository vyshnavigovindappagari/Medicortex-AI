"""Phase 7 Branch B: Heterogeneous Graph Medication Ranking & Deterministic Safety Screening."""

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BRANCH_B_ARTIFACTS_DIR": ("ml.branch_b_medication.config", "BRANCH_B_ARTIFACTS_DIR"),
    "BRANCH_B_EVALUATIONS_DIR": ("ml.branch_b_medication.config", "BRANCH_B_EVALUATIONS_DIR"),
    "BRANCH_B_VERSION": ("ml.branch_b_medication.config", "BRANCH_B_VERSION"),
    "BranchBConfig": ("ml.branch_b_medication.config", "BranchBConfig"),
    "CANDIDATE_OUTPUT_LABEL": ("ml.branch_b_medication.config", "CANDIDATE_OUTPUT_LABEL"),
    "DDI_NOT_FOUND_DISCLAIMER": ("ml.branch_b_medication.config", "DDI_NOT_FOUND_DISCLAIMER"),
    "EDGE_DIAGNOSIS_MEDICATION": ("ml.branch_b_medication.graph_builder", "EDGE_DIAGNOSIS_MEDICATION"),
    "EDGE_PATIENT_DIAGNOSIS": ("ml.branch_b_medication.graph_builder", "EDGE_PATIENT_DIAGNOSIS"),
    "EDGE_PATIENT_MEDICATION": ("ml.branch_b_medication.graph_builder", "EDGE_PATIENT_MEDICATION"),
    "GraphConfig": ("ml.branch_b_medication.config", "GraphConfig"),
    "GraphSageBprConfig": ("ml.branch_b_medication.config", "GraphSageBprConfig"),
    "HeteroGraphDataset": ("ml.branch_b_medication.graph_builder", "HeteroGraphDataset"),
    "HeteroGraphSAGEBPR": ("ml.branch_b_medication.graphsage_bpr", "HeteroGraphSAGEBPR"),
    "MedicationRecommendationPipeline": ("ml.branch_b_medication.pipeline", "MedicationRecommendationPipeline"),
    "PatientClinicalState": ("ml.branch_b_medication.safety_screener", "PatientClinicalState"),
    "SafetyConfig": ("ml.branch_b_medication.config", "SafetyConfig"),
    "SafetyScreener": ("ml.branch_b_medication.safety_screener", "SafetyScreener"),
    "SplitGraphBundle": ("ml.branch_b_medication.graph_builder", "SplitGraphBundle"),
    "build_branch_b_graphs": ("ml.branch_b_medication.graph_builder", "build_branch_b_graphs"),
    "build_inductive_patient_subgraph": ("ml.branch_b_medication.graph_builder", "build_inductive_patient_subgraph"),
    "predict_for_unseen_patient": ("ml.branch_b_medication.graphsage_bpr", "predict_for_unseen_patient"),
    "train_graphsage_bpr": ("ml.branch_b_medication.graphsage_bpr", "train_graphsage_bpr"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = import_module(mod_name)
    return getattr(mod, attr_name)
