"""Configuration and artifact paths for Phase 8 Explainable AI (XAI)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PHASE_8_VERSION = "8.1.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_ARTIFACTS_DIR = PROJECT_ROOT / "ml_artifacts"
BRANCH_A_ARTIFACTS_DIR = ML_ARTIFACTS_DIR / "branch_a"
BRANCH_B_ARTIFACTS_DIR = ML_ARTIFACTS_DIR / "branch_b"
EXPLAINABILITY_DIR = ML_ARTIFACTS_DIR / "explainability"
SHAP_DIR = EXPLAINABILITY_DIR / "shap"
IG_DIR = EXPLAINABILITY_DIR / "integrated_gradients"
GNN_EXPLAINER_DIR = EXPLAINABILITY_DIR / "gnn_explainer"
PATIENT_REPORTS_DIR = EXPLAINABILITY_DIR / "patient_reports"
PHASE_8_EVAL_DIR = ML_ARTIFACTS_DIR / "evaluations" / "phase_8"


@dataclass(frozen=True)
class ShapConfig:
    """Configuration for LightGBM TreeSHAP explanations."""

    top_k_features: int = 10
    random_seed: int = 42


@dataclass(frozen=True)
class IntegratedGradientsConfig:
    """Configuration for Bio_ClinicalBERT Captum Integrated Gradients."""

    n_steps: int = 20
    internal_batch_size: int = 4
    top_k_tokens: int = 15
    max_length: int = 512
    random_seed: int = 42


@dataclass(frozen=True)
class GnnExplainerConfig:
    """Configuration for GraphSAGE + BPR heterogeneous graph explanations."""

    epochs: int = 60
    learning_rate: float = 0.05
    edge_size_reg: float = 0.01
    edge_ent_reg: float = 0.1
    node_feat_size_reg: float = 0.01
    top_k_edges: int = 8
    random_seed: int = 42


@dataclass(frozen=True)
class XaiConfig:
    """Aggregate Phase 8 XAI configuration."""

    version: str = PHASE_8_VERSION
    random_seed: int = 42
    shap: ShapConfig = field(default_factory=ShapConfig)
    integrated_gradients: IntegratedGradientsConfig = field(default_factory=IntegratedGradientsConfig)
    gnn_explainer: GnnExplainerConfig = field(default_factory=GnnExplainerConfig)
