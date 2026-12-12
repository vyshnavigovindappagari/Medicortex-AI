"""Configuration, paths, constants, and hyperparameters for Phase 7 Branch B."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

BRANCH_B_VERSION = "7.1.0"
CANDIDATE_OUTPUT_LABEL = "Medication Candidates (For Clinician Review)"
DDI_NOT_FOUND_DISCLAIMER = "No interaction found in reference database; does not guarantee safety."

SEVERITY_ORDER: dict[str, int] = {
    "none": 0,
    "minor": 1,
    "moderate": 2,
    "major": 3,
    "contraindicated": 4,
}
SEVERE_LEVELS: frozenset[str] = frozenset({"major", "contraindicated"})

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"
DRUGBANK_SAMPLE_PATH = REFERENCE_DIR / "drugbank_ddi_sample.csv"
CONTRAINDICATIONS_SAMPLE_PATH = REFERENCE_DIR / "contraindications_sample.csv"
PREPROCESSING_ARTIFACTS_DIR = PROJECT_ROOT / "ml_artifacts" / "preprocessing"
BRANCH_B_ARTIFACTS_DIR = PROJECT_ROOT / "ml_artifacts" / "branch_b"
BRANCH_B_EVALUATIONS_DIR = PROJECT_ROOT / "ml_artifacts" / "evaluations" / "branch_b"


@dataclass(frozen=True)
class GraphConfig:
    """Configuration for heterogeneous graph construction and leakage masking."""

    task_name: Literal["mortality", "readmission_30d"] = "readmission_30d"
    data_source: str = "synthetic"
    random_seed: int = 42
    patient_feature_dim: int = 4


@dataclass(frozen=True)
class GraphSageBprConfig:
    """Hyperparameters for inductive multi-layer GraphSAGE + BPR training."""

    embedding_dim: int = 64
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 5e-3
    weight_decay: float = 1e-4
    epochs: int = 80
    negatives_per_positive: int = 2
    random_seed: int = 42


@dataclass(frozen=True)
class SafetyConfig:
    """Configuration for deterministic DDI & contraindication screening."""

    exclude_severities: frozenset[str] = SEVERE_LEVELS
    default_top_k: int = 5


@dataclass(frozen=True)
class BranchBConfig:
    """Aggregate configuration for Branch B training, inference, and evaluation."""

    version: str = BRANCH_B_VERSION
    graph: GraphConfig = field(default_factory=GraphConfig)
    model: GraphSageBprConfig = field(default_factory=GraphSageBprConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
