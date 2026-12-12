"""Configuration, paths, and hyperparameters for Phase 6 Branch A Risk Prediction."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

BRANCH_A_VERSION = "6.1.0"
ENDPOINTS: tuple[str, str] = ("mortality", "readmission_30d")
CLINICAL_BERT_MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PREPROCESSING_ARTIFACTS_DIR = PROJECT_ROOT / "ml_artifacts" / "preprocessing"
GOVERNANCE_AUDIT_PATH = PROJECT_ROOT / "ml_artifacts" / "governance" / "governance_audit.json"
BRANCH_A_ARTIFACTS_DIR = PROJECT_ROOT / "ml_artifacts" / "branch_a"
EVALUATIONS_DIR = PROJECT_ROOT / "ml_artifacts" / "evaluations" / "branch_a"


@dataclass(frozen=True)
class LightGBMConfig:
    """Regularized LightGBM hyperparameters for structured baseline & patient OOF."""

    random_state: int = 42
    n_estimators: int = 120
    learning_rate: float = 0.05
    num_leaves: int = 15
    max_depth: int = 4
    min_child_samples: int = 5
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    reg_alpha: float = 0.5
    reg_lambda: float = 1.0
    requested_oof_folds: int = 5


@dataclass(frozen=True)
class ClinicalBertConfig:
    """Configuration for Bio_ClinicalBERT note encoding and endpoint fine-tuning."""

    model_name: str = CLINICAL_BERT_MODEL_NAME
    max_length: int = 512
    chunk_stride: int = 64
    batch_size: int = 4
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    epochs: int = 2
    random_seed: int = 42
    hidden_size: int = 768


@dataclass(frozen=True)
class LateFusionConfig:
    """Configuration for Late-Fusion MLP over z_f = [x_s; p_GBM; z_t]."""

    hidden_dims: tuple[int, ...] = (128, 64)
    dropout: float = 0.25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 40
    batch_size: int = 16
    random_seed: int = 42


@dataclass(frozen=True)
class CalibrationConfig:
    """Configuration for validation-only probability calibration."""

    method: Literal["platt", "isotonic"] = "platt"
    min_samples_per_class: int = 2


@dataclass(frozen=True)
class BranchAConfig:
    """Aggregate configuration for Branch A execution."""

    version: str = BRANCH_A_VERSION
    random_seed: int = 42
    lightgbm: LightGBMConfig = field(default_factory=LightGBMConfig)
    clinical_bert: ClinicalBertConfig = field(default_factory=ClinicalBertConfig)
    late_fusion: LateFusionConfig = field(default_factory=LateFusionConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
