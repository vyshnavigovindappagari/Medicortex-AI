"""Global pytest fixtures ensuring runtime history and CI ML tests stay isolated from repo assets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.app.core.config import PROJECT_ROOT, get_settings


@pytest.fixture(autouse=True, scope="session")
def isolate_prediction_history_file(tmp_path_factory: pytest.TempPathFactory):
    """Redirect JSONL prediction history writes during pytest runs into a temp folder."""
    settings = get_settings()
    original_path = settings.PREDICTION_HISTORY_PATH
    temp_dir = tmp_path_factory.mktemp("runtime_history")
    settings.PREDICTION_HISTORY_PATH = str(temp_dir / "prediction_history.jsonl")
    try:
        yield
    finally:
        settings.PREDICTION_HISTORY_PATH = original_path


@pytest.fixture(scope="session")
def isolated_ml_workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Build deterministic isolated synthetic feature store + minimal Branch A & B checkpoints in tmp_path."""
    from transformers import BertConfig, BertModel, BertTokenizer

    from ml.branch_a_risk.calibration import calibrate_endpoint_predictions
    from ml.branch_a_risk.clinical_bert_model import train_and_extract_clinical_bert
    from ml.branch_a_risk.config import ClinicalBertConfig, LateFusionConfig, LightGBMConfig
    from ml.branch_a_risk.data_loader import load_endpoint_dataset
    from ml.branch_a_risk.late_fusion_mlp import train_late_fusion_mlp
    from ml.branch_a_risk.lightgbm_model import train_lightgbm_for_endpoint
    from ml.branch_b_medication.config import GraphConfig, GraphSageBprConfig
    from ml.branch_b_medication.graph_builder import build_branch_b_graphs
    from ml.branch_b_medication.graphsage_bpr import train_graphsage_bpr
    from ml.data_pipeline.preprocess import run_phase5c_preprocessing
    from ml.data_pipeline.temporal_gatekeeper import run_phase5b_governance_pipeline

    root = tmp_path_factory.mktemp("isolated_ml_workspace")
    processed_dir = root / "data" / "processed"
    ml_artifacts_dir = root / "ml_artifacts"
    preproc_dir = ml_artifacts_dir / "preprocessing"
    logs_dir = ml_artifacts_dir / "transformation_logs"
    branch_a_dir = ml_artifacts_dir / "branch_a"
    branch_b_dir = ml_artifacts_dir / "branch_b"
    gov_dir = ml_artifacts_dir / "governance"
    gov_audit_path = gov_dir / "governance_audit.json"

    syn_source_dir = PROJECT_ROOT / "data" / "raw" / "synthetic"
    run_phase5b_governance_pipeline(
        data_source="synthetic",
        source_dir=syn_source_dir,
        split_output_dir=processed_dir,
        audit_output_path=gov_audit_path,
    )
    run_phase5c_preprocessing(
        split="all",
        task="all",
        data_source="synthetic",
        source_dir=syn_source_dir,
        processed_dir=processed_dir,
        artifacts_dir=preproc_dir,
        logs_dir=logs_dir,
        governance_audit_path=gov_audit_path,
        storage_format="csv",
    )

    vocab_tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "patient",
        "reports",
        "fever",
        "and",
        "shortness",
        "of",
        "breath",
        "stable",
        "vitals",
        "without",
        "acute",
        "distress",
        "mild",
        "dyspnea",
        "no",
        "chest",
        "pain",
        "monitoring",
        "anticoagulation",
        "stabilization",
        "synthetic",
        "admitted",
        "for",
    ]
    while len(vocab_tokens) < 64:
        vocab_tokens.append(f"tok_{len(vocab_tokens)}")
    vocab_file = root / "tiny_vocab.txt"
    vocab_file.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")

    for ep in ("mortality", "readmission_30d"):
        ds = load_endpoint_dataset(
            ep,
            processed_dir=processed_dir,
            artifacts_dir=preproc_dir,
            governance_audit_path=gov_audit_path,
        )
        lgb_res = train_lightgbm_for_endpoint(
            ds,
            cfg=LightGBMConfig(n_estimators=10, min_child_samples=2, requested_oof_folds=2),
            output_root=branch_a_dir,
        )
        tiny_tok = BertTokenizer(vocab_file=str(vocab_file), do_lower_case=True)
        tiny_enc = BertModel(
            BertConfig(
                vocab_size=len(vocab_tokens),
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                max_position_embeddings=512,
            )
        )
        bert_res = train_and_extract_clinical_bert(
            ds,
            cfg=ClinicalBertConfig(
                model_name="synthetic-tiny-bert-fixture",
                epochs=1,
                batch_size=4,
                max_length=64,
                hidden_size=16,
            ),
            output_root=branch_a_dir,
            custom_tokenizer_and_encoder=(tiny_tok, tiny_enc),
            smoke_test=True,
        )
        train_late_fusion_mlp(
            ds,
            p_gbm_by_split={
                "train": lgb_res["oof_probs"],
                "val": lgb_res["val_probs"],
                "test": lgb_res["test_probs"],
            },
            z_t_by_split={
                "train": bert_res["z_train"],
                "val": bert_res["z_val"],
                "test": bert_res["z_test"],
            },
            cfg=LateFusionConfig(hidden_dims=(16,), dropout=0.0, epochs=2, batch_size=4),
            output_root=branch_a_dir,
        )
        calibrate_endpoint_predictions(ep, method="platt", output_root=branch_a_dir)

    b_ds = build_branch_b_graphs(cfg=GraphConfig(task_name="readmission_30d", data_source="synthetic"))
    b_res = train_graphsage_bpr(
        b_ds,
        cfg=GraphSageBprConfig(hidden_dim=16, embedding_dim=16, epochs=5, random_seed=42),
        output_root=branch_b_dir,
    )

    return {
        "root": root,
        "processed_dir": processed_dir,
        "ml_artifacts_dir": ml_artifacts_dir,
        "preproc_dir": preproc_dir,
        "governance_audit_path": gov_audit_path,
        "branch_a_dir": branch_a_dir,
        "branch_b_dir": branch_b_dir,
        "branch_b_checkpoint_path": Path(b_res["checkpoint_path"]),
    }
