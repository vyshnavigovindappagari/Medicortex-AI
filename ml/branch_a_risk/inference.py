"""Deterministic inference interface for trained Branch A risk prediction models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.data_pipeline.text_preprocessor import clean_clinical_note

from .clinical_bert_model import uniform_mean_pool
from .config import BRANCH_A_ARTIFACTS_DIR, ENDPOINTS
from .late_fusion_mlp import build_fusion_features, build_late_fusion_network


class BranchARiskPredictor:
    """Loads saved Branch A artifacts for a single endpoint and computes calibrated risk."""

    def __init__(
        self,
        task_name: str,
        *,
        artifacts_root: Path = BRANCH_A_ARTIFACTS_DIR,
        load_bert: bool = True,
    ) -> None:
        import torch

        if task_name not in ENDPOINTS:
            raise ValueError(f"Unsupported task_name: {task_name!r}")
        self.task_name = task_name
        self.task_dir = artifacts_root / task_name

        self.lgb_model = joblib.load(self.task_dir / "lightgbm" / "lightgbm_model.joblib")
        self.lgb_meta = json.loads(
            (self.task_dir / "lightgbm" / "metadata.json").read_text(encoding="utf-8")
        )
        self.calibrator = joblib.load(self.task_dir / "calibration" / "calibrator.joblib")

        ckpt = torch.load(
            self.task_dir / "late_fusion" / "late_fusion_mlp.pt",
            map_location="cpu",
            weights_only=True,
        )
        self.text_dim = int(ckpt["text_dim"])
        self.mlp = build_late_fusion_network(
            input_dim=int(ckpt["input_dim"]),
            hidden_dims=tuple(ckpt["hidden_dims"]),
            dropout=float(ckpt["dropout"]),
        )
        self.mlp.load_state_dict(ckpt["state_dict"])
        self.mlp.eval()

        self.tokenizer: Any = None
        self.bert_encoder: Any = None
        self.bert_meta: dict[str, Any] = {}
        if load_bert and (self.task_dir / "clinical_bert" / "metadata.json").is_file():
            self.bert_meta = json.loads(
                (self.task_dir / "clinical_bert" / "metadata.json").read_text(encoding="utf-8")
            )
            ckpt_dir = self.task_dir / "clinical_bert" / "model_checkpoint"
            tok_dir = self.task_dir / "clinical_bert" / "tokenizer"
            if (ckpt_dir / "config.json").is_file() and tok_dir.is_dir():
                from transformers import AutoModel, AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
                self.bert_encoder = AutoModel.from_pretrained(str(ckpt_dir), local_files_only=True)
                self.bert_encoder.eval()

    def _encode_texts(self, note_texts: list[str | None] | None, n_rows: int) -> np.ndarray:
        if note_texts is None or self.bert_encoder is None or self.tokenizer is None:
            return np.zeros((n_rows, self.text_dim), dtype=np.float32)

        import torch

        embs = np.zeros((n_rows, self.text_dim), dtype=np.float32)
        for idx, raw_text in enumerate(note_texts):
            cleaned = clean_clinical_note(raw_text)
            if not cleaned:
                continue
            enc = self.tokenizer(
                cleaned,
                truncation=True,
                max_length=512,
                padding="max_length",
                return_tensors="pt",
            )
            with torch.no_grad():
                out = self.bert_encoder(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
                )
                pooled = uniform_mean_pool(out.last_hidden_state, enc["attention_mask"])
            embs[idx] = pooled.squeeze(0).numpy().astype(np.float32)
        return embs

    def predict(
        self,
        x_s: np.ndarray,
        note_texts: list[str | None] | None = None,
    ) -> dict[str, np.ndarray]:
        """Predict LightGBM p_GBM, raw fusion probability, and calibrated p_hat."""
        import torch

        p_gbm = self.lgb_model.predict_proba(x_s)[:, 1].astype(np.float64)
        z_t = self._encode_texts(note_texts, len(x_s))
        z_f = build_fusion_features(x_s, p_gbm, z_t)

        with torch.no_grad():
            logits = self.mlp(torch.tensor(z_f, dtype=torch.float32)).squeeze(-1)
            raw_prob = torch.sigmoid(logits).numpy().astype(np.float64)
        p_hat = self.calibrator.predict_calibrated(raw_prob)
        return {
            "p_gbm": p_gbm,
            "raw_prob": raw_prob,
            "p_hat": p_hat,
        }
