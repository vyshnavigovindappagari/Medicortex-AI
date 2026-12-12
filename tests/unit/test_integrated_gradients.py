"""Unit tests for Phase 8 Branch A Bio_ClinicalBERT Captum Integrated Gradients."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.branch_a_risk.clinical_bert_model import train_and_extract_clinical_bert
from ml.branch_a_risk.config import ClinicalBertConfig
from ml.branch_a_risk.data_loader import EndpointDataset, EndpointSplitData, compute_feature_schema_hash
from ml.explainability.config import IntegratedGradientsConfig
from ml.explainability.integrated_gradients import (
    _merge_wordpiece_attributions,
    explain_clinical_bert_endpoint,
    redact_sensitive_token_sequence,
)


class _TinyWordTokenizer:
    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0
    cls_token = "[CLS]"
    sep_token = "[SEP]"
    pad_token = "[PAD]"

    def __init__(self) -> None:
        self._vocab = {
            "[PAD]": 0,
            "[CLS]": 101,
            "[SEP]": 102,
            "patient": 10,
            "10008": 11,
            "denies": 12,
            "chest": 13,
            "pain": 14,
            "fever": 15,
            "stable": 16,
        }
        self._inv = {v: k for k, v in self._vocab.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [self._vocab.get(tok.lower(), 16) for tok in text.split()]

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._inv.get(int(i), "stable") for i in ids]

    def save_pretrained(self, out_dir: Path) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "tok.json").write_text('{"tiny": true}\n', encoding="utf-8")


def _tiny_bert():
    from transformers import BertConfig, BertModel

    return BertModel(
        BertConfig(
            vocab_size=200,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=64,
        )
    )


def _make_note_dataset() -> EndpointDataset:
    cols = ["feat_0"]

    def _sp(name: str, subs: list[int], adms: list[int], ys: list[int], missing_last: bool) -> EndpointSplitData:
        notes = []
        for idx, (s, h) in enumerate(zip(subs, adms)):
            if missing_last and idx == len(adms) - 1:
                continue
            notes.append(
                {
                    "note_id": f"{name}_{h}",
                    "subject_id": s,
                    "hadm_id": h,
                    "note_type": "Physician",
                    "charttime": "2024-01-01T08:00:00Z",
                    "cleaned_text": "patient 10008 denies chest pain fever stable",
                }
            )
        return EndpointSplitData(
            split_name=name,
            subject_ids=np.array(subs, dtype=np.int64),
            hadm_ids=np.array(adms, dtype=np.int64),
            x_s=np.zeros((len(adms), 1), dtype=np.float32),
            y=np.array(ys, dtype=np.int64),
            missing_note_flag=np.array([0] * (len(adms) - (1 if missing_last else 0)) + ([1] if missing_last else []), dtype=np.int64),
            cleaned_notes=pd.DataFrame(notes),
            admission_note_summary=pd.DataFrame({"subject_id": subs, "hadm_id": adms}),
            metadata_df=pd.DataFrame({"subject_id": subs, "hadm_id": adms}),
        )

    return EndpointDataset(
        task_name="mortality",
        feature_columns=cols,
        feature_schema_hash=compute_feature_schema_hash(cols),
        data_source="synthetic",
        is_synthetic=True,
        train=_sp("train", [1, 2, 3, 4], [11, 12, 13, 14], [0, 1, 0, 1], False),
        val=_sp("val", [5, 6], [15, 16], [0, 1], False),
        test=_sp("test", [7, 8], [17, 18], [1, 0], True),
        manifest={"source_dataset": "synthetic"},
    )


def test_phi_redaction_and_wordpiece_merging() -> None:
    assert "REDACTED" in redact_sensitive_token_sequence("Patient 10008")
    assert redact_sensitive_token_sequence("10008") == "[REDACTED_NUM]"
    merged = _merge_wordpiece_attributions(
        ["[CLS]", "tachy", "##cardia", "[SEP]", "[PAD]"],
        np.array([0.0, 0.2, 0.3, 0.0, 0.0]),
        {"[CLS]", "[SEP]", "[PAD]"},
    )
    assert len(merged) == 1
    assert merged[0]["token"] == "tachycardia"
    assert np.isclose(merged[0]["attribution"], 0.5)


def test_integrated_gradients_attribution_missing_notes_and_privacy(tmp_path: Path) -> None:
    ds = _make_note_dataset()
    tok = _TinyWordTokenizer()
    enc = _tiny_bert()
    branch_a_dir = tmp_path / "branch_a"

    train_and_extract_clinical_bert(
        ds,
        cfg=ClinicalBertConfig(max_length=32, chunk_stride=8, batch_size=2, epochs=1, hidden_size=16),
        output_root=branch_a_dir,
        custom_tokenizer_and_encoder=(tok, enc),
        smoke_test=True,
    )

    ig_dir = tmp_path / "ig"
    res1 = explain_clinical_bert_endpoint(
        ds,
        cfg=IntegratedGradientsConfig(n_steps=8, top_k_tokens=10, max_length=32),
        branch_a_dir=branch_a_dir,
        output_dir=ig_dir,
        custom_tokenizer_and_encoder=(tok, _tiny_bert()),
    )
    # Second run reuses deterministic weights from checkpoint and matches cleanly
    res2 = explain_clinical_bert_endpoint(
        ds,
        cfg=IntegratedGradientsConfig(n_steps=8, top_k_tokens=10, max_length=32),
        branch_a_dir=branch_a_dir,
        output_dir=tmp_path / "ig2",
        custom_tokenizer_and_encoder=(tok, _tiny_bert()),
    )

    atts = res1["patient_attributions"]
    assert atts[0]["status"] == "attributed"
    assert len(atts[0]["top_attributed_tokens"]) > 0
    # Missing note row handled cleanly without crashing
    assert atts[1]["status"] == "no_eligible_clinical_notes"
    assert atts[1]["top_attributed_tokens"] == []
    # Raw clinical note text and raw 4+ digit numeric IDs are not emitted in saved JSON
    raw_json_str = Path(res1["artifacts"]["test_token_attributions_json"]).read_text(encoding="utf-8")
    assert "denies chest pain" not in raw_json_str
    assert '"token": "10008"' not in raw_json_str
    assert np.isclose(
        atts[0]["top_attributed_tokens"][0]["attribution"],
        res2["patient_attributions"][0]["top_attributed_tokens"][0]["attribution"],
        atol=1e-6,
    )
