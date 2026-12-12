"""Unit tests for Phase 6 Branch A Bio_ClinicalBERT encoder, pooling, and fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.branch_a_risk.clinical_bert_model import (
    PretrainedModelUnavailableError,
    _chunk_cleaned_notes_for_split,
    aggregate_chunk_embeddings_to_admissions,
    load_pretrained_bio_clinical_bert,
    train_and_extract_clinical_bert,
    uniform_mean_pool,
)
from ml.branch_a_risk.config import ClinicalBertConfig
from ml.branch_a_risk.data_loader import EndpointDataset, EndpointSplitData, compute_feature_schema_hash


class _MockTokenizer:
    """Minimal deterministic tokenizer interface for offline smoke-test unit verification."""

    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1000 + (abs(hash(tok)) % 500) for tok in text.split()]

    def save_pretrained(self, out_dir: Path) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "mock_tokenizer.json").write_text('{"mock": true}\n', encoding="utf-8")


def _build_tiny_bert_encoder(hidden_size: int = 16):
    from transformers import BertConfig, BertModel

    cfg = BertConfig(
        vocab_size=2000,
        hidden_size=hidden_size,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=512,
    )
    return BertModel(cfg)


def _make_note_dataset() -> EndpointDataset:
    feature_cols = ["feat_0", "clinical_note_missing", "clinical_note_count"]

    def _split(name: str, sub_ids: list[int], adm_ids: list[int], y_vals: list[int], with_missing_last: bool) -> EndpointSplitData:
        n = len(adm_ids)
        notes = []
        missing_flags = []
        for idx, (s_id, h_id) in enumerate(zip(sub_ids, adm_ids)):
            if with_missing_last and idx == n - 1:
                missing_flags.append(1)
            else:
                missing_flags.append(0)
                notes.append(
                    {
                        "note_id": f"{name}_{h_id}_1",
                        "subject_id": s_id,
                        "hadm_id": h_id,
                        "note_type": "Physician",
                        "charttime": "2024-01-01T10:00:00Z",
                        "cleaned_text": "patient has no fever denies chest pain vital signs stable " * 3,
                    }
                )
        notes_df = pd.DataFrame(notes)
        return EndpointSplitData(
            split_name=name,
            subject_ids=np.array(sub_ids, dtype=np.int64),
            hadm_ids=np.array(adm_ids, dtype=np.int64),
            x_s=np.zeros((n, len(feature_cols)), dtype=np.float32),
            y=np.array(y_vals, dtype=np.int64),
            missing_note_flag=np.array(missing_flags, dtype=np.int64),
            cleaned_notes=notes_df,
            admission_note_summary=pd.DataFrame({"subject_id": sub_ids, "hadm_id": adm_ids}),
            metadata_df=pd.DataFrame({"subject_id": sub_ids, "hadm_id": adm_ids}),
        )

    return EndpointDataset(
        task_name="mortality",
        feature_columns=feature_cols,
        feature_schema_hash=compute_feature_schema_hash(feature_cols),
        data_source="synthetic",
        is_synthetic=True,
        train=_split("train", [1, 2, 3, 4], [11, 12, 13, 14], [0, 1, 0, 1], with_missing_last=True),
        val=_split("val", [5, 6], [15, 16], [0, 1], with_missing_last=False),
        test=_split("test", [7, 8], [17, 18], [1, 0], with_missing_last=True),
        manifest={"source_dataset": "synthetic"},
    )


def test_pretrained_unavailable_fails_explicitly() -> None:
    with pytest.raises(PretrainedModelUnavailableError):
        load_pretrained_bio_clinical_bert(
            "nonexistent-org/definitely-missing-bioclinicalbert-model",
            local_files_only=True,
        )


def test_uniform_mean_pooling_ignores_padding_tokens() -> None:
    torch = pytest.importorskip("torch")
    token_embs = torch.tensor(
        [
            [[2.0, 4.0], [6.0, 8.0], [999.0, 999.0]],
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor([[1, 1, 0]], dtype=torch.long)
    pooled = uniform_mean_pool(token_embs, mask)
    np.testing.assert_allclose(pooled.numpy(), np.array([[4.0, 6.0]], dtype=np.float32))


def test_chunking_respects_512_limit_and_admission_aggregation() -> None:
    tok = _MockTokenizer()
    long_text = " ".join(["clinicalword"] * 1100)
    sp = EndpointSplitData(
        split_name="train",
        subject_ids=np.array([1, 2], dtype=np.int64),
        hadm_ids=np.array([101, 102], dtype=np.int64),
        x_s=np.zeros((2, 1), dtype=np.float32),
        y=np.array([1, 0], dtype=np.int64),
        missing_note_flag=np.array([0, 1], dtype=np.int64),
        cleaned_notes=pd.DataFrame(
            [
                {
                    "note_id": "n1",
                    "subject_id": 1,
                    "hadm_id": 101,
                    "note_type": "Nursing",
                    "charttime": "2024-01-01T08:00:00Z",
                    "cleaned_text": long_text,
                }
            ]
        ),
        admission_note_summary=pd.DataFrame(),
        metadata_df=pd.DataFrame(),
    )
    chunks, per_hadm = _chunk_cleaned_notes_for_split(sp, tok, max_length=512, chunk_stride=64)
    assert len(chunks) >= 3
    assert per_hadm[101] == len(chunks)
    assert all(len(c["input_ids"]) == 512 and len(c["attention_mask"]) == 512 for c in chunks)

    # Aggregation averages chunks for 101 and zero-fills missing admission 102
    z, p = aggregate_chunk_embeddings_to_admissions(
        np.array([101, 102], dtype=np.int64),
        [101, 101],
        np.array([[1.0, 3.0], [3.0, 5.0]], dtype=np.float32),
        np.array([0.2, 0.6], dtype=np.float64),
        hidden_size=2,
    )
    np.testing.assert_allclose(z[0], [2.0, 4.0])
    np.testing.assert_allclose(z[1], [0.0, 0.0])
    assert p[0] == pytest.approx(0.4)
    assert p[1] == pytest.approx(0.5)


def test_smoke_test_training_and_checkpoint_artifacts(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    ds = _make_note_dataset()
    tok = _MockTokenizer()
    enc = _build_tiny_bert_encoder(hidden_size=16)

    # Must reject custom encoder unless smoke_test=True
    with pytest.raises(ValueError, match="smoke_test=True"):
        train_and_extract_clinical_bert(
            ds,
            output_root=tmp_path,
            custom_tokenizer_and_encoder=(tok, enc),
            smoke_test=False,
        )

    cfg = ClinicalBertConfig(max_length=64, chunk_stride=16, batch_size=2, epochs=1, hidden_size=16)
    res = train_and_extract_clinical_bert(
        ds,
        cfg=cfg,
        output_root=tmp_path,
        custom_tokenizer_and_encoder=(tok, enc),
        smoke_test=True,
    )
    meta = res["metadata"]
    assert meta["is_smoke_test"] is True
    assert meta["genuine_bio_clinicalbert_trained"] is False
    # Missing-note row (last row in train and test) must have exact zero embedding
    np.testing.assert_allclose(res["z_train"][-1], np.zeros(16, dtype=np.float32))
    np.testing.assert_allclose(res["z_test"][-1], np.zeros(16, dtype=np.float32))
    assert Path(meta["artifacts"]["checkpoint_pt"]).is_file()
    assert Path(meta["artifacts"]["embeddings_test_npz"]).is_file()
