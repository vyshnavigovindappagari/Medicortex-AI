"""Bio_ClinicalBERT clinical note encoder, uniform mean pooling, and fine-tuning."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import (
    BRANCH_A_ARTIFACTS_DIR,
    BRANCH_A_VERSION,
    ClinicalBertConfig,
    ENDPOINTS,
    PREPROCESSING_ARTIFACTS_DIR,
    PROCESSED_DIR,
)
from .data_loader import EndpointDataset, EndpointSplitData, load_endpoint_dataset


class PretrainedModelUnavailableError(RuntimeError):
    """Raised when genuine pretrained Bio_ClinicalBERT tokenizer/weights cannot be loaded."""


def _chunk_cleaned_notes_for_split(
    split_data: EndpointSplitData,
    tokenizer: Any,
    max_length: int = 512,
    chunk_stride: int = 64,
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Tokenize cleaned notes with genuine Bio_ClinicalBERT tokenizer into <=512 token chunks."""
    body_max = max(1, max_length - 2)
    step = max(1, body_max - min(chunk_stride, body_max - 1))
    cls_id = int(tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 101)
    sep_id = int(tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    label_by_hadm = {
        int(h): int(y) for h, y in zip(split_data.hadm_ids, split_data.y)
    }
    chunk_records: list[dict[str, Any]] = []
    chunks_per_hadm: dict[int, int] = {}

    for row in split_data.cleaned_notes.itertuples(index=False):
        hadm_id = int(row.hadm_id)
        if hadm_id not in label_by_hadm:
            continue
        body_ids = list(tokenizer.encode(str(row.cleaned_text), add_special_tokens=False))
        if not body_ids:
            continue

        windows: list[list[int]] = []
        if len(body_ids) <= body_max:
            windows.append(body_ids)
        else:
            start = 0
            while start < len(body_ids):
                windows.append(body_ids[start : start + body_max])
                if start + body_max >= len(body_ids):
                    break
                start += step

        for chunk_idx, win in enumerate(windows):
            seq = [cls_id, *win, sep_id]
            pad_len = max_length - len(seq)
            input_ids = seq + [pad_id] * pad_len
            attention_mask = [1] * len(seq) + [0] * pad_len
            chunk_records.append(
                {
                    "hadm_id": hadm_id,
                    "subject_id": int(row.subject_id),
                    "note_id": str(row.note_id),
                    "chunk_index": chunk_idx,
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "label": label_by_hadm[hadm_id],
                }
            )
            chunks_per_hadm[hadm_id] = chunks_per_hadm.get(hadm_id, 0) + 1

    return chunk_records, chunks_per_hadm


def uniform_mean_pool(token_embeddings: Any, attention_mask: Any) -> Any:
    """Uniform mean pooling over valid non-padding token embeddings."""
    mask = attention_mask.unsqueeze(-1).to(dtype=token_embeddings.dtype)
    summed = (token_embeddings * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def aggregate_chunk_embeddings_to_admissions(
    hadm_ids_ordered: np.ndarray,
    chunk_hadm_ids: list[int],
    chunk_embeddings: np.ndarray,
    chunk_probs: np.ndarray,
    hidden_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically average chunk embeddings/probs per admission; zero-fill missing notes."""
    emb_by_hadm: dict[int, list[np.ndarray]] = {}
    prob_by_hadm: dict[int, list[float]] = {}

    for hid, emb, prob in zip(chunk_hadm_ids, chunk_embeddings, chunk_probs):
        emb_by_hadm.setdefault(int(hid), []).append(emb)
        prob_by_hadm.setdefault(int(hid), []).append(float(prob))

    n_adm = len(hadm_ids_ordered)
    z_t = np.zeros((n_adm, hidden_size), dtype=np.float32)
    p_text = np.full((n_adm,), 0.5, dtype=np.float64)

    for idx, hid in enumerate(hadm_ids_ordered):
        h_int = int(hid)
        if h_int in emb_by_hadm:
            z_t[idx] = np.mean(np.stack(emb_by_hadm[h_int], axis=0), axis=0)
            p_text[idx] = float(np.mean(prob_by_hadm[h_int]))
    return z_t, p_text


def load_pretrained_bio_clinical_bert(
    model_name: str,
    local_files_only: bool = False,
) -> tuple[Any, Any]:
    """Load genuine pretrained Bio_ClinicalBERT tokenizer and encoder; fail explicitly if unavailable."""
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise PretrainedModelUnavailableError(
            "transformers library is not installed; cannot load Bio_ClinicalBERT."
        ) from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        encoder = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        return tokenizer, encoder
    except Exception as exc:
        raise PretrainedModelUnavailableError(
            f"Unable to load pretrained '{model_name}' (local_files_only={local_files_only}): "
            f"{type(exc).__name__}: {exc}. Do not substitute fake/random weights."
        ) from exc


def train_and_extract_clinical_bert(
    dataset: EndpointDataset,
    *,
    cfg: ClinicalBertConfig | None = None,
    output_root: Path = BRANCH_A_ARTIFACTS_DIR,
    local_files_only: bool = False,
    custom_tokenizer_and_encoder: tuple[Any, Any] | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Fine-tune Bio_ClinicalBERT on governed training notes and extract z_t embeddings."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise PretrainedModelUnavailableError(
            "PyTorch ('torch') is not installed; cannot run Bio_ClinicalBERT training."
        ) from exc

    bert_cfg = cfg or ClinicalBertConfig()
    torch.manual_seed(bert_cfg.random_seed)
    np.random.seed(bert_cfg.random_seed)

    if custom_tokenizer_and_encoder is not None:
        if not smoke_test:
            raise ValueError(
                "custom_tokenizer_and_encoder is permitted only when smoke_test=True."
            )
        tokenizer, encoder = custom_tokenizer_and_encoder
    else:
        tokenizer, encoder = load_pretrained_bio_clinical_bert(
            bert_cfg.model_name, local_files_only=local_files_only
        )

    hidden_size = int(getattr(encoder.config, "hidden_size", bert_cfg.hidden_size))
    device = torch.device("cpu")

    class _BertNoteClassifier(nn.Module):
        def __init__(self, base_encoder: nn.Module, dim: int) -> None:
            super().__init__()
            self.encoder = base_encoder
            self.classifier = nn.Linear(dim, 1)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = uniform_mean_pool(outputs.last_hidden_state, attention_mask)
            logits = self.classifier(pooled).squeeze(-1)
            return logits, pooled

    model = _BertNoteClassifier(encoder, hidden_size).to(device)

    # Prepare tokenized chunks for train/val/test using original cleaned notes
    train_chunks, _ = _chunk_cleaned_notes_for_split(
        dataset.train, tokenizer, bert_cfg.max_length, bert_cfg.chunk_stride
    )
    val_chunks, _ = _chunk_cleaned_notes_for_split(
        dataset.val, tokenizer, bert_cfg.max_length, bert_cfg.chunk_stride
    )
    test_chunks, _ = _chunk_cleaned_notes_for_split(
        dataset.test, tokenizer, bert_cfg.max_length, bert_cfg.chunk_stride
    )

    if not train_chunks:
        raise ValueError(f"No eligible training clinical notes available for {dataset.task_name}.")

    # Internal patient-grouped split inside training set for loss logging (official val stays untouched!)
    chunk_subjects = np.array([c["subject_id"] for c in train_chunks])
    unique_tr_subs = len(np.unique(chunk_subjects))
    if unique_tr_subs >= 4:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=bert_cfg.random_seed)
        fit_idx, inner_val_idx = next(gss.split(np.zeros(len(train_chunks)), groups=chunk_subjects))
    else:
        fit_idx = np.arange(len(train_chunks))
        inner_val_idx = np.array([], dtype=int)

    fit_chunks = [train_chunks[i] for i in fit_idx]
    inner_val_chunks = [train_chunks[i] for i in inner_val_idx]

    y_fit = np.array([c["label"] for c in fit_chunks], dtype=np.float32)
    n_pos = int((y_fit == 1).sum())
    n_neg = int((y_fit == 0).sum())
    pos_weight = torch.tensor([float(n_neg) / float(max(1, n_pos))], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=bert_cfg.learning_rate, weight_decay=bert_cfg.weight_decay
    )

    def _iter_batches(chunks: list[dict[str, Any]], bs: int, shuffle: bool) -> list[list[dict[str, Any]]]:
        order = np.arange(len(chunks))
        if shuffle:
            rng = np.random.default_rng(bert_cfg.random_seed)
            rng.shuffle(order)
        return [[chunks[j] for j in order[i : i + bs]] for i in range(0, len(order), bs)]

    history: list[dict[str, float]] = []
    for epoch in range(bert_cfg.epochs):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in _iter_batches(fit_chunks, bert_cfg.batch_size, shuffle=True):
            inp = torch.tensor([b["input_ids"] for b in batch], dtype=torch.long, device=device)
            att = torch.tensor([b["attention_mask"] for b in batch], dtype=torch.long, device=device)
            lbl = torch.tensor([b["label"] for b in batch], dtype=torch.float32, device=device)

            optimizer.zero_grad()
            logits, _ = model(inp, att)
            loss = criterion(logits, lbl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1

        train_loss = total_loss / max(1, steps)
        inner_val_loss: float | None = None
        if inner_val_chunks:
            model.eval()
            val_loss_sum = 0.0
            val_steps = 0
            with torch.no_grad():
                for batch in _iter_batches(inner_val_chunks, bert_cfg.batch_size, shuffle=False):
                    inp = torch.tensor([b["input_ids"] for b in batch], dtype=torch.long, device=device)
                    att = torch.tensor([b["attention_mask"] for b in batch], dtype=torch.long, device=device)
                    lbl = torch.tensor([b["label"] for b in batch], dtype=torch.float32, device=device)
                    logits, _ = model(inp, att)
                    val_loss_sum += float(criterion(logits, lbl).item())
                    val_steps += 1
            inner_val_loss = val_loss_sum / max(1, val_steps)

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 6),
                "internal_val_loss": round(inner_val_loss, 6) if inner_val_loss is not None else None,
            }
        )

    def _encode_split(split_data: EndpointSplitData, chunks: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        if not chunks:
            return (
                np.zeros((len(split_data.hadm_ids), hidden_size), dtype=np.float32),
                np.full((len(split_data.hadm_ids),), 0.5, dtype=np.float64),
            )
        model.eval()
        all_embs: list[np.ndarray] = []
        all_probs: list[np.ndarray] = []
        chunk_hadms = [c["hadm_id"] for c in chunks]
        with torch.no_grad():
            for batch in _iter_batches(chunks, bert_cfg.batch_size, shuffle=False):
                inp = torch.tensor([b["input_ids"] for b in batch], dtype=torch.long, device=device)
                att = torch.tensor([b["attention_mask"] for b in batch], dtype=torch.long, device=device)
                logits, pooled = model(inp, att)
                probs = torch.sigmoid(logits).cpu().numpy()
                all_embs.append(pooled.cpu().numpy())
                all_probs.append(probs)
        return aggregate_chunk_embeddings_to_admissions(
            split_data.hadm_ids,
            chunk_hadms,
            np.concatenate(all_embs, axis=0),
            np.concatenate(all_probs, axis=0),
            hidden_size,
        )

    z_train, p_text_train = _encode_split(dataset.train, train_chunks)
    z_val, p_text_val = _encode_split(dataset.val, val_chunks)
    z_test, p_text_test = _encode_split(dataset.test, test_chunks)

    # Save checkpoints, tokenizer, embeddings, and text-only predictions
    task_dir = output_root / dataset.task_name
    bert_dir = task_dir / "clinical_bert"
    ckpt_dir = bert_dir / "model_checkpoint"
    tok_dir = bert_dir / "tokenizer"
    pred_dir = task_dir / "predictions"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "hidden_size": hidden_size,
            "model_name": bert_cfg.model_name,
            "smoke_test": smoke_test,
        },
        ckpt_dir / "clinical_bert_classifier.pt",
    )
    if hasattr(encoder, "save_pretrained"):
        encoder.save_pretrained(ckpt_dir)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(tok_dir)

    for sp_name, sp_data, z_arr, p_arr in (
        ("train", dataset.train, z_train, p_text_train),
        ("val", dataset.val, z_val, p_text_val),
        ("test", dataset.test, z_test, p_text_test),
    ):
        np.savez_compressed(
            bert_dir / f"embeddings_{sp_name}.npz",
            subject_id=sp_data.subject_ids,
            hadm_id=sp_data.hadm_ids,
            z_t=z_arr,
            missing_note_flag=sp_data.missing_note_flag,
        )
        pd.DataFrame(
            {
                "subject_id": sp_data.subject_ids,
                "hadm_id": sp_data.hadm_ids,
                "p_text": p_arr,
                "missing_note_flag": sp_data.missing_note_flag,
                "y_true": sp_data.y,
            }
        ).to_csv(pred_dir / f"clinical_bert_{sp_name}.csv", index=False)

    metadata = {
        "model_name": "bio_clinical_bert_note_encoder",
        "pretrained_identifier": bert_cfg.model_name,
        "genuine_bio_clinicalbert_trained": not smoke_test,
        "is_smoke_test": smoke_test,
        "branch_a_version": BRANCH_A_VERSION,
        "endpoint": dataset.task_name,
        "data_source": dataset.data_source,
        "is_synthetic": dataset.is_synthetic,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": bert_cfg.random_seed,
        "hidden_size": hidden_size,
        "max_length": bert_cfg.max_length,
        "chunk_stride": bert_cfg.chunk_stride,
        "pooling": "uniform_mean_over_non_padding_tokens_then_admission_mean",
        "training_history": history,
        "chunk_counts": {
            "train": len(train_chunks),
            "val": len(val_chunks),
            "test": len(test_chunks),
        },
        "artifacts": {
            "checkpoint_pt": str(ckpt_dir / "clinical_bert_classifier.pt"),
            "tokenizer_dir": str(tok_dir),
            "embeddings_train_npz": str(bert_dir / "embeddings_train.npz"),
            "embeddings_val_npz": str(bert_dir / "embeddings_val.npz"),
            "embeddings_test_npz": str(bert_dir / "embeddings_test.npz"),
        },
    }
    meta_path = bert_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return {
        "metadata": metadata,
        "metadata_path": str(meta_path),
        "z_train": z_train,
        "z_val": z_val,
        "z_test": z_test,
        "p_text_train": p_text_train,
        "p_text_val": p_text_val,
        "p_text_test": p_text_test,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Bio_ClinicalBERT and extract note embeddings.")
    parser.add_argument("--task", default="all", choices=["all", *ENDPOINTS])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--preproc-artifacts-dir", type=Path, default=PREPROCESSING_ARTIFACTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=BRANCH_A_ARTIFACTS_DIR)
    args = parser.parse_args(argv)

    tasks = ENDPOINTS if args.task == "all" else (args.task,)
    for task_name in tasks:
        ds = load_endpoint_dataset(
            task_name,
            processed_dir=args.processed_dir,
            artifacts_dir=args.preproc_artifacts_dir,
        )
        res = train_and_extract_clinical_bert(
            ds,
            output_root=args.output_dir,
            local_files_only=args.local_files_only,
        )
        meta = res["metadata"]
        print(
            f"[Bio_ClinicalBERT:{task_name}] hidden={meta['hidden_size']} | "
            f"chunks=(tr:{meta['chunk_counts']['train']}, va:{meta['chunk_counts']['val']}, te:{meta['chunk_counts']['test']}) | "
            f"genuine={meta['genuine_bio_clinicalbert_trained']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
