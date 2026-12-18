"""Captum Integrated Gradients token attribution for Branch A Bio_ClinicalBERT."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ml.branch_a_risk.clinical_bert_model import _chunk_cleaned_notes_for_split, uniform_mean_pool
from ml.branch_a_risk.config import ENDPOINTS
from ml.branch_a_risk.data_loader import EndpointDataset, load_endpoint_dataset

from .config import (
    BRANCH_A_ARTIFACTS_DIR,
    IG_DIR,
    IntegratedGradientsConfig,
    PHASE_8_VERSION,
)
from .narrative import build_integrated_gradients_narrative

_ID_REDACTION_PATTERNS = (
    (re.compile(r"\bpatient\s+\d+\b", re.IGNORECASE), "patient [REDACTED_ID]"),
    (re.compile(r"\b(?:mrn|hadm|subject)[_:\s#]*\d+\b", re.IGNORECASE), "[REDACTED_ID]"),
)


def redact_sensitive_token_sequence(token_text: str) -> str:
    """Protect patient information by redacting ID patterns from attribution labels."""
    cleaned = token_text
    for pattern, repl in _ID_REDACTION_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    if cleaned.isdigit() and len(cleaned) >= 4:
        return "[REDACTED_NUM]"
    return cleaned


class _LoadedBertClassifier(nn.Module):
    """Exact inference wrapper restoring saved Bio_ClinicalBERT encoder + linear head."""

    def __init__(self, encoder: nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = uniform_mean_pool(outputs.last_hidden_state, attention_mask)
        return self.classifier(pooled).squeeze(-1)


def load_saved_bert_classifier(
    task_artifacts_dir: Path,
    *,
    custom_tokenizer_and_encoder: tuple[Any, Any] | None = None,
) -> tuple[Any, _LoadedBertClassifier, dict[str, Any]]:
    """Load saved fine-tuned Bio_ClinicalBERT tokenizer and classifier checkpoint."""
    bert_dir = task_artifacts_dir / "clinical_bert"
    meta_path = bert_dir / "metadata.json"
    bert_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    ckpt_dir = bert_dir / "model_checkpoint"
    tok_dir = bert_dir / "tokenizer"
    ckpt = torch.load(
        ckpt_dir / "clinical_bert_classifier.pt",
        map_location="cpu",
        weights_only=True,
    )

    if custom_tokenizer_and_encoder is not None:
        tokenizer, encoder = custom_tokenizer_and_encoder
    else:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
        encoder = AutoModel.from_pretrained(str(ckpt_dir), local_files_only=True)

    hidden_size = int(ckpt.get("hidden_size", getattr(encoder.config, "hidden_size", 768)))
    wrapper = _LoadedBertClassifier(encoder, hidden_size)
    wrapper.load_state_dict(ckpt["model_state_dict"], strict=True)
    wrapper.eval()
    return tokenizer, wrapper, bert_meta


def _merge_wordpiece_attributions(
    tokens: list[str],
    scores: np.ndarray,
    special_tokens: set[str],
) -> list[dict[str, Any]]:
    """Aggregate WordPiece subwords (`##...`) into readable clinical tokens and redact IDs."""
    merged: list[dict[str, Any]] = []
    curr_word = ""
    curr_score = 0.0

    def _flush() -> None:
        nonlocal curr_word, curr_score
        if curr_word:
            safe_tok = redact_sensitive_token_sequence(curr_word)
            merged.append(
                {
                    "token": safe_tok,
                    "attribution": float(curr_score),
                    "direction": "increases_risk" if curr_score >= 0 else "decreases_risk",
                }
            )
            curr_word = ""
            curr_score = 0.0

    for tok, sc in zip(tokens, scores.tolist()):
        if tok in special_tokens:
            _flush()
            continue
        if tok.startswith("##") and curr_word:
            curr_word += tok[2:]
            curr_score += float(sc)
        else:
            _flush()
            curr_word = tok
            curr_score = float(sc)
    _flush()
    return merged


def _tokens_from_ids(tokenizer: Any, input_ids: list[int]) -> tuple[list[str], set[str]]:
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        toks = [str(t) for t in tokenizer.convert_ids_to_tokens(input_ids)]
    elif hasattr(tokenizer, "id_to_token"):
        toks = [str(tokenizer.id_to_token(i)) for i in input_ids]
    else:
        toks = [f"tok_{i}" for i in input_ids]

    special = {"[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>"}
    for attr in ("cls_token", "sep_token", "pad_token"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, str):
            special.add(val)
    return toks, special


def compute_chunk_integrated_gradients(
    model: _LoadedBertClassifier,
    tokenizer: Any,
    chunk: dict[str, Any],
    *,
    n_steps: int = 20,
    internal_batch_size: int = 4,
) -> dict[str, Any]:
    """Compute Captum LayerIntegratedGradients over word embeddings for one chunk."""
    from captum.attr import LayerIntegratedGradients

    model.eval()
    # Trim trailing [PAD] positions (mathematically invariant for masked self-attention/mean pool)
    raw_ids = list(chunk["input_ids"])
    raw_mask = list(chunk["attention_mask"])
    eff_len = max(1, min(len(raw_ids), sum(1 for m in raw_mask if int(m) > 0)))
    trimmed_ids = raw_ids[:eff_len]
    trimmed_mask = raw_mask[:eff_len]

    input_ids = torch.tensor([trimmed_ids], dtype=torch.long)
    attention_mask = torch.tensor([trimmed_mask], dtype=torch.long)

    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    cls_id = int(getattr(tokenizer, "cls_token_id", 101) or 101)
    sep_id = int(getattr(tokenizer, "sep_token_id", 102) or 102)

    # Preserve [CLS] and [SEP] tokens; replace body tokens with [PAD] baseline
    baseline_list = [
        tid if tid in (cls_id, sep_id) else pad_id for tid in trimmed_ids
    ]
    baseline_ids = torch.tensor([baseline_list], dtype=torch.long)

    def _forward(inp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return model(inp, mask)

    with torch.no_grad():
        logit_val = float(_forward(input_ids, attention_mask).item())
        prob_val = float(torch.sigmoid(torch.tensor(logit_val)).item())

    lig = LayerIntegratedGradients(_forward, model.encoder.embeddings.word_embeddings)
    attributions, delta = lig.attribute(
        inputs=input_ids,
        baselines=baseline_ids,
        additional_forward_args=(attention_mask,),
        n_steps=n_steps,
        internal_batch_size=internal_batch_size,
        return_convergence_delta=True,
    )
    # Sum over embedding dim and zero out padding positions
    token_scores = attributions.sum(dim=-1).squeeze(0).detach().numpy().astype(np.float64)
    token_scores = token_scores * attention_mask.squeeze(0).detach().numpy().astype(np.float64)

    tokens, special = _tokens_from_ids(tokenizer, trimmed_ids)
    merged = _merge_wordpiece_attributions(tokens, token_scores, special)

    return {
        "note_id": str(chunk["note_id"]),
        "chunk_index": int(chunk["chunk_index"]),
        "predicted_logit": logit_val,
        "predicted_prob": prob_val,
        "convergence_delta": float(abs(delta.detach().cpu().numpy()).max()),
        "merged_tokens": merged,
    }


def explain_clinical_bert_endpoint(
    dataset: EndpointDataset,
    *,
    cfg: IntegratedGradientsConfig | None = None,
    branch_a_dir: Path = BRANCH_A_ARTIFACTS_DIR,
    output_dir: Path = IG_DIR,
    custom_tokenizer_and_encoder: tuple[Any, Any] | None = None,
    max_patients: int | None = None,
    hadm_ids_filter: set[int] | None = None,
) -> dict[str, Any]:
    """Generate Integrated Gradients token attributions on test clinical notes."""
    ig_cfg = cfg or IntegratedGradientsConfig()
    torch.manual_seed(ig_cfg.random_seed)
    np.random.seed(ig_cfg.random_seed)

    task_dir = branch_a_dir / dataset.task_name
    tokenizer, wrapper, bert_meta = load_saved_bert_classifier(
        task_dir, custom_tokenizer_and_encoder=custom_tokenizer_and_encoder
    )

    test_chunks, _ = _chunk_cleaned_notes_for_split(
        dataset.test,
        tokenizer,
        max_length=int(bert_meta.get("max_length", ig_cfg.max_length)),
        chunk_stride=int(bert_meta.get("chunk_stride", 64)),
    )

    chunks_by_hadm: dict[int, list[dict[str, Any]]] = {}
    for ch in test_chunks:
        chunks_by_hadm.setdefault(int(ch["hadm_id"]), []).append(ch)

    patient_attributions: list[dict[str, Any]] = []
    n_patients = len(dataset.test.hadm_ids)
    limit = min(n_patients, max_patients) if max_patients is not None else n_patients

    deltas: list[float] = []
    processed = 0
    for idx in range(n_patients):
        sid = int(dataset.test.subject_ids[idx])
        hid = int(dataset.test.hadm_ids[idx])
        if hadm_ids_filter is not None and hid not in hadm_ids_filter:
            continue
        if max_patients is not None and processed >= max_patients:
            break
        processed += 1
        adm_chunks = chunks_by_hadm.get(hid, [])

        if not adm_chunks:
            patient_attributions.append(
                {
                    "subject_id": sid,
                    "hadm_id": hid,
                    "split_group": "test",
                    "status": "no_eligible_clinical_notes",
                    "predicted_prob": 0.5,
                    "convergence_delta": None,
                    "top_attributed_tokens": [],
                    "narrative": build_integrated_gradients_narrative(
                        endpoint=dataset.task_name,
                        status="no_eligible_clinical_notes",
                        predicted_p_text=None,
                        top_attributed_tokens=[],
                        convergence_delta=None,
                    ),
                }
            )
            continue

        chunk_results = [
            compute_chunk_integrated_gradients(
                wrapper,
                tokenizer,
                ch,
                n_steps=ig_cfg.n_steps,
                internal_batch_size=ig_cfg.internal_batch_size,
            )
            for ch in adm_chunks
        ]
        avg_prob = float(np.mean([c["predicted_prob"] for c in chunk_results]))
        max_delta = float(np.max([c["convergence_delta"] for c in chunk_results]))
        deltas.append(max_delta)

        # Aggregate signed attribution per redacted token across chunks of this admission
        token_sum: dict[str, float] = {}
        for ch_res in chunk_results:
            for item in ch_res["merged_tokens"]:
                tok = item["token"]
                token_sum[tok] = token_sum.get(tok, 0.0) + float(item["attribution"])

        # Never attribute raw redacted placeholders above clinical phrases; keep full trace sorted cleanly
        ranked_toks = sorted(token_sum.items(), key=lambda kv: -abs(kv[1]))
        top_tokens = [
            {
                "token": tok,
                "attribution": float(val),
                "direction": "increases_risk" if val >= 0 else "decreases_risk",
            }
            for tok, val in ranked_toks[: ig_cfg.top_k_tokens]
        ]
        patient_attributions.append(
            {
                "subject_id": sid,
                "hadm_id": hid,
                "split_group": "test",
                "status": "attributed",
                "chunk_count": len(chunk_results),
                "predicted_prob": avg_prob,
                "convergence_delta": max_delta,
                "top_attributed_tokens": top_tokens,
                "narrative": build_integrated_gradients_narrative(
                    endpoint=dataset.task_name,
                    status="attributed",
                    predicted_p_text=avg_prob,
                    top_attributed_tokens=top_tokens,
                    convergence_delta=max_delta,
                ),
            }
        )

    out_task_dir = output_dir / dataset.task_name
    out_task_dir.mkdir(parents=True, exist_ok=True)
    attr_path = out_task_dir / "test_token_attributions.json"
    summary_path = out_task_dir / "summary.json"

    attr_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase_8_version": PHASE_8_VERSION,
        "endpoint": dataset.task_name,
        "explainer": "captum.attr.LayerIntegratedGradients",
        "explained_split": "test",
        "genuine_bio_clinicalbert": bool(bert_meta.get("genuine_bio_clinicalbert_trained", False)),
        "data_source": dataset.data_source,
        "is_synthetic": dataset.is_synthetic,
        "phi_protection": "Raw clinical note dumps excluded; patient ID tokens redacted.",
        "n_steps": ig_cfg.n_steps,
        "mean_convergence_delta": float(np.mean(deltas)) if deltas else None,
        "patient_attributions": patient_attributions,
    }
    summary_payload = {
        "generated_at_utc": attr_payload["generated_at_utc"],
        "endpoint": dataset.task_name,
        "genuine_bio_clinicalbert": attr_payload["genuine_bio_clinicalbert"],
        "is_synthetic": dataset.is_synthetic,
        "evaluated_admissions": len(patient_attributions),
        "attributed_admissions": sum(1 for p in patient_attributions if p["status"] == "attributed"),
        "missing_note_admissions": sum(
            1 for p in patient_attributions if p["status"] == "no_eligible_clinical_notes"
        ),
        "mean_convergence_delta": attr_payload["mean_convergence_delta"],
        "artifacts": {
            "test_token_attributions_json": str(attr_path),
            "summary_json": str(summary_path),
        },
    }

    attr_path.write_text(json.dumps(attr_payload, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "endpoint": dataset.task_name,
        "patient_attributions": patient_attributions,
        "mean_convergence_delta": attr_payload["mean_convergence_delta"],
        "artifacts": summary_payload["artifacts"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Captum Integrated Gradients attributions for Branch A Bio_ClinicalBERT."
    )
    parser.add_argument("--task", default="all", choices=["all", *ENDPOINTS])
    parser.add_argument("--n-steps", type=int, default=20)
    parser.add_argument("--branch-a-dir", type=Path, default=BRANCH_A_ARTIFACTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=IG_DIR)
    args = parser.parse_args(argv)

    cfg = IntegratedGradientsConfig(n_steps=args.n_steps)
    tasks = ENDPOINTS if args.task == "all" else (args.task,)
    for task_name in tasks:
        ds = load_endpoint_dataset(task_name)
        res = explain_clinical_bert_endpoint(
            ds, cfg=cfg, branch_a_dir=args.branch_a_dir, output_dir=args.output_dir
        )
        print(
            f"[IntegratedGradients:{task_name}] patients={len(res['patient_attributions'])} | "
            f"mean_delta={res['mean_convergence_delta']:.4e} | saved={res['artifacts']['test_token_attributions_json']}"
        )
    return 0


if __name__ == "__main__":
    from ml.explainability.integrated_gradients import main as _pkg_main

    raise SystemExit(_pkg_main())
