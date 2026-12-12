"""Heterogeneous Patient-Diagnosis-Medication knowledge graph builder with leakage controls.

Constructs PyTorch Geometric HeteroData objects with exactly three node types
(`patient`, `diagnosis`, `medication`) and three directed edge types:
1. `(patient, has_diagnosis, diagnosis)`
2. `(patient, received_medication, medication)`
3. `(diagnosis, associated_with, medication)`

Enforces patient-level train/val/test isolation, strict pre-index temporal rules,
canonical ingredient normalization, and mandatory target edge masking.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ml.data_pipeline.ingestion import ingest_clinical_data
from ml.data_pipeline.item_mapping import get_itemids_for_feature
from ml.data_pipeline.medication_normalizer import (
    load_reference_ingredient_vocabulary,
    normalize_medications,
)
from ml.data_pipeline.splitter import assign_patient_splits
from ml.data_pipeline.synthetic_generator import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_pipeline_config
from ml.data_pipeline.temporal_gatekeeper import gatekeep_mortality, gatekeep_readmission
from ml.data_pipeline.validation import validate_and_build_cohort

from .config import (
    CONTRAINDICATIONS_SAMPLE_PATH,
    DRUGBANK_SAMPLE_PATH,
    GraphConfig,
)

EDGE_PATIENT_DIAGNOSIS: tuple[str, str, str] = ("patient", "has_diagnosis", "diagnosis")
EDGE_PATIENT_MEDICATION: tuple[str, str, str] = ("patient", "received_medication", "medication")
EDGE_DIAGNOSIS_MEDICATION: tuple[str, str, str] = ("diagnosis", "associated_with", "medication")

REQUIRED_NODE_TYPES: tuple[str, ...] = ("patient", "diagnosis", "medication")
REQUIRED_EDGE_TYPES: tuple[tuple[str, str, str], ...] = (
    EDGE_PATIENT_DIAGNOSIS,
    EDGE_PATIENT_MEDICATION,
    EDGE_DIAGNOSIS_MEDICATION,
)


@dataclass
class SplitGraphBundle:
    """Graph and leakage-verified ground-truth targets for one data split."""

    split_name: str
    data: Any  # torch_geometric.data.HeteroData
    subject_ids: np.ndarray
    hadm_ids: np.ndarray
    patient_contexts: list[dict[str, Any]]
    target_edges: list[tuple[int, int]]  # (patient_node_idx, med_node_idx) masked targets
    masked_edge_count: int
    stats: dict[str, Any]


@dataclass
class HeteroGraphDataset:
    """Complete split-isolated Branch B heterogeneous graph bundle."""

    task_name: str
    data_source: str
    is_synthetic: bool
    diagnosis_vocab: dict[str, int]  # icd_code -> diag_node_idx (0 reserved for <UNK>)
    diagnosis_names: list[str]
    medication_vocab: dict[int, int]  # ingredient_id -> med_node_idx
    medication_catalog: list[dict[str, Any]]
    diag_med_edge_index: Any  # Tensor [2, E] computed ONLY from train subjects
    splits: dict[str, SplitGraphBundle]
    leakage_audit: dict[str, Any]


def _encode_patient_features(admissions_df: pd.DataFrame) -> np.ndarray:
    """Build strictly non-identifying pre-index patient features (never subject_id/hadm_id)."""
    if admissions_df.empty:
        return np.zeros((0, 4), dtype=np.float32)

    ages = pd.to_numeric(admissions_df["age_at_admission"], errors="coerce").fillna(60.0)
    age_scaled = np.clip(ages.to_numpy(dtype=np.float32), 18.0, 89.0) / 100.0
    is_female = (
        admissions_df["gender"].astype(str).str.upper().str.startswith("F").to_numpy(dtype=np.float32)
        if "gender" in admissions_df.columns
        else np.zeros(len(admissions_df), dtype=np.float32)
    )
    age_89 = (
        admissions_df["is_age_89_plus"].astype(bool).to_numpy(dtype=np.float32)
        if "is_age_89_plus" in admissions_df.columns
        else np.zeros(len(admissions_df), dtype=np.float32)
    )
    bias = np.ones(len(admissions_df), dtype=np.float32)
    return np.stack([bias, age_scaled, is_female, age_89], axis=1).astype(np.float32)


def _extract_pre_index_labs(
    labevents_df: pd.DataFrame,
    hadm_id: int,
) -> dict[str, float]:
    """Extract latest pre-index creatinine and INR values for deterministic safety checks."""
    out: dict[str, float] = {}
    if labevents_df.empty:
        return out
    sub = labevents_df[labevents_df["hadm_id"].astype(int) == int(hadm_id)].copy()
    if sub.empty:
        return out
    sub = sub.sort_values("charttime")
    # Centralized creatinine & INR item IDs from ml/config/clinical_mappings.yaml
    for key in ("creatinine", "inr"):
        itemids = get_itemids_for_feature(key)
        rows = sub[sub["itemid"].astype(int).isin(itemids)]
        if rows.empty:
            continue
        val = pd.to_numeric(rows["valuenum"], errors="coerce").dropna()
        if not val.empty:
            out[key] = float(val.iloc[-1])
    return out


def build_inductive_patient_subgraph(
    *,
    diagnoses_icd: list[str],
    historical_ingredient_ids: list[int],
    diagnosis_vocab: Mapping[str, int],
    medication_vocab: Mapping[int, int],
    diag_med_edge_index: Any,
    patient_age: float | None = 60.0,
    gender: str | None = None,
    is_age_89_plus: bool = False,
) -> Any:
    """Build an inductive HeteroData subgraph for an unseen patient without retraining.

    Contains zero target medications and zero subject identifiers in learned features.
    """
    import torch
    from torch_geometric.data import HeteroData

    num_diag = len(diagnosis_vocab)
    num_med = len(medication_vocab)

    age_val = float(np.clip(patient_age if patient_age is not None else 60.0, 18.0, 89.0)) / 100.0
    is_fem = 1.0 if (gender or "").strip().upper().startswith("F") else 0.0
    flag_89 = 1.0 if is_age_89_plus else 0.0
    patient_x = torch.tensor([[1.0, age_val, is_fem, flag_89]], dtype=torch.float32)

    diag_indices = sorted(
        {diagnosis_vocab.get(str(code).strip(), 0) for code in diagnoses_icd if str(code).strip()}
    )
    med_indices = sorted(
        {medication_vocab[int(ing)] for ing in historical_ingredient_ids if int(ing) in medication_vocab}
    )

    data = HeteroData()
    data["patient"].x = patient_x
    data["diagnosis"].x = torch.eye(num_diag, dtype=torch.float32)
    data["medication"].x = torch.eye(num_med, dtype=torch.float32)

    if diag_indices:
        data[EDGE_PATIENT_DIAGNOSIS].edge_index = torch.tensor(
            [[0] * len(diag_indices), diag_indices], dtype=torch.long
        )
    else:
        data[EDGE_PATIENT_DIAGNOSIS].edge_index = torch.zeros((2, 0), dtype=torch.long)

    if med_indices:
        data[EDGE_PATIENT_MEDICATION].edge_index = torch.tensor(
            [[0] * len(med_indices), med_indices], dtype=torch.long
        )
    else:
        data[EDGE_PATIENT_MEDICATION].edge_index = torch.zeros((2, 0), dtype=torch.long)

    if isinstance(diag_med_edge_index, torch.Tensor):
        data[EDGE_DIAGNOSIS_MEDICATION].edge_index = diag_med_edge_index.clone()
    else:
        data[EDGE_DIAGNOSIS_MEDICATION].edge_index = torch.tensor(
            diag_med_edge_index, dtype=torch.long
        )

    assert tuple(data.node_types) == REQUIRED_NODE_TYPES
    assert set(data.edge_types) == set(REQUIRED_EDGE_TYPES)
    return data


def _build_split_graph(
    *,
    split_name: str,
    admissions_df: pd.DataFrame,
    diagnoses_df: pd.DataFrame,
    meds_mapped_df: pd.DataFrame,
    rx_raw_df: pd.DataFrame,
    labevents_df: pd.DataFrame,
    diagnosis_vocab: Mapping[str, int],
    medication_vocab: Mapping[int, int],
    diag_med_edge_index: Any,
) -> SplitGraphBundle:
    """Build HeteroData graph for a split with target medication edges strictly masked."""
    import torch
    from torch_geometric.data import HeteroData

    sub_adm = admissions_df[admissions_df["split_group"] == split_name].sort_values(
        ["subject_id", "admittime", "hadm_id"]
    ).reset_index(drop=True)
    hadm_to_u = {int(row.hadm_id): idx for idx, row in enumerate(sub_adm.itertuples(index=False))}

    # Diagnosis edges strictly from pre-index non-billing diagnoses
    pd_src: list[int] = []
    pd_dst: list[int] = []
    diag_by_hadm: dict[int, list[str]] = {}
    if not diagnoses_df.empty:
        for row in diagnoses_df.itertuples(index=False):
            hid = int(row.hadm_id)
            if hid not in hadm_to_u:
                continue
            dx_source = str(getattr(row, "diagnosis_source", "current_pre_index"))
            if bool(getattr(row, "is_billing_code", False)) and dx_source != "prior_admission_history":
                raise AssertionError("Billing diagnosis code leaked into pre-index graph!")
            code = str(row.icd_code).strip()
            diag_by_hadm.setdefault(hid, []).append(code)
            d_idx = diagnosis_vocab.get(code, 0)
            pd_src.append(hadm_to_u[hid])
            pd_dst.append(d_idx)

    # Deduplicate (patient, diagnosis) edges deterministically
    pd_pairs = sorted(set(zip(pd_src, pd_dst)))

    # Medication normalization: ONLY mapped canonical ingredients enter graph.
    # Observed history (is_historical=True) -> message-passing edges;
    # Target prescriptions (is_historical=False) -> target_edges (MASKED from graph!).
    pm_obs_pairs_set: set[tuple[int, int]] = set()
    pm_target_pairs_set: set[tuple[int, int]] = set()
    hist_ings_by_hadm: dict[int, set[int]] = {}
    target_ings_by_hadm: dict[int, set[int]] = {}
    masked_edge_count = 0

    for row in meds_mapped_df.itertuples(index=False):
        hid = int(row.hadm_id)
        if hid not in hadm_to_u:
            continue
        if str(row.mapping_status) != "mapped" or pd.isna(row.ingredient_id):
            continue
        ing_id = int(row.ingredient_id)
        if ing_id not in medication_vocab:
            continue
        u_idx = hadm_to_u[hid]
        m_idx = medication_vocab[ing_id]
        if bool(row.is_historical):
            pm_obs_pairs_set.add((u_idx, m_idx))
            hist_ings_by_hadm.setdefault(hid, set()).add(ing_id)
        else:
            pm_target_pairs_set.add((u_idx, m_idx))
            target_ings_by_hadm.setdefault(hid, set()).add(ing_id)
            masked_edge_count += 1

    # Strict target-edge masking invariant: never allow a target edge in message passing
    pm_obs_pairs = sorted(pm_obs_pairs_set - pm_target_pairs_set)
    target_edges = sorted(pm_target_pairs_set)
    assert set(pm_obs_pairs).isdisjoint(set(target_edges)), (
        "Target Patient->Medication edge leaked into message-passing graph!"
    )

    num_diag = len(diagnosis_vocab)
    num_med = len(medication_vocab)

    data = HeteroData()
    data["patient"].x = torch.tensor(_encode_patient_features(sub_adm), dtype=torch.float32)
    data["diagnosis"].x = torch.eye(num_diag, dtype=torch.float32)
    data["medication"].x = torch.eye(num_med, dtype=torch.float32)

    data[EDGE_PATIENT_DIAGNOSIS].edge_index = (
        torch.tensor(
            [[p[0] for p in pd_pairs], [p[1] for p in pd_pairs]], dtype=torch.long
        )
        if pd_pairs
        else torch.zeros((2, 0), dtype=torch.long)
    )
    data[EDGE_PATIENT_MEDICATION].edge_index = (
        torch.tensor(
            [[p[0] for p in pm_obs_pairs], [p[1] for p in pm_obs_pairs]], dtype=torch.long
        )
        if pm_obs_pairs
        else torch.zeros((2, 0), dtype=torch.long)
    )
    data[EDGE_DIAGNOSIS_MEDICATION].edge_index = diag_med_edge_index.clone()

    assert set(data.node_types) == set(REQUIRED_NODE_TYPES)
    assert set(data.edge_types) == set(REQUIRED_EDGE_TYPES)

    # Extract per-admission context metadata (for unseen/held-out evaluation & safety checks)
    contexts: list[dict[str, Any]] = []
    for idx, row in enumerate(sub_adm.itertuples(index=False)):
        hid = int(row.hadm_id)
        labs = _extract_pre_index_labs(labevents_df, hid)
        rx_sub = rx_raw_df[rx_raw_df["hadm_id"].astype(int) == hid]
        routes = sorted(
            {str(r).strip().upper() for r in rx_sub["route"].dropna().tolist() if str(r).strip()}
        ) if "route" in rx_sub.columns else []
        contexts.append(
            {
                "patient_node_idx": idx,
                "subject_id": int(row.subject_id),
                "hadm_id": hid,
                "age_at_admission": float(row.age_at_admission) if pd.notna(row.age_at_admission) else None,
                "gender": str(row.gender) if hasattr(row, "gender") else None,
                "is_age_89_plus": bool(row.is_age_89_plus) if hasattr(row, "is_age_89_plus") else False,
                "diagnoses_icd": sorted(set(diag_by_hadm.get(hid, []))),
                "historical_ingredient_ids": sorted(hist_ings_by_hadm.get(hid, set())),
                "target_ingredient_ids": sorted(target_ings_by_hadm.get(hid, set())),
                "creatinine": labs.get("creatinine"),
                "inr": labs.get("inr"),
                "observed_routes": routes,
            }
        )

    stats = {
        "split": split_name,
        "patient_nodes": int(len(sub_adm)),
        "unique_subjects": int(sub_adm["subject_id"].nunique()) if not sub_adm.empty else 0,
        "diagnosis_nodes": num_diag,
        "medication_nodes": num_med,
        "has_diagnosis_edges": int(len(pd_pairs)),
        "observed_received_medication_edges": int(len(pm_obs_pairs)),
        "masked_target_medication_edges": int(len(target_edges)),
        "diagnosis_associated_with_medication_edges": int(diag_med_edge_index.shape[1]),
    }

    return SplitGraphBundle(
        split_name=split_name,
        data=data,
        subject_ids=sub_adm["subject_id"].to_numpy(dtype=np.int64),
        hadm_ids=sub_adm["hadm_id"].to_numpy(dtype=np.int64),
        patient_contexts=contexts,
        target_edges=target_edges,
        masked_edge_count=masked_edge_count,
        stats=stats,
    )


def build_branch_b_graphs(
    *,
    cfg: GraphConfig | None = None,
    source_dir: Path | None = None,
    note_dir: Path | None = None,
    drugbank_path: Path = DRUGBANK_SAMPLE_PATH,
    contraindications_path: Path = CONTRAINDICATIONS_SAMPLE_PATH,
    pipeline_config_path: Path = DEFAULT_CONFIG_PATH,
) -> HeteroGraphDataset:
    """Build split-isolated heterogeneous Patient-Diagnosis-Medication graphs from governed data."""
    import torch

    g_cfg = cfg or GraphConfig()
    p_cfg = load_pipeline_config(pipeline_config_path)
    dataset_cfg = p_cfg.get("dataset", {})

    norm_source = g_cfg.data_source.strip().lower()
    if source_dir is None:
        if norm_source == "mimic_iv":
            source_dir = PROJECT_ROOT / dataset_cfg.get("mimic_iv_raw_dir", "data/raw/mimic_iv")
        else:
            source_dir = PROJECT_ROOT / dataset_cfg.get("synthetic_dir", "data/raw/synthetic")
    if note_dir is None and norm_source == "mimic_iv":
        note_dir = PROJECT_ROOT / dataset_cfg.get("mimic_iv_note_dir", "data/raw/mimic_iv_note")

    raw_bundle = ingest_clinical_data(
        data_source=norm_source,
        source_dir=source_dir,
        note_dir=note_dir,
        age_cap=int(p_cfg["cohort"].get("mimic_iv_age_cap", 89)),
    )
    validated_bundle, _ = validate_and_build_cohort(
        raw_bundle,
        min_age_years=int(p_cfg["cohort"]["min_age_years"]),
        age_cap=int(p_cfg["cohort"].get("mimic_iv_age_cap", 89)),
        readmission_window_days=int(p_cfg["task_indices"]["readmission_30d"]["window_days"]),
    )
    split_bundle, _ = assign_patient_splits(
        validated_bundle,
        train_ratio=float(p_cfg["splits"]["train_ratio"]),
        val_ratio=float(p_cfg["splits"]["val_ratio"]),
        test_ratio=float(p_cfg["splits"]["test_ratio"]),
        random_seed=int(g_cfg.random_seed),
        save_artifacts=False,
    )
    task_data = (
        gatekeep_mortality(split_bundle)
        if g_cfg.task_name == "mortality"
        else gatekeep_readmission(split_bundle)
    )

    # Merge gender into task admissions for non-identifying demographic features
    adm_with_gender = task_data.admissions.merge(
        split_bundle.patients[["subject_id", "gender"]],
        on="subject_id",
        how="left",
    )

    vocab_lookup, vocab_prov = load_reference_ingredient_vocabulary(
        drugbank_path, contraindications_path
    )
    meds_mapped_df, med_summary = normalize_medications(task_data, vocab_lookup)

    # Build canonical Medication vocabulary strictly from reference + train mapped ingredients
    ing_by_id: dict[int, dict[str, Any]] = {}
    for entries in vocab_lookup.values():
        for entry in entries:
            ing_id = int(entry["ingredient_id"])
            ing_by_id[ing_id] = dict(entry)
    sorted_ing_ids = sorted(ing_by_id.keys())
    medication_vocab = {ing_id: idx for idx, ing_id in enumerate(sorted_ing_ids)}
    medication_catalog = [ing_by_id[ing_id] for ing_id in sorted_ing_ids]

    # Build Diagnosis vocabulary strictly from TRAINING pre-index non-billing diagnoses (+ <UNK> at 0)
    train_hadms = set(
        adm_with_gender.loc[adm_with_gender["split_group"] == "train", "hadm_id"].astype(int)
    )
    train_diags = task_data.diagnoses[task_data.diagnoses["hadm_id"].astype(int).isin(train_hadms)]
    train_codes = sorted({str(c).strip() for c in train_diags["icd_code"].dropna().tolist() if str(c).strip()})
    diagnosis_names = ["<UNK>", *train_codes]
    diagnosis_vocab = {code: idx for idx, code in enumerate(diagnosis_names)}

    # Build Diagnosis -> Medication edges strictly using TRAINING admissions ONLY (no val/test leakage!)
    train_meds = meds_mapped_df[meds_mapped_df["hadm_id"].astype(int).isin(train_hadms)]
    diag_by_train_hadm: dict[int, set[str]] = {}
    for row in train_diags.itertuples(index=False):
        diag_by_train_hadm.setdefault(int(row.hadm_id), set()).add(str(row.icd_code).strip())

    dm_pairs_set: set[tuple[int, int]] = set()
    for row in train_meds.itertuples(index=False):
        if str(row.mapping_status) != "mapped" or pd.isna(row.ingredient_id):
            continue
        ing_id = int(row.ingredient_id)
        if ing_id not in medication_vocab:
            continue
        m_idx = medication_vocab[ing_id]
        for code in diag_by_train_hadm.get(int(row.hadm_id), set()):
            d_idx = diagnosis_vocab.get(code, 0)
            dm_pairs_set.add((d_idx, m_idx))

    dm_pairs = sorted(dm_pairs_set)
    diag_med_edge_index = (
        torch.tensor([[p[0] for p in dm_pairs], [p[1] for p in dm_pairs]], dtype=torch.long)
        if dm_pairs
        else torch.zeros((2, 0), dtype=torch.long)
    )

    splits: dict[str, SplitGraphBundle] = {}
    for sp in ("train", "val", "test"):
        splits[sp] = _build_split_graph(
            split_name=sp,
            admissions_df=adm_with_gender,
            diagnoses_df=task_data.diagnoses,
            meds_mapped_df=meds_mapped_df,
            rx_raw_df=task_data.prescriptions,
            labevents_df=task_data.labevents,
            diagnosis_vocab=diagnosis_vocab,
            medication_vocab=medication_vocab,
            diag_med_edge_index=diag_med_edge_index,
        )

    # Verify strict zero patient overlap across train/val/test
    tr_s = set(splits["train"].subject_ids.tolist())
    va_s = set(splits["val"].subject_ids.tolist())
    te_s = set(splits["test"].subject_ids.tolist())
    assert tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s), (
        "Patient subject_id overlap detected across Branch B graph splits!"
    )

    leakage_audit = {
        "task_name": g_cfg.task_name,
        "data_source": norm_source,
        "is_synthetic": bool(raw_bundle.metadata.get("is_synthetic", norm_source == "synthetic")),
        "patient_identifier_excluded_from_features": True,
        "vocabularies_fit_on_train_only": True,
        "diagnosis_medication_edges_fit_on_train_only": True,
        "target_medication_edges_masked": True,
        "split_subject_overlap": {
            "train_val": len(tr_s & va_s),
            "train_test": len(tr_s & te_s),
            "val_test": len(va_s & te_s),
        },
        "gatekeeper_audit": task_data.audit,
        "medication_normalization_summary": med_summary,
        "reference_provenance": vocab_prov,
        "split_graph_stats": {sp: bundle.stats for sp, bundle in splits.items()},
    }

    return HeteroGraphDataset(
        task_name=g_cfg.task_name,
        data_source=norm_source,
        is_synthetic=bool(raw_bundle.metadata.get("is_synthetic", norm_source == "synthetic")),
        diagnosis_vocab=diagnosis_vocab,
        diagnosis_names=diagnosis_names,
        medication_vocab=medication_vocab,
        medication_catalog=medication_catalog,
        diag_med_edge_index=diag_med_edge_index,
        splits=splits,
        leakage_audit=leakage_audit,
    )
