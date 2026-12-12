"""Deterministic patient-level 70/15/15 train/validation/test splitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .ingestion import ClinicalBundle
from .synthetic_generator import PROJECT_ROOT


def _allocate_counts(n: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    """Allocate integer split counts summing exactly to n."""
    if n <= 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        return 1, 1, 0
    n_train = max(1, int(round(n * ratios[0])))
    n_val = max(1, int(round(n * ratios[1])))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    n_test = n - n_train - n_val
    return n_train, n_val, n_test


def assign_patient_splits(
    bundle: ClinicalBundle,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    save_artifacts: bool = True,
    output_dir: Path | None = None,
) -> tuple[ClinicalBundle, dict[str, Any]]:
    """Deterministically assign 70/15/15 splits strictly at the subject_id level."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios (train + val + test) must sum to 1.0.")

    patients = bundle.patients.copy()
    admissions = bundle.admissions.copy()
    if patients.empty:
        raise ValueError("Cannot split an empty patient cohort.")

    patient_mort = (
        admissions.groupby("subject_id")["mortality_label"]
        .max()
        .reindex(patients["subject_id"].astype(int))
        .fillna(0)
        .astype(int)
    )
    rng = np.random.default_rng(random_seed)

    split_map: dict[int, str] = {}
    ratios = (train_ratio, val_ratio, test_ratio)

    for stratum_val in sorted(patient_mort.unique()):
        stratum_ids = np.sort(patient_mort[patient_mort == stratum_val].index.to_numpy(dtype=int))
        shuffled = rng.permutation(stratum_ids)
        n_tr, n_va, _ = _allocate_counts(len(shuffled), ratios)

        for sid in shuffled[:n_tr]:
            split_map[int(sid)] = "train"
        for sid in shuffled[n_tr : n_tr + n_va]:
            split_map[int(sid)] = "val"
        for sid in shuffled[n_tr + n_va :]:
            split_map[int(sid)] = "test"

    def _attach_split(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if out.empty:
            out["split_group"] = pd.Series(dtype="object")
            return out
        out["split_group"] = out["subject_id"].astype(int).map(split_map)
        return out

    patients = _attach_split(patients)
    admissions = _attach_split(admissions)
    icustays = _attach_split(bundle.icustays)
    chartevents = _attach_split(bundle.chartevents)
    labevents = _attach_split(bundle.labevents)
    clinical_notes = _attach_split(bundle.clinical_notes)
    diagnoses = _attach_split(bundle.diagnoses)
    prescriptions = _attach_split(bundle.prescriptions)

    # Hard assertions: every patient assigned once; zero patient or admission overlap
    assert patients["split_group"].isin(["train", "val", "test"]).all()
    assert admissions["split_group"].isin(["train", "val", "test"]).all()

    split_subjects = {
        grp: set(patients.loc[patients["split_group"] == grp, "subject_id"].astype(int))
        for grp in ("train", "val", "test")
    }
    split_hadms = {
        grp: set(admissions.loc[admissions["split_group"] == grp, "hadm_id"].astype(int))
        for grp in ("train", "val", "test")
    }
    assert split_subjects["train"].isdisjoint(split_subjects["val"])
    assert split_subjects["train"].isdisjoint(split_subjects["test"])
    assert split_subjects["val"].isdisjoint(split_subjects["test"])
    assert split_hadms["train"].isdisjoint(split_hadms["val"])
    assert split_hadms["train"].isdisjoint(split_hadms["test"])
    assert split_hadms["val"].isdisjoint(split_hadms["test"])

    split_bundle = ClinicalBundle(
        patients=patients,
        admissions=admissions,
        icustays=icustays,
        chartevents=chartevents,
        labevents=labevents,
        clinical_notes=clinical_notes,
        diagnoses=diagnoses,
        prescriptions=prescriptions,
        d_items=bundle.d_items,
        d_labitems=bundle.d_labitems,
        d_icd_diagnoses=bundle.d_icd_diagnoses,
        metadata={
            **bundle.metadata,
            "random_seed": random_seed,
            "split_level": "subject_id",
        },
    )

    audit: dict[str, Any] = {
        "random_seed": random_seed,
        "split_level": "subject_id",
        "split_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "zero_patient_overlap_verified": True,
        "zero_admission_overlap_verified": True,
        "patient_counts": {grp: len(split_subjects[grp]) for grp in ("train", "val", "test")},
        "admission_counts": {grp: len(split_hadms[grp]) for grp in ("train", "val", "test")},
    }

    if save_artifacts:
        target_dir = (
            Path(output_dir)
            if output_dir is not None
            else PROJECT_ROOT / "data" / "processed"
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        splits_csv_path = target_dir / "patient_splits.csv"
        summary_json_path = target_dir / "split_summary.json"

        split_assignments = patients[["subject_id", "split_group", "is_synthetic", "source_dataset"]].sort_values(
            "subject_id"
        )
        split_assignments.to_csv(splits_csv_path, index=False)

        audit["saved_artifacts"] = {
            "patient_splits_csv": str(splits_csv_path),
            "split_summary_json": str(summary_json_path),
        }
        with summary_json_path.open("w", encoding="utf-8") as handle:
            json.dump(audit, handle, indent=2)

    return split_bundle, audit
