"""Structured clinical EHR preprocessing: unit standardization, plausibility flags, and train-only fit."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .ingestion import ClinicalBundle
from .item_mapping import build_feature_stem_list
from .partitioning import (
    atomic_joblib_dump,
    atomic_write_json,
    compute_feature_schema_hash,
)
from .temporal_gatekeeper import GatekeptTaskData
from .transformation_logger import TransformationAuditLogger


@dataclass
class FittedStructuredTransformers:
    """Train-fitted imputer, scaler, and exact column schema for deterministic transform."""

    task_name: str
    continuous_columns: list[str]
    indicator_columns: list[str]
    feature_columns: list[str]
    imputer: SimpleImputer
    scaler: StandardScaler
    config_version: str
    fit_split: str
    fit_row_count: int


def standardize_and_flag_measurements(
    chartevents: pd.DataFrame,
    labevents: pd.DataFrame,
    measurements_cfg: dict[int | str, dict[str, Any]],
    audit_logger: TransformationAuditLogger | None = None,
) -> pd.DataFrame:
    """Combine chart/lab events, apply known unit conversions, and flag plausibility via vectorized group ops."""
    norm_cfg = {int(k): v for k, v in measurements_cfg.items()}
    empty_cols = [
        "subject_id",
        "hadm_id",
        "stay_id",
        "itemid",
        "source_label",
        "measurement_modality",
        "feature_name",
        "category",
        "charttime",
        "original_value",
        "original_unit",
        "standardized_value",
        "target_unit",
        "unit_status",
        "is_out_of_range",
        "plausibility_status",
        "is_missing_flag",
        "input_source",
    ]

    frames: list[pd.DataFrame] = []
    for source_name, df in (("icu/chartevents", chartevents), ("hosp/labevents", labevents)):
        if df.empty:
            continue
        sub = pd.DataFrame(
            {
                "subject_id": df["subject_id"],
                "hadm_id": df["hadm_id"],
                "stay_id": df["stay_id"] if "stay_id" in df.columns else pd.NA,
                "itemid": pd.to_numeric(df["itemid"], errors="coerce").astype("Int64"),
                "charttime": df["charttime"],
                "original_value": pd.to_numeric(df["valuenum"], errors="coerce"),
                "original_unit": df["valueuom"].where(df["valueuom"].notna(), None),
                "input_source": source_name,
            }
        )
        frames.append(sub)

    if not frames:
        return pd.DataFrame(columns=empty_cols)

    combined = pd.concat(frames, ignore_index=True)
    n_rows = int(len(combined))

    feature_names = np.full(n_rows, None, dtype=object)
    source_labels = np.full(n_rows, None, dtype=object)
    modalities = np.full(n_rows, None, dtype=object)
    categories = np.full(n_rows, None, dtype=object)
    std_values = np.full(n_rows, np.nan, dtype="float64")
    target_units = np.full(n_rows, None, dtype=object)
    unit_statuses = np.full(n_rows, "unconfigured_itemid", dtype=object)
    out_of_range_flags = np.zeros(n_rows, dtype=bool)
    plausibility_statuses = np.full(n_rows, "unconfigured", dtype=object)

    raw_vals = pd.to_numeric(combined["original_value"], errors="coerce").to_numpy(dtype="float64")
    is_non_finite_all = ~np.isfinite(raw_vals)

    raw_unit_series = combined["original_unit"]
    clean_unit_arr = np.full(n_rows, None, dtype=object)
    non_null_unit_mask = raw_unit_series.notna().to_numpy(dtype=bool)
    if non_null_unit_mask.any():
        cleaned_str = raw_unit_series.iloc[non_null_unit_mask].astype(str).str.strip()
        valid_str_mask = (cleaned_str != "") & (cleaned_str.str.lower() != "nan")
        valid_positions = np.flatnonzero(non_null_unit_mask)[valid_str_mask.to_numpy(dtype=bool)]
        clean_unit_arr[valid_positions] = cleaned_str.iloc[valid_str_mask.to_numpy(dtype=bool)].to_numpy(
            dtype=object
        )

    itemid_arr = combined["itemid"].fillna(-1).astype("int64").to_numpy()
    audit_indices: list[int] = []

    for itemid_val in np.unique(itemid_arr):
        spec = norm_cfg.get(int(itemid_val))
        if spec is None:
            continue
        idx = np.flatnonzero(itemid_arr == itemid_val)
        fname = str(spec["name"])
        s_label = str(spec.get("source_label") or fname)
        modality = spec.get("measurement_modality")
        modality_str = str(modality) if modality is not None else None
        cat = str(spec["category"])
        canonical_unit = str(spec["canonical_unit"])
        conversions = spec.get("unit_conversions", {})
        low, high = float(spec["physiological_range"][0]), float(spec["physiological_range"][1])

        feature_names[idx] = fname
        source_labels[idx] = s_label
        modalities[idx] = modality_str
        categories[idx] = cat
        target_units[idx] = canonical_unit

        sub_nf = is_non_finite_all[idx]
        sub_units = clean_unit_arr[idx]
        sub_vals = raw_vals[idx]

        # Classify status per row vectorized inside itemid group
        sub_is_canonical = np.zeros(len(idx), dtype=bool)
        sub_is_converted = np.zeros(len(idx), dtype=bool)
        sub_std = np.full(len(idx), np.nan, dtype="float64")

        finite_mask = ~sub_nf
        missing_unit_mask = finite_mask & pd.isna(sub_units)
        unit_present_mask = finite_mask & (~pd.isna(sub_units))

        if unit_present_mask.any():
            present_pos = np.flatnonzero(unit_present_mask)
            present_u = pd.Series(sub_units[present_pos], dtype=object)
            scale_map = {u: float(conv["scale"]) for u, conv in conversions.items()}
            offset_map = {u: float(conv["offset"]) for u, conv in conversions.items()}
            known_mask = present_u.isin(scale_map).to_numpy(dtype=bool)
            if known_mask.any():
                known_local = present_pos[known_mask]
                known_u = present_u.iloc[known_mask]
                scales = known_u.map(scale_map).to_numpy(dtype="float64")
                offsets = known_u.map(offset_map).to_numpy(dtype="float64")
                sub_std[known_local] = sub_vals[known_local] * scales + offsets
                is_can = (known_u == canonical_unit).to_numpy(dtype=bool)
                sub_is_canonical[known_local[is_can]] = True
                sub_is_converted[known_local[~is_can]] = True
            unknown_local = present_pos[~known_mask]
        else:
            unknown_local = np.empty((0,), dtype=np.int64)

        sub_status = np.full(len(idx), "canonical", dtype=object)
        sub_pstatus = np.full(len(idx), "plausible", dtype=object)
        sub_oor = np.zeros(len(idx), dtype=bool)

        sub_status[sub_nf] = "missing_value"
        sub_pstatus[sub_nf] = "missing"

        sub_status[missing_unit_mask] = "missing_unit"
        sub_pstatus[missing_unit_mask] = "missing_unit"

        if len(unknown_local):
            sub_status[unknown_local] = "unknown_unit"
            sub_pstatus[unknown_local] = "unknown_unit"

        sub_status[sub_is_converted] = "converted"
        valid_calc = sub_is_canonical | sub_is_converted
        if valid_calc.any():
            oor_local = valid_calc & ((sub_std < low) | (sub_std > high))
            sub_oor[oor_local] = True
            sub_pstatus[oor_local] = "out_of_physiological_range"

        std_values[idx] = sub_std
        unit_statuses[idx] = sub_status
        out_of_range_flags[idx] = sub_oor
        plausibility_statuses[idx] = sub_pstatus

        if audit_logger is not None:
            need_audit = (
                sub_nf
                | missing_unit_mask
                | sub_is_converted
                | (sub_status == "unknown_unit")
                | sub_oor
            )
            if need_audit.any():
                audit_indices.extend(idx[need_audit].tolist())

    if audit_logger is not None and audit_indices:
        audit_indices.sort()
        hadm_col = combined["hadm_id"].to_numpy()
        src_col = combined["input_source"].to_numpy()
        for pos in audit_indices:
            u_status = str(unit_statuses[pos])
            p_status = str(plausibility_statuses[pos])
            is_nf = bool(is_non_finite_all[pos])
            orig_v = raw_vals[pos]
            std_v = std_values[pos]
            orig_u = clean_unit_arr[pos]
            t_unit = target_units[pos]
            itemid_v = int(itemid_arr[pos])
            hadm_v = hadm_col[pos]
            in_src = str(src_col[pos])
            oor_flag = bool(out_of_range_flags[pos])

            if u_status in ("converted", "missing_unit", "unknown_unit", "missing_value"):
                audit_logger.log(
                    transformation_name="measurement_unit_standardization",
                    input_source=in_src,
                    record_id=f"hadm_id={hadm_v}|itemid={itemid_v}",
                    original_value=None if is_nf else float(orig_v),
                    transformed_value=None if pd.isna(std_v) else round(float(std_v), 6),
                    original_unit=orig_u,
                    target_unit=t_unit,
                    missingness_status="missing" if is_nf else "present",
                    out_of_range_status=p_status,
                    mapping_status=u_status,
                )
            if oor_flag:
                audit_logger.log(
                    transformation_name="physiological_plausibility_check",
                    input_source=in_src,
                    record_id=f"hadm_id={hadm_v}|itemid={itemid_v}",
                    original_value=float(orig_v),
                    transformed_value=round(float(std_v), 6),
                    original_unit=orig_u,
                    target_unit=t_unit,
                    missingness_status="present",
                    out_of_range_status="out_of_physiological_range",
                    mapping_status=u_status,
                )

    combined["feature_name"] = feature_names
    combined["source_label"] = source_labels
    combined["measurement_modality"] = modalities
    combined["category"] = categories
    combined["standardized_value"] = std_values
    combined["target_unit"] = target_units
    combined["unit_status"] = unit_statuses
    combined["is_out_of_range"] = out_of_range_flags
    combined["plausibility_status"] = plausibility_statuses
    combined["is_missing_flag"] = is_non_finite_all
    return combined


class MeasurementFeatureAccumulator:
    """Bounded-memory sufficient-statistics accumulator for chunk-streamed chartevents/labevents."""

    def __init__(self, feature_stems: list[str], aggregations: list[str]) -> None:
        self.feature_stems = list(feature_stems)
        self.aggregations = list(aggregations)
        # Keyed by (int(hadm_id), feature_name) -> [count, sum, min, max, last_ts_ns, last_seq, last_val]
        self._value_stats: dict[tuple[int, str], list[Any]] = {}
        # Keyed by (int(hadm_id), feature_name) -> int oor_count across valid_meas
        self._oor_counts: dict[tuple[int, str], int] = {}
        self._seq_cursor = 0

    def ingest_standardized_chunk(self, std_meas: pd.DataFrame) -> None:
        """Fold one standardized measurement chunk into compact per-(hadm_id, feature) aggregates."""
        if std_meas.empty:
            return
        valid = std_meas[std_meas["feature_name"].notna() & std_meas["hadm_id"].notna()]
        if valid.empty:
            return

        # Out-of-range counts over all configured rows (matches valid_meas.groupby("hadm_id")["is_out_of_range"].sum())
        oor_rows = valid[valid["is_out_of_range"].astype(bool)]
        if not oor_rows.empty:
            grouped_oor = oor_rows.groupby(["hadm_id", "feature_name"], sort=False).size()
            for (hid, fname), cnt in grouped_oor.items():
                key = (int(hid), str(fname))
                self._oor_counts[key] = self._oor_counts.get(key, 0) + int(cnt)

        non_null = valid[valid["standardized_value"].notna()].copy()
        if non_null.empty:
            return

        non_null["seq_idx"] = np.arange(self._seq_cursor, self._seq_cursor + len(non_null), dtype=np.int64)
        self._seq_cursor += int(len(non_null))
        ts_series = pd.to_datetime(non_null["charttime"], utc=True, errors="coerce")
        non_null["ts_ns"] = ts_series.astype("int64")
        non_null = non_null.sort_values(["hadm_id", "feature_name", "ts_ns", "seq_idx"], kind="mergesort")

        grouped = non_null.groupby(["hadm_id", "feature_name"], sort=False)["standardized_value"]
        counts = grouped.count()
        sums = grouped.sum()
        mins = grouped.min()
        maxs = grouped.max()
        last_rows = non_null.groupby(["hadm_id", "feature_name"], sort=False).tail(1)
        last_lookup = {
            (int(hid), str(fname)): (int(ts_ns), int(seq_i), float(sval))
            for hid, fname, ts_ns, seq_i, sval in zip(
                last_rows["hadm_id"],
                last_rows["feature_name"],
                last_rows["ts_ns"],
                last_rows["seq_idx"],
                last_rows["standardized_value"],
            )
        }

        for key_raw in counts.index:
            hid, fname = int(key_raw[0]), str(key_raw[1])
            key = (hid, fname)
            c_val = int(counts.loc[key_raw])
            s_val = float(sums.loc[key_raw])
            mn_val = float(mins.loc[key_raw])
            mx_val = float(maxs.loc[key_raw])
            lts, lseq, lval = last_lookup[key]

            prev = self._value_stats.get(key)
            if prev is None:
                self._value_stats[key] = [c_val, s_val, mn_val, mx_val, lts, lseq, lval]
            else:
                prev[0] += c_val
                prev[1] += s_val
                if mn_val < prev[2]:
                    prev[2] = mn_val
                if mx_val > prev[3]:
                    prev[3] = mx_val
                if (lts, lseq) >= (prev[4], prev[5]):
                    prev[4] = lts
                    prev[5] = lseq
                    prev[6] = lval

    def build_features_for_hadms(
        self, hadm_ids: pd.Series
    ) -> tuple[pd.DataFrame, list[str], list[str]]:
        """Materialize measurement columns for an admission batch with exact schema order."""
        hids = [int(x) for x in hadm_ids.tolist()]
        data: dict[str, Any] = {"hadm_id": hids}
        continuous_cols: list[str] = []
        indicator_cols: list[str] = []

        for fname in self.feature_stems:
            last_arr = np.full(len(hids), np.nan, dtype="float64")
            mean_arr = np.full(len(hids), np.nan, dtype="float64")
            min_arr = np.full(len(hids), np.nan, dtype="float64")
            max_arr = np.full(len(hids), np.nan, dtype="float64")
            cnt_arr = np.zeros(len(hids), dtype="float64")
            oor_arr = np.zeros(len(hids), dtype="float64")

            for i, hid in enumerate(hids):
                key = (hid, fname)
                st = self._value_stats.get(key)
                if st is not None:
                    c_val, s_val, mn_val, mx_val, _, _, lval = st
                    last_arr[i] = lval
                    mean_arr[i] = s_val / float(c_val)
                    min_arr[i] = mn_val
                    max_arr[i] = mx_val
                    cnt_arr[i] = float(c_val)
                oor_arr[i] = float(self._oor_counts.get(key, 0))

            agg_arrays = {
                "last": last_arr,
                "mean": mean_arr,
                "min": min_arr,
                "max": max_arr,
                "count": cnt_arr,
            }
            for agg_name in self.aggregations:
                col = f"{fname}_{agg_name}"
                data[col] = agg_arrays[agg_name]
                continuous_cols.append(col)

            oor_col = f"{fname}_out_of_range_count"
            data[oor_col] = oor_arr
            continuous_cols.append(oor_col)

            miss_col = f"{fname}_missing"
            ref_name = "last" if "last" in self.aggregations else self.aggregations[0]
            data[miss_col] = np.isnan(agg_arrays[ref_name]).astype(int)
            indicator_cols.append(miss_col)

        return pd.DataFrame(data), continuous_cols, indicator_cols


def build_admission_context_and_features(
    *,
    admissions_slice: pd.DataFrame,
    patients_df: pd.DataFrame,
    icustays_df: pd.DataFrame,
    meas_accumulator: MeasurementFeatureAccumulator,
    note_count_by_hadm: dict[int, int] | None,
    clinical_notes_df: pd.DataFrame,
    diagnoses_df: pd.DataFrame,
    prescriptions_df: pd.DataFrame,
    preproc_cfg: dict[str, Any],
    rx_count_by_hadm: dict[int, int] | None = None,
    rx_hist_count_by_hadm: dict[int, int] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build exact 93-feature matrix for an admission slice using accumulated measurement statistics."""
    struct_cfg = preproc_cfg["structured"]
    aggregations: list[str] = list(struct_cfg.get("aggregations", ["last", "mean", "min", "max", "count"]))
    comorbidity_prefixes: dict[str, list[str]] = struct_cfg.get("comorbidity_prefixes", {})

    base = admissions_slice.copy().reset_index(drop=True)
    if base.empty:
        return base, [], []

    pat_meta = patients_df[["subject_id", "gender", "source_dataset"]].drop_duplicates("subject_id")
    base = base.merge(pat_meta, on="subject_id", how="left")
    base["gender_is_female"] = (base["gender"].astype(str).str.upper() == "F").astype(int)
    base["is_age_89_plus_flag"] = base["is_age_89_plus"].astype(int)
    base = base.drop(columns=["gender"])

    batch_hadms = set(base["hadm_id"].astype(int))
    if not icustays_df.empty:
        icu_slice = icustays_df[icustays_df["hadm_id"].isin(batch_hadms)]
        if not icu_slice.empty:
            icu_merged = icu_slice.merge(base[["hadm_id", "index_time"]], on="hadm_id", how="inner")
            icu_pre = icu_merged[
                icu_merged["intime"].notna() & (icu_merged["intime"] < icu_merged["index_time"])
            ]
            icu_agg = (
                icu_pre.sort_values(["hadm_id", "intime"])
                .groupby("hadm_id")
                .agg(
                    icu_stay_count=("stay_id", "nunique"),
                    stay_id=("stay_id", "first"),
                )
                .reset_index()
            )
            base = base.merge(icu_agg, on="hadm_id", how="left")
        else:
            base["stay_id"] = pd.Series(pd.NA, index=base.index, dtype="Int64")
            base["icu_stay_count"] = 0
        base["icu_stay_count"] = base["icu_stay_count"].fillna(0).astype(int)
        base["has_icu_stay"] = (base["icu_stay_count"] > 0).astype(int)
    else:
        base["stay_id"] = pd.Series(pd.NA, index=base.index, dtype="Int64")
        base["icu_stay_count"] = 0
        base["has_icu_stay"] = 0

    continuous_cols: list[str] = ["age_at_admission", "icu_stay_count"]
    indicator_cols: list[str] = ["gender_is_female", "is_age_89_plus_flag", "has_icu_stay"]

    meas_df, meas_cont, meas_ind = meas_accumulator.build_features_for_hadms(base["hadm_id"])
    base = base.merge(meas_df, on="hadm_id", how="left")
    continuous_cols.extend(meas_cont)
    indicator_cols.extend(meas_ind)

    if note_count_by_hadm is not None:
        base["clinical_note_count"] = (
            base["hadm_id"].astype(int).map(note_count_by_hadm).fillna(0.0).astype(float)
        )
    elif not clinical_notes_df.empty:
        scoped_notes = clinical_notes_df[clinical_notes_df["hadm_id"].isin(batch_hadms)]
        non_empty_notes = scoped_notes[scoped_notes["text"].fillna("").str.strip() != ""]
        note_counts = non_empty_notes.groupby("hadm_id")["note_id"].count().rename("clinical_note_count")
        base = base.merge(note_counts, on="hadm_id", how="left")
    else:
        base["clinical_note_count"] = 0.0
    base["clinical_note_count"] = base["clinical_note_count"].fillna(0.0)
    base["clinical_note_missing"] = (base["clinical_note_count"] == 0).astype(int)
    continuous_cols.append("clinical_note_count")
    indicator_cols.append("clinical_note_missing")

    scoped_dx = (
        diagnoses_df[diagnoses_df["hadm_id"].isin(batch_hadms)]
        if not diagnoses_df.empty
        else diagnoses_df
    )
    if not scoped_dx.empty:
        dx_counts = scoped_dx.groupby("hadm_id")["icd_code"].nunique().rename("dx_count_pre_index")
        base = base.merge(dx_counts, on="hadm_id", how="left")
    else:
        base["dx_count_pre_index"] = 0.0
    base["dx_count_pre_index"] = base["dx_count_pre_index"].fillna(0.0)
    continuous_cols.append("dx_count_pre_index")

    for comorb_name, prefixes in comorbidity_prefixes.items():
        col = f"dx_has_{comorb_name}"
        if not scoped_dx.empty:
            codes = scoped_dx["icd_code"].astype(str).str.upper()
            match_mask = pd.Series(False, index=scoped_dx.index)
            for pfx in prefixes:
                match_mask = match_mask | codes.str.startswith(str(pfx).upper())
            matched_hadms = set(scoped_dx.loc[match_mask, "hadm_id"].astype(int))
            base[col] = base["hadm_id"].astype(int).isin(matched_hadms).astype(int)
        else:
            base[col] = 0
        indicator_cols.append(col)

    if rx_count_by_hadm is not None and rx_hist_count_by_hadm is not None:
        base["rx_count_pre_index"] = (
            base["hadm_id"].astype(int).map(rx_count_by_hadm).fillna(0.0).astype(float)
        )
        base["rx_historical_count_pre_index"] = (
            base["hadm_id"].astype(int).map(rx_hist_count_by_hadm).fillna(0.0).astype(float)
        )
    else:
        scoped_rx = (
            prescriptions_df[prescriptions_df["hadm_id"].isin(batch_hadms)]
            if not prescriptions_df.empty
            else prescriptions_df
        )
        if not scoped_rx.empty:
            rx_total = scoped_rx.groupby("hadm_id")["drug"].count().rename("rx_count_pre_index")
            rx_hist = (
                scoped_rx[scoped_rx["is_historical"].astype(bool)]
                .groupby("hadm_id")["drug"]
                .count()
                .rename("rx_historical_count_pre_index")
            )
            base = base.merge(rx_total, on="hadm_id", how="left")
            base = base.merge(rx_hist, on="hadm_id", how="left")
        else:
            base["rx_count_pre_index"] = 0.0
            base["rx_historical_count_pre_index"] = 0.0
        base["rx_count_pre_index"] = base["rx_count_pre_index"].fillna(0.0)
        base["rx_historical_count_pre_index"] = base["rx_historical_count_pre_index"].fillna(0.0)
    continuous_cols.extend(["rx_count_pre_index", "rx_historical_count_pre_index"])

    return base, continuous_cols, indicator_cols


def extract_structured_feature_table(
    bundle: ClinicalBundle,
    task_data: GatekeptTaskData,
    preproc_cfg: dict[str, Any],
    audit_logger: TransformationAuditLogger | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build raw (pre-imputation/scaling) structured feature matrix for a task."""
    struct_cfg = preproc_cfg["structured"]
    measurements_cfg = {int(k): v for k, v in struct_cfg["measurements"].items()}
    aggregations: list[str] = list(struct_cfg.get("aggregations", ["last", "mean", "min", "max", "count"]))

    if task_data.features_admissions.empty:
        return task_data.features_admissions.copy(), [], []

    std_meas = standardize_and_flag_measurements(
        task_data.chartevents,
        task_data.labevents,
        measurements_cfg=measurements_cfg,
        audit_logger=audit_logger,
    )
    acc = MeasurementFeatureAccumulator(
        feature_stems=build_feature_stem_list(measurements_cfg),
        aggregations=aggregations,
    )
    acc.ingest_standardized_chunk(std_meas)

    return build_admission_context_and_features(
        admissions_slice=task_data.features_admissions,
        patients_df=bundle.patients,
        icustays_df=bundle.icustays,
        meas_accumulator=acc,
        note_count_by_hadm=None,
        clinical_notes_df=task_data.clinical_notes,
        diagnoses_df=task_data.diagnoses,
        prescriptions_df=task_data.prescriptions,
        preproc_cfg=preproc_cfg,
    )


def fit_structured_transformers(
    train_df: pd.DataFrame,
    task_name: str,
    continuous_columns: list[str],
    indicator_columns: list[str],
    preproc_cfg: dict[str, Any],
    audit_logger: TransformationAuditLogger | None = None,
) -> FittedStructuredTransformers:
    """Fit median imputer and standard scaler STRICTLY on training data only."""
    if train_df.empty:
        raise ValueError(f"Cannot fit {task_name} structured transformers on an empty train split.")
    if not (train_df["split_group"] == "train").all():
        raise ValueError("fit_structured_transformers requires strictly split_group == 'train' rows.")

    struct_cfg = preproc_cfg["structured"]
    strategy = str(struct_cfg.get("imputation_strategy", "median"))
    imputer = SimpleImputer(strategy=strategy, keep_empty_features=True)
    scaler = StandardScaler()

    x_train_raw = train_df[continuous_columns].to_numpy(dtype=float)
    x_train_imputed = imputer.fit_transform(x_train_raw)
    scaler.fit(x_train_imputed)

    if audit_logger is not None:
        audit_logger.log(
            transformation_name="train_only_imputer_scaler_fit",
            input_source=f"{task_name}:train",
            record_id=f"n_rows={len(train_df)}|n_continuous={len(continuous_columns)}",
            original_value=f"missing_cells={int(np.isnan(x_train_raw).sum())}",
            transformed_value=f"strategy={strategy};scaler=StandardScaler",
            missingness_status="imputed_with_train_only_stats",
            mapping_status="fitted_on_train_only",
        )

    return FittedStructuredTransformers(
        task_name=task_name,
        continuous_columns=list(continuous_columns),
        indicator_columns=list(indicator_columns),
        feature_columns=list(continuous_columns) + list(indicator_columns),
        imputer=imputer,
        scaler=scaler,
        config_version=str(preproc_cfg["version"]),
        fit_split="train",
        fit_row_count=int(len(train_df)),
    )


def transform_structured_split(
    split_df: pd.DataFrame,
    fitted: FittedStructuredTransformers,
) -> pd.DataFrame:
    """Apply train-fitted imputer and scaler without ever refitting."""
    id_cols = [
        c
        for c in (
            "subject_id",
            "hadm_id",
            "stay_id",
            "split_group",
            "admittime",
            "index_time",
            "is_synthetic",
            "source_dataset",
        )
        if c in split_df.columns
    ]
    out = split_df[id_cols].copy().reset_index(drop=True)

    if split_df.empty:
        for col in fitted.feature_columns:
            out[col] = pd.Series(dtype=float)
        return out

    x_raw = split_df[fitted.continuous_columns].to_numpy(dtype=float)
    x_imp = fitted.imputer.transform(x_raw)
    x_scaled = fitted.scaler.transform(x_imp)

    scaled_df = pd.DataFrame(x_scaled, columns=fitted.continuous_columns)
    indicators_df = split_df[fitted.indicator_columns].reset_index(drop=True).astype(int)
    return pd.concat([out, scaled_df, indicators_df], axis=1)


def save_structured_artifacts(
    fitted: FittedStructuredTransformers,
    output_dir: Path,
) -> dict[str, str]:
    """Persist fitted imputer, scaler, and metadata under ml_artifacts/preprocessing/."""
    task_dir = output_dir / fitted.task_name
    task_dir.mkdir(parents=True, exist_ok=True)

    imputer_path = task_dir / "imputer.joblib"
    scaler_path = task_dir / "scaler.joblib"
    meta_path = task_dir / "structured_metadata.json"

    atomic_joblib_dump(fitted.imputer, imputer_path)
    atomic_joblib_dump(fitted.scaler, scaler_path)

    metadata = {
        "task_name": fitted.task_name,
        "config_version": fitted.config_version,
        "fit_split": fitted.fit_split,
        "fit_row_count": fitted.fit_row_count,
        "feature_count": len(fitted.feature_columns),
        "schema_hash": compute_feature_schema_hash(fitted.feature_columns),
        "continuous_columns": fitted.continuous_columns,
        "indicator_columns": fitted.indicator_columns,
        "feature_columns": fitted.feature_columns,
        "train_imputation_statistics": [
            None if np.isnan(v) else float(v) for v in fitted.imputer.statistics_
        ],
        "train_scaler_mean": [float(v) for v in fitted.scaler.mean_],
        "train_scaler_scale": [float(v) for v in fitted.scaler.scale_],
    }
    atomic_write_json(meta_path, metadata)

    return {
        "imputer_joblib": str(imputer_path),
        "scaler_joblib": str(scaler_path),
        "metadata_json": str(meta_path),
    }


def load_structured_artifacts(task_dir: Path) -> FittedStructuredTransformers:
    """Load previously fitted train-only imputer, scaler, and metadata."""
    meta_path = task_dir / "structured_metadata.json"
    imputer_path = task_dir / "imputer.joblib"
    scaler_path = task_dir / "scaler.joblib"
    if not (meta_path.exists() and imputer_path.exists() and scaler_path.exists()):
        raise FileNotFoundError(
            f"Fitted train-only preprocessing artifacts not found under {task_dir}. "
            "Run preprocessing on the 'train' split first."
        )
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    return FittedStructuredTransformers(
        task_name=meta["task_name"],
        continuous_columns=meta["continuous_columns"],
        indicator_columns=meta["indicator_columns"],
        feature_columns=meta["feature_columns"],
        imputer=joblib.load(imputer_path),
        scaler=joblib.load(scaler_path),
        config_version=meta["config_version"],
        fit_split=meta["fit_split"],
        fit_row_count=int(meta["fit_row_count"]),
    )
