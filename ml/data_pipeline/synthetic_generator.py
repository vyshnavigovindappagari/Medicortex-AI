"""Deterministic MIMIC-III-compatible synthetic clinical fixture generator.

Produces reproducible CSV fixtures under `data/raw/synthetic/` solely for software
development and leakage-control testing. Never represents real patients.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import random
from typing import Any

from faker import Faker
import numpy as np
import pandas as pd
import yaml

from .item_mapping import DEFAULT_CLINICAL_MAPPINGS_PATH, load_clinical_mappings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "ml" / "config" / "pipeline_config.yaml"

SYNTHETIC_DRUGS: list[tuple[str, str, str, str]] = [
    ("SynthWarfarin 5mg Tablet", "5 mg", "PO", "synth_warfarin"),
    ("SynthAspirin 81mg Tablet", "81 mg", "PO", "synth_aspirin"),
    ("SynthAmiodarone 200mg", "200 mg", "PO", "synth_amiodarone"),
    ("SynthLisinopril 10mg", "10 mg", "PO", "synth_lisinopril"),
    ("SynthSpironolactone 25mg", "25 mg", "PO", "synth_spironolactone"),
    ("SynthMetformin 500mg", "500 mg", "PO", "synth_metformin"),
    ("SynthIbuprofen 400mg", "400 mg", "PO", "synth_ibuprofen"),
    ("SynthUnmappedCompound", "10 mg", "IV", "unresolved"),
]

SYNTHETIC_ICD9_CODES: list[str] = [
    "4280",   # Congestive heart failure (illustrative code)
    "42731",  # Atrial fibrillation
    "25000",  # Diabetes mellitus
    "4019",   # Essential hypertension
    "5859",   # Chronic kidney disease
    "486",    # Pneumonia
]


def load_pipeline_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML pipeline configuration and hydrate centralized clinical mappings."""
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    if isinstance(cfg, dict) and "measurements" not in cfg:
        rel_mappings = cfg.get("dataset", {}).get("clinical_mappings_path")
        mappings_path = (
            PROJECT_ROOT / rel_mappings if rel_mappings else DEFAULT_CLINICAL_MAPPINGS_PATH
        )
        if mappings_path.is_file():
            loaded_map = load_clinical_mappings(mappings_path)
            cfg["measurements"] = {
                "vitals": loaded_map["vitals"],
                "labs": loaded_map["labs"],
            }
    return cfg


def _fmt_dt(value: datetime | None) -> str:
    """Format a UTC datetime consistently as ISO-like MIMIC timestamp string."""
    if value is None:
        return ""
    return value.strftime("%Y-%m-%d %H:%M:%S")


def _fmt_date(value: date | None) -> str:
    """Format a date consistently."""
    if value is None:
        return ""
    return value.strftime("%Y-%m-%d")


def generate_synthetic_mimic_dataset(
    output_dir: Path | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    seed: int | None = None,
    num_patients: int | None = None,
) -> dict[str, int]:
    """Generate deterministic MIMIC-III-compatible CSV fixtures and return row counts."""
    cfg = load_pipeline_config(config_path)
    syn_cfg = cfg["synthetic_generation"]

    effective_seed = int(seed if seed is not None else cfg["random_seed"])
    total_patients = int(num_patients if num_patients is not None else syn_cfg["num_patients"])
    underage_count = min(int(syn_cfg.get("underage_patient_count", 4)), max(1, total_patients // 5))
    multi_adm_count = min(
        int(syn_cfg.get("multi_admission_patient_count", 10)),
        max(1, total_patients - underage_count),
    )

    target_dir = Path(output_dir) if output_dir is not None else PROJECT_ROOT / syn_cfg["output_dir"]
    target_dir.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(effective_seed)
    np_rng = np.random.default_rng(effective_seed)
    faker = Faker()
    faker.seed_instance(effective_seed)

    base_anchor = datetime(2024, 1, 15, 8, 0, 0, tzinfo=timezone.utc)
    patients_rows: list[dict[str, Any]] = []
    admissions_rows: list[dict[str, Any]] = []
    chartevents_rows: list[dict[str, Any]] = []
    labevents_rows: list[dict[str, Any]] = []
    noteevents_rows: list[dict[str, Any]] = []
    diagnoses_rows: list[dict[str, Any]] = []
    prescriptions_rows: list[dict[str, Any]] = []

    hadm_counter = 200001
    chart_row_id = 1
    lab_row_id = 1
    note_row_id = 1
    diag_row_id = 1
    rx_row_id = 1
    adm_row_id = 1

    for idx in range(total_patients):
        subject_id = 10001 + idx
        gender = py_rng.choice(["M", "F"])
        admit_anchor = base_anchor + timedelta(days=int(np_rng.integers(0, 180)))

        # Include intentional underage test cases alongside adult patients
        if idx < underage_count:
            age_years = int(np_rng.integers(5, 17))
        else:
            age_years = int(np_rng.integers(25, 88))
        dob = (admit_anchor - timedelta(days=age_years * 365 + int(np_rng.integers(10, 200)))).date()

        # Assign 1 admission normally, or 2 admissions for selected adult patients
        is_multi_adm = underage_count <= idx < (underage_count + multi_adm_count)
        n_admissions = 2 if is_multi_adm else 1

        patient_dod: date | None = None
        patient_expired = 0
        current_admit = admit_anchor

        for adm_idx in range(n_admissions):
            hadm_id = hadm_counter
            hadm_counter += 1

            # Ensure deterministic in-hospital death examples (only on final admission for patient)
            is_death = (
                idx >= underage_count
                and adm_idx == n_admissions - 1
                and (idx % 7 == 0 or py_rng.random() < float(syn_cfg["in_hospital_death_rate"]))
            )
            los_hours = int(np_rng.integers(36, 168))
            dischtime = current_admit + timedelta(hours=los_hours)
            deathtime: datetime | None = None
            if is_death:
                death_offset_hours = int(np_rng.integers(28, max(29, los_hours)))
                deathtime = current_admit + timedelta(hours=death_offset_hours)
                dischtime = deathtime
                patient_dod = deathtime.date()
                patient_expired = 1

            admissions_rows.append(
                {
                    "ROW_ID": adm_row_id,
                    "SUBJECT_ID": subject_id,
                    "HADM_ID": hadm_id,
                    "ADMITTIME": _fmt_dt(current_admit),
                    "DISCHTIME": _fmt_dt(dischtime),
                    "DEATHTIME": _fmt_dt(deathtime),
                    "ADMISSION_TYPE": py_rng.choice(["EMERGENCY", "URGENT", "ELECTIVE"]),
                    "HOSPITAL_EXPIRE_FLAG": 1 if is_death else 0,
                    "DIAGNOSIS": f"SYNTHETIC_ADMIT_DX_{idx}_{adm_idx}",
                    "IS_SYNTHETIC": True,
                }
            )
            adm_row_id += 1

            index_24h = current_admit + timedelta(hours=24)

            # Pre-index and post-index vital signs (CHARTEVENTS) with mixed temperature units
            for itemid, unit, mean_val, std_val in [
                (220045, "bpm", 82.0, 14.0),
                (220179, "mmHg", 122.0, 18.0),
                (220210, "breaths/min", 18.0, 3.5),
                (220277, "%", 96.5, 2.5),
            ]:
                for offset_h in (2, 12, 30):  # 2h & 12h pre-index; 30h post-index
                    charttime = current_admit + timedelta(hours=offset_h)
                    if charttime >= dischtime:
                        continue
                    val = round(float(np_rng.normal(mean_val, std_val)), 2)
                    chartevents_rows.append(
                        {
                            "ROW_ID": chart_row_id,
                            "SUBJECT_ID": subject_id,
                            "HADM_ID": hadm_id,
                            "ITEMID": itemid,
                            "CHARTTIME": _fmt_dt(charttime),
                            "VALUENUM": val,
                            "VALUEUOM": unit,
                            "IS_SYNTHETIC": True,
                        }
                    )
                    chart_row_id += 1

            # Temperature (223761) intentionally mixing degC and degF
            for offset_h in (4, 28):
                charttime = current_admit + timedelta(hours=offset_h)
                if charttime >= dischtime:
                    continue
                temp_c = round(float(np_rng.normal(37.1, 0.7)), 2)
                use_f = py_rng.random() < float(syn_cfg["mixed_unit_rate"])
                chartevents_rows.append(
                    {
                        "ROW_ID": chart_row_id,
                        "SUBJECT_ID": subject_id,
                        "HADM_ID": hadm_id,
                        "ITEMID": 223761,
                        "CHARTTIME": _fmt_dt(charttime),
                        "VALUENUM": round(temp_c * 9.0 / 5.0 + 32.0, 2) if use_f else temp_c,
                        "VALUEUOM": "degF" if use_f else "degC",
                        "IS_SYNTHETIC": True,
                    }
                )
                chart_row_id += 1

            # Laboratory measurements (LABEVENTS): intentional missing values, mixed units, post-index
            for itemid, canonical_uom, alt_uom, alt_factor, mean_v, std_v in [
                (50912, "mg/dL", "umol/L", 88.4017, 1.15, 0.45),
                (50931, "mg/dL", "mmol/L", 0.0555, 118.0, 28.0),
                (51221, "%", "%", 1.0, 38.5, 4.5),
                (51301, "K/uL", "K/uL", 1.0, 8.8, 3.2),
                (51237, "ratio", "ratio", 1.0, 1.2, 0.35),
            ]:
                for offset_h in (6, 32):
                    charttime = current_admit + timedelta(hours=offset_h)
                    if charttime >= dischtime:
                        continue
                    is_missing = (
                        (idx % 5 == 0 and itemid == 51237 and offset_h == 6)
                        or py_rng.random() < float(syn_cfg["missing_lab_rate"])
                    )
                    if is_missing:
                        valuenum: Any = ""
                        uom = canonical_uom
                        flag = "missing_synthetic"
                    else:
                        base_val = max(0.2, float(np_rng.normal(mean_v, std_v)))
                        use_alt = alt_uom != canonical_uom and (
                            (idx % 4 == 0) or py_rng.random() < float(syn_cfg["mixed_unit_rate"])
                        )
                        valuenum = round(base_val * alt_factor, 2) if use_alt else round(base_val, 2)
                        uom = alt_uom if use_alt else canonical_uom
                        flag = "abnormal" if (itemid == 50912 and base_val > 1.5) else ""

                    labevents_rows.append(
                        {
                            "ROW_ID": lab_row_id,
                            "SUBJECT_ID": subject_id,
                            "HADM_ID": hadm_id,
                            "ITEMID": itemid,
                            "CHARTTIME": _fmt_dt(charttime),
                            "VALUENUM": valuenum,
                            "VALUEUOM": uom,
                            "FLAG": flag,
                            "IS_SYNTHETIC": True,
                        }
                    )
                    lab_row_id += 1

            # Clinical notes: pre-index note + post-index discharge summary
            pre_note_time = current_admit + timedelta(hours=8)
            noteevents_rows.append(
                {
                    "ROW_ID": note_row_id,
                    "SUBJECT_ID": subject_id,
                    "HADM_ID": hadm_id,
                    "CHARTDATE": _fmt_date(pre_note_time.date()),
                    "CHARTTIME": _fmt_dt(pre_note_time),
                    "CATEGORY": "Nursing",
                    "DESCRIPTION": "Synthetic Pre-Index Assessment",
                    "TEXT": (
                        f"[SYNTHETIC_CLINICAL_NOTE_FOR_TESTING] Patient {subject_id} admitted. "
                        f"Denies acute chest pain; no known acute distress. {faker.sentence(nb_words=10)}"
                    ),
                    "IS_DISCHARGE_SUMMARY": 0,
                    "IS_SYNTHETIC": True,
                }
            )
            note_row_id += 1

            noteevents_rows.append(
                {
                    "ROW_ID": note_row_id,
                    "SUBJECT_ID": subject_id,
                    "HADM_ID": hadm_id,
                    "CHARTDATE": _fmt_date(dischtime.date()),
                    "CHARTTIME": _fmt_dt(dischtime),
                    "CATEGORY": "Discharge summary",
                    "DESCRIPTION": "Synthetic Discharge Summary",
                    "TEXT": (
                        f"[SYNTHETIC_DISCHARGE_SUMMARY_FOR_TESTING] Hospital course for {hadm_id}. "
                        f"Must never enter 24h mortality model. {faker.sentence(nb_words=10)}"
                    ),
                    "IS_DISCHARGE_SUMMARY": 1,
                    "IS_SYNTHETIC": True,
                }
            )
            note_row_id += 1

            # Diagnoses: pre-index working diagnosis + post-discharge billing code
            chosen_codes = py_rng.sample(SYNTHETIC_ICD9_CODES, k=2)
            diagnoses_rows.append(
                {
                    "ROW_ID": diag_row_id,
                    "SUBJECT_ID": subject_id,
                    "HADM_ID": hadm_id,
                    "SEQ_NUM": 1,
                    "ICD9_CODE": chosen_codes[0],
                    "RECORDED_TIME": _fmt_dt(current_admit + timedelta(hours=6)),
                    "IS_BILLING_CODE": 0,
                    "IS_SYNTHETIC": True,
                }
            )
            diag_row_id += 1

            diagnoses_rows.append(
                {
                    "ROW_ID": diag_row_id,
                    "SUBJECT_ID": subject_id,
                    "HADM_ID": hadm_id,
                    "SEQ_NUM": 2,
                    "ICD9_CODE": chosen_codes[1],
                    "RECORDED_TIME": _fmt_dt(dischtime),
                    "IS_BILLING_CODE": 1,
                    "IS_SYNTHETIC": True,
                }
            )
            diag_row_id += 1

            # Prescriptions: historical and active inpatient synthetic prescriptions
            selected_drugs = py_rng.sample(SYNTHETIC_DRUGS, k=2)
            for rx_idx, (drug_name, dose_val, route, _) in enumerate(selected_drugs):
                is_hist = rx_idx == 0 and (idx % 3 == 0)
                start_dt = (
                    current_admit - timedelta(days=10)
                    if is_hist
                    else current_admit + timedelta(hours=10)
                )
                stop_dt = (
                    current_admit - timedelta(days=1)
                    if is_hist
                    else min(dischtime, index_24h + timedelta(hours=24))
                )
                prescriptions_rows.append(
                    {
                        "ROW_ID": rx_row_id,
                        "SUBJECT_ID": subject_id,
                        "HADM_ID": hadm_id,
                        "STARTDATE": _fmt_dt(start_dt),
                        "ENDDATE": _fmt_dt(stop_dt),
                        "DRUG": drug_name,
                        "DOSE_VAL_RX": dose_val,
                        "DOSE_UNIT_RX": "dose",
                        "ROUTE": route,
                        "IS_HISTORICAL": 1 if is_hist else 0,
                        "IS_SYNTHETIC": True,
                    }
                )
                rx_row_id += 1

            # Next admission for multi-admission patient within 30 days
            gap_days = int(np_rng.integers(4, 24))
            current_admit = dischtime + timedelta(days=gap_days)

        patients_rows.append(
            {
                "SUBJECT_ID": subject_id,
                "GENDER": gender,
                "DOB": _fmt_date(dob),
                "DOD": _fmt_date(patient_dod),
                "EXPIRE_FLAG": patient_expired,
                "IS_SYNTHETIC": True,
                "DATA_ORIGIN": cfg["synthetic_marker"],
            }
        )

    datasets = {
        "PATIENTS.csv": pd.DataFrame(patients_rows),
        "ADMISSIONS.csv": pd.DataFrame(admissions_rows),
        "CHARTEVENTS.csv": pd.DataFrame(chartevents_rows),
        "LABEVENTS.csv": pd.DataFrame(labevents_rows),
        "NOTEEVENTS.csv": pd.DataFrame(noteevents_rows),
        "DIAGNOSES_ICD.csv": pd.DataFrame(diagnoses_rows),
        "PRESCRIPTIONS.csv": pd.DataFrame(prescriptions_rows),
    }

    row_counts: dict[str, int] = {}
    for filename, df in datasets.items():
        df.to_csv(target_dir / filename, index=False)
        row_counts[filename] = int(len(df))

    return row_counts


def main() -> None:
    """CLI entrypoint for generating synthetic MIMIC-III-compatible CSV fixtures."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic MIMIC-III-compatible CSV fixtures."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-patients", type=int, default=None)
    args = parser.parse_args()

    counts = generate_synthetic_mimic_dataset(
        output_dir=args.output_dir,
        config_path=args.config,
        seed=args.seed,
        num_patients=args.num_patients,
    )
    print("Generated synthetic MIMIC-III-compatible fixtures (TESTING ONLY):")
    for fname, count in counts.items():
        print(f"  {fname}: {count} rows")


if __name__ == "__main__":
    main()
