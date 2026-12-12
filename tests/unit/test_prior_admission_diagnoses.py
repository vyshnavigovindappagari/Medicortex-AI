"""Unit tests for Stage 2 leakage-free prior-admission ICD diagnosis extraction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml.data_pipeline.ingestion import ClinicalBundle
from ml.data_pipeline.structured_preprocessor import extract_structured_feature_table
from ml.data_pipeline.temporal_gatekeeper import (
    gatekeep_mortality,
    gatekeep_readmission,
    run_phase5b_governance_pipeline,
)
from ml.data_pipeline.transformation_logger import (
    DEFAULT_PREPROCESSING_CONFIG_PATH,
    TransformationAuditLogger,
    load_preprocessing_config,
)


def _build_multi_admission_bundle() -> ClinicalBundle:
    t0 = pd.Timestamp("2150-01-01 08:00:00+00:00")
    t0_disch = t0 + pd.Timedelta(days=3)          # 2150-01-04 08:00Z
    t1 = pd.Timestamp("2150-02-01 10:00:00+00:00")  # boundary == t1_disch below for overlapping admission
    t1_disch = t1 + pd.Timedelta(days=2)
    t_curr_admit = t0_disch + pd.Timedelta(days=10) # 2150-01-14 08:00Z
    t_curr_24h = t_curr_admit + pd.Timedelta(hours=24)
    t_curr_disch = t_curr_admit + pd.Timedelta(days=4)
    t_exact_eq = t_curr_admit                       # exact boundary == current.admittime -> must exclude!
    t_future_admit = t_curr_disch + pd.Timedelta(days=20)
    t_future_disch = t_future_admit + pd.Timedelta(days=2)

    patients = pd.DataFrame(
        [
            {"subject_id": 1, "gender": "F", "anchor_age": 60, "anchor_year": 2150, "anchor_year_group": "2017", "is_age_89_plus": False, "dob": pd.NaT, "dod": pd.NaT, "is_synthetic": True, "source_dataset": "mimic_iv_synth", "split_group": "train"},
            {"subject_id": 2, "gender": "M", "anchor_age": 65, "anchor_year": 2150, "anchor_year_group": "2017", "is_age_89_plus": False, "dob": pd.NaT, "dod": pd.NaT, "is_synthetic": True, "source_dataset": "mimic_iv_synth", "split_group": "val"},
        ]
    )
    admissions = pd.DataFrame(
        [
            # Subject 1 prior admission #1 (completed strictly before 103)
            {"subject_id": 1, "hadm_id": 101, "admittime": t0, "dischtime": t0_disch, "deathtime": pd.NaT, "admission_type": "EMERGENCY", "hospital_expire_flag": 0, "is_synthetic": True, "age_at_admission": 60.0, "is_age_89_plus": False, "mortality_index_time": t0 + pd.Timedelta(hours=24), "mortality_label": 0, "competing_death_flag": False, "readmission_30d_label": 0, "split_group": "train"},
            # Subject 1 prior admission #2 strictly earlier than 103 (duplicate ICD test)
            {"subject_id": 1, "hadm_id": 102, "admittime": t0 + pd.Timedelta(days=4), "dischtime": t0_disch + pd.Timedelta(days=3), "deathtime": pd.NaT, "admission_type": "EMERGENCY", "hospital_expire_flag": 0, "is_synthetic": True, "age_at_admission": 60.0, "is_age_89_plus": False, "mortality_index_time": t0 + pd.Timedelta(days=5), "mortality_label": 0, "competing_death_flag": False, "readmission_30d_label": 0, "split_group": "train"},
            # Subject 1 TARGET admission 103
            {"subject_id": 1, "hadm_id": 103, "admittime": t_curr_admit, "dischtime": t_curr_disch, "deathtime": pd.NaT, "admission_type": "EMERGENCY", "hospital_expire_flag": 0, "is_synthetic": True, "age_at_admission": 60.0, "is_age_89_plus": False, "mortality_index_time": t_curr_24h, "mortality_label": 0, "competing_death_flag": False, "readmission_30d_label": 1, "split_group": "train"},
            # Subject 1 exact-boundary dischtime == 103.admittime (must NOT attach to 103)
            {"subject_id": 1, "hadm_id": 104, "admittime": t_exact_eq - pd.Timedelta(days=1), "dischtime": t_exact_eq, "deathtime": pd.NaT, "admission_type": "EMERGENCY", "hospital_expire_flag": 0, "is_synthetic": True, "age_at_admission": 60.0, "is_age_89_plus": False, "mortality_index_time": t_exact_eq, "mortality_label": 0, "competing_death_flag": False, "readmission_30d_label": 0, "split_group": "train"},
            # Subject 1 missing dischtime admission (must NOT attach to 103)
            {"subject_id": 1, "hadm_id": 105, "admittime": t0 - pd.Timedelta(days=10), "dischtime": pd.NaT, "deathtime": pd.NaT, "admission_type": "EMERGENCY", "hospital_expire_flag": 0, "is_synthetic": True, "age_at_admission": 60.0, "is_age_89_plus": False, "mortality_index_time": t0 - pd.Timedelta(days=9), "mortality_label": 0, "competing_death_flag": False, "readmission_30d_label": pd.NA, "split_group": "train"},
            # Subject 1 future admission relative to 103
            {"subject_id": 1, "hadm_id": 106, "admittime": t_future_admit, "dischtime": t_future_disch, "deathtime": pd.NaT, "admission_type": "EMERGENCY", "hospital_expire_flag": 0, "is_synthetic": True, "age_at_admission": 60.0, "is_age_89_plus": False, "mortality_index_time": t_future_admit + pd.Timedelta(hours=24), "mortality_label": 0, "competing_death_flag": False, "readmission_30d_label": 0, "split_group": "train"},
            # Subject 2 prior admission #201 (older than Subject 1's 103 -> must NEVER leak into Subject 1) and current #202 (val)
            {"subject_id": 2, "hadm_id": 201, "admittime": t0 - pd.Timedelta(days=20), "dischtime": t0 - pd.Timedelta(days=15), "deathtime": pd.NaT, "admission_type": "EMERGENCY", "hospital_expire_flag": 0, "is_synthetic": True, "age_at_admission": 65.0, "is_age_89_plus": False, "mortality_index_time": t0 - pd.Timedelta(days=19), "mortality_label": 0, "competing_death_flag": False, "readmission_30d_label": 0, "split_group": "val"},
            {"subject_id": 2, "hadm_id": 202, "admittime": t1, "dischtime": t1_disch, "deathtime": pd.NaT, "admission_type": "EMERGENCY", "hospital_expire_flag": 0, "is_synthetic": True, "age_at_admission": 65.0, "is_age_89_plus": False, "mortality_index_time": t1 + pd.Timedelta(hours=24), "mortality_label": 0, "competing_death_flag": False, "readmission_30d_label": 0, "split_group": "val"},
        ]
    )

    diagnoses = pd.DataFrame(
        [
            # MIMIC-IV style billing diagnosis from prior admission 101 (recorded_time NaT, is_billing_code=True)
            {"subject_id": 1, "hadm_id": 101, "seq_num": 1, "icd_code": "I509", "icd_version": 10, "icd_title": "Heart failure", "recorded_time": pd.NaT, "is_billing_code": True, "is_synthetic": True, "split_group": "train"},
            {"subject_id": 1, "hadm_id": 101, "seq_num": 2, "icd_code": "E119", "icd_version": 10, "icd_title": "Type 2 diabetes", "recorded_time": pd.NaT, "is_billing_code": True, "is_synthetic": True, "split_group": "train"},
            # Prior admission 102 repeats I509 (must deduplicate deterministically on target 103)
            {"subject_id": 1, "hadm_id": 102, "seq_num": 1, "icd_code": "I509", "icd_version": 10, "icd_title": "Heart failure", "recorded_time": pd.NaT, "is_billing_code": True, "is_synthetic": True, "split_group": "train"},
            # Target admission 103 current non-billing pre-index dx + blocked current billing dx
            {"subject_id": 1, "hadm_id": 103, "seq_num": 1, "icd_code": "J189", "icd_version": 10, "icd_title": "Pneumonia", "recorded_time": t_curr_admit + pd.Timedelta(hours=3), "is_billing_code": False, "is_synthetic": True, "split_group": "train"},
            {"subject_id": 1, "hadm_id": 103, "seq_num": 2, "icd_code": "99999", "icd_version": 9, "icd_title": "Current Billing Only", "recorded_time": pd.NaT, "is_billing_code": True, "is_synthetic": True, "split_group": "train"},
            # Exact boundary admission 104 dx (dischtime == 103.admittime -> must not attach to 103)
            {"subject_id": 1, "hadm_id": 104, "seq_num": 1, "icd_code": "BOUNDARY_EQ", "icd_version": 10, "icd_title": "Boundary", "recorded_time": pd.NaT, "is_billing_code": True, "is_synthetic": True, "split_group": "train"},
            # Missing dischtime admission 105 dx (must exclude for missing dischtime)
            {"subject_id": 1, "hadm_id": 105, "seq_num": 1, "icd_code": "MISSING_DISCH", "icd_version": 10, "icd_title": "No Disch", "recorded_time": pd.NaT, "is_billing_code": True, "is_synthetic": True, "split_group": "train"},
            # Future admission 106 dx relative to 103
            {"subject_id": 1, "hadm_id": 106, "seq_num": 1, "icd_code": "FUTURE_DX", "icd_version": 10, "icd_title": "Future", "recorded_time": pd.NaT, "is_billing_code": True, "is_synthetic": True, "split_group": "train"},
            # Subject 2 prior admission 201 has an unseen validation ICD code "VAL_ONLY_DX"
            {"subject_id": 2, "hadm_id": 201, "seq_num": 1, "icd_code": "VAL_ONLY_DX", "icd_version": 10, "icd_title": "Val Only", "recorded_time": pd.NaT, "is_billing_code": True, "is_synthetic": True, "split_group": "val"},
        ]
    )

    prescriptions = pd.DataFrame(
        [
            {"subject_id": 1, "hadm_id": 103, "starttime": t_curr_admit + pd.Timedelta(hours=2), "stoptime": t_curr_disch, "drug": "SynthAspirin 81mg", "dose_val_rx": "81", "dose_unit_rx": "mg", "route": "PO", "is_historical": True, "is_synthetic": True, "split_group": "train"},
            {"subject_id": 1, "hadm_id": 103, "starttime": t_curr_admit + pd.Timedelta(hours=6), "stoptime": t_curr_disch, "drug": "SynthLisinopril 10mg", "dose_val_rx": "10", "dose_unit_rx": "mg", "route": "PO", "is_historical": False, "is_synthetic": True, "split_group": "train"},
            {"subject_id": 2, "hadm_id": 202, "starttime": t1 + pd.Timedelta(hours=2), "stoptime": t1_disch, "drug": "SynthAspirin 81mg", "dose_val_rx": "81", "dose_unit_rx": "mg", "route": "PO", "is_historical": True, "is_synthetic": True, "split_group": "val"},
            {"subject_id": 2, "hadm_id": 202, "starttime": t1 + pd.Timedelta(hours=4), "stoptime": t1_disch, "drug": "SynthMetformin 500mg", "dose_val_rx": "500", "dose_unit_rx": "mg", "route": "PO", "is_historical": False, "is_synthetic": True, "split_group": "val"},
        ]
    )

    return ClinicalBundle(
        patients=patients,
        admissions=admissions,
        icustays=pd.DataFrame(columns=["subject_id", "hadm_id", "stay_id"]),
        chartevents=pd.DataFrame(columns=["subject_id", "hadm_id", "stay_id", "itemid", "item_label", "charttime", "valuenum", "valueuom", "is_synthetic"]),
        labevents=pd.DataFrame(columns=["labevent_id", "subject_id", "hadm_id", "itemid", "item_label", "charttime", "valuenum", "valueuom", "flag", "is_synthetic"]),
        clinical_notes=pd.DataFrame(columns=["note_id", "subject_id", "hadm_id", "note_type", "charttime", "text", "is_discharge_summary", "is_synthetic"]),
        diagnoses=diagnoses,
        prescriptions=prescriptions,
    )


def test_prior_admission_diagnoses_disabled_by_default() -> None:
    """Default configuration attaches zero prior-admission diagnoses and keeps strict baseline behavior."""
    bundle = _build_multi_admission_bundle()
    mort_off = gatekeep_mortality(bundle)
    readm_off = gatekeep_readmission(bundle)

    assert mort_off.audit["include_prior_admission_diagnoses"] is False
    assert mort_off.audit["prior_admission_diagnoses_attached"] == 0
    assert readm_off.audit["prior_admission_diagnoses_attached"] == 0
    # Only target admission 103's current non-billing J189 passes
    assert list(mort_off.diagnoses["icd_code"]) == ["J189"]
    assert mort_off.audit["blocked_billing_diagnoses"] > 0


def test_prior_admission_diagnoses_leakage_controls_and_deduplication() -> None:
    """Verify strict prior.dischtime < current.admittime, same-patient isolation, dedup, and raw timestamps."""
    bundle = _build_multi_admission_bundle()
    mort_on = gatekeep_mortality(bundle, include_prior_admission_diagnoses=True)
    readm_on = gatekeep_readmission(bundle, include_prior_admission_diagnoses=True)

    # Current billing dx on 103 must STILL remain blocked!
    dx_103 = mort_on.diagnoses[mort_on.diagnoses["hadm_id"] == 103]
    codes_103 = set(dx_103["icd_code"])
    assert {"J189", "I509", "E119"} == codes_103
    assert "99999" not in codes_103
    assert "BOUNDARY_EQ" not in codes_103
    assert "MISSING_DISCH" not in codes_103
    assert "FUTURE_DX" not in codes_103
    assert "VAL_ONLY_DX" not in codes_103

    # Deduplication across 101 and 102 keeps 1 copy of I509 (from earliest source 101)
    i509_rows = dx_103[dx_103["icd_code"] == "I509"]
    assert len(i509_rows) == 1
    assert int(i509_rows.iloc[0]["source_hadm_id"]) == 101
    assert i509_rows.iloc[0]["diagnosis_source"] == "prior_admission_history"
    assert pd.isna(i509_rows.iloc[0]["recorded_time"])
    assert pd.notna(i509_rows.iloc[0]["derived_available_time"])

    # Subject 2 admission 202 inherits prior admission 201 ("VAL_ONLY_DX") safely
    dx_202 = mort_on.diagnoses[mort_on.diagnoses["hadm_id"] == 202]
    assert set(dx_202["icd_code"]) == {"VAL_ONLY_DX"}

    # Audit counters report exclusions cleanly
    assert mort_on.audit["prior_admission_diagnoses_attached"] > 0
    assert mort_on.audit["prior_admission_dx_excluded_concurrent_or_future"] > 0
    assert mort_on.audit["prior_admission_dx_excluded_missing_dischtime"] > 0
    assert mort_on.audit["blocked_billing_diagnoses"] > 0
    assert readm_on.audit["prior_admission_diagnoses_attached"] > 0

    # Structured comorbidity extractor absorbs attached history cleanly for 103
    preproc_cfg = load_preprocessing_config(DEFAULT_PREPROCESSING_CONFIG_PATH)
    logger = TransformationAuditLogger(preproc_cfg["version"])
    feat_df, _, _ = extract_structured_feature_table(bundle, mort_on, preproc_cfg, logger)
    row_103 = feat_df.loc[feat_df["hadm_id"] == 103].iloc[0]
    assert int(row_103["dx_count_pre_index"]) == 3
    assert int(row_103["dx_has_chf"]) == 1
    assert int(row_103["dx_has_diabetes"]) == 1


def test_prior_admission_diagnoses_graph_builder_keeps_train_only_vocabulary() -> None:
    """Verify Branch B graph builder works with prior-admission diagnoses and keeps val/test unseen ICDs <UNK>."""
    bundle = _build_multi_admission_bundle()
    mort_on = gatekeep_mortality(bundle, include_prior_admission_diagnoses=True)
    # Remove missing-dischtime adm 105 so prescriptions/admissions align cleanly; add 3rd test subject for 3-split graph
    bundle_patients = pd.concat(
        [
            bundle.patients,
            pd.DataFrame(
                [{"subject_id": 3, "gender": "F", "anchor_age": 50, "anchor_year": 2150, "anchor_year_group": "2017", "is_age_89_plus": False, "dob": pd.NaT, "dod": pd.NaT, "is_synthetic": True, "source_dataset": "mimic_iv_synth", "split_group": "test"}]
            ),
        ],
        ignore_index=True,
    )
    t_test = pd.Timestamp("2150-03-01 08:00:00+00:00")
    bundle_adms = pd.concat(
        [
            bundle.admissions,
            pd.DataFrame(
                [{"subject_id": 3, "hadm_id": 301, "admittime": t_test, "dischtime": t_test + pd.Timedelta(days=3), "deathtime": pd.NaT, "admission_type": "EMERGENCY", "hospital_expire_flag": 0, "is_synthetic": True, "age_at_admission": 50.0, "is_age_89_plus": False, "mortality_index_time": t_test + pd.Timedelta(hours=24), "mortality_label": 0, "competing_death_flag": False, "readmission_30d_label": 0, "split_group": "test"}]
            ),
        ],
        ignore_index=True,
    )
    bundle_dx = pd.concat(
        [
            bundle.diagnoses,
            pd.DataFrame(
                [{"subject_id": 3, "hadm_id": 301, "seq_num": 1, "icd_code": "TEST_ONLY_DX", "icd_version": 10, "icd_title": "Test Only", "recorded_time": t_test + pd.Timedelta(hours=1), "is_billing_code": False, "is_synthetic": True, "split_group": "test"}]
            ),
        ],
        ignore_index=True,
    )
    bundle_rx = pd.concat(
        [
            bundle.prescriptions,
            pd.DataFrame(
                [{"subject_id": 3, "hadm_id": 301, "starttime": t_test + pd.Timedelta(hours=2), "stoptime": t_test + pd.Timedelta(days=2), "drug": "SynthAspirin 81mg", "dose_val_rx": "81", "dose_unit_rx": "mg", "route": "PO", "is_historical": False, "is_synthetic": True, "split_group": "test"}]
            ),
        ],
        ignore_index=True,
    )
    tri_bundle = ClinicalBundle(
        patients=bundle_patients,
        admissions=bundle_adms,
        icustays=bundle.icustays,
        chartevents=bundle.chartevents,
        labevents=bundle.labevents,
        clinical_notes=bundle.clinical_notes,
        diagnoses=bundle_dx,
        prescriptions=bundle_rx,
    )
    # Call gatekeep directly with include_prior_admission_diagnoses=True
    task_on = gatekeep_mortality(tri_bundle, include_prior_admission_diagnoses=True)
    # Build train-only diagnosis vocabulary & split graphs (val/test unseen ICDs must map to <UNK>=0)
    import torch
    from ml.branch_b_medication.graph_builder import _build_split_graph
    from ml.data_pipeline.medication_normalizer import (
        load_reference_ingredient_vocabulary,
        normalize_medications,
    )

    preproc_cfg = load_preprocessing_config(DEFAULT_PREPROCESSING_CONFIG_PATH)
    strip_tokens = set(preproc_cfg.get("medications", {}).get("strip_tokens", []))
    vocab_lookup, _ = load_reference_ingredient_vocabulary(
        Path("data/reference/drugbank_ddi_sample.csv"),
        Path("data/reference/contraindications_sample.csv"),
        strip_tokens=strip_tokens,
    )
    meds_df, _ = normalize_medications(
        task_on, vocab_lookup, strip_tokens, TransformationAuditLogger(preproc_cfg["version"])
    )
    adm_with_gender = task_on.features_admissions.merge(
        tri_bundle.patients[["subject_id", "gender"]].drop_duplicates("subject_id"),
        on="subject_id",
        how="left",
    )
    train_hadms = set(
        adm_with_gender.loc[adm_with_gender["split_group"] == "train", "hadm_id"].astype(int)
    )
    train_diags = task_on.diagnoses[task_on.diagnoses["hadm_id"].astype(int).isin(train_hadms)]
    train_codes = sorted({str(c).strip() for c in train_diags["icd_code"].dropna().tolist() if str(c).strip()})
    diag_vocab = {code: idx for idx, code in enumerate(["<UNK>", *train_codes])}
    assert "VAL_ONLY_DX" not in diag_vocab
    assert "TEST_ONLY_DX" not in diag_vocab
    assert {"I509", "E119", "J189"}.issubset(diag_vocab.keys())

    sorted_ing_ids = sorted(
        {int(e["ingredient_id"]) for entries in vocab_lookup.values() for e in entries}
    )
    med_vocab = {ing_id: idx for idx, ing_id in enumerate(sorted_ing_ids)}
    diag_med_edge_index = torch.zeros((2, 0), dtype=torch.long)

    # Splitting val graph succeeds without raising AssertionError on historical billing diagnoses
    # and maps VAL_ONLY_DX to diagnosis node 0 (<UNK>)
    val_graph = _build_split_graph(
        split_name="val",
        admissions_df=adm_with_gender,
        diagnoses_df=task_on.diagnoses,
        meds_mapped_df=meds_df,
        rx_raw_df=task_on.prescriptions,
        labevents_df=task_on.labevents,
        diagnosis_vocab=diag_vocab,
        medication_vocab=med_vocab,
        diag_med_edge_index=diag_med_edge_index,
    )
    assert val_graph.data["patient"].x.shape[0] == 2
    pd_edges = val_graph.data[("patient", "has_diagnosis", "diagnosis")].edge_index
    assert int(pd_edges.shape[1]) == 1
    assert int(pd_edges[1, 0].item()) == 0


def test_phase5b_governance_audit_includes_prior_admission_controls(tmp_path: Path) -> None:
    """Verify run_phase5b_governance_pipeline records prior_admission_diagnosis_controls in audit JSON."""
    res = run_phase5b_governance_pipeline(
        data_source="synthetic",
        split_output_dir=tmp_path / "splits",
        audit_output_path=tmp_path / "governance_audit.json",
    )
    audit = res["audit"]
    assert "prior_admission_diagnosis_controls" in audit
    assert audit["prior_admission_diagnosis_controls"]["enabled"] is False
