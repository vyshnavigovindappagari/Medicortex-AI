# MediCortex AI — MIMIC-IV Governance, Quality, De-Identification, Scale & Isolation Spec (Phase 12A)

---

## 1. Patient-Level & Temporal Leakage Prevention Requirements

All authorized MIMIC-IV runs must preserve MediCortex AI's 6 core leakage safeguards:

1. **Strict Patient-Level Partitioning (70 / 15 / 15):**
   - Split strictly on unique `subject_id` values (`ml/data_pipeline/splitter.py`), never on individual `hadm_id` or `stay_id` rows.
   - Zero `subject_id` overlap across `train`, `val`, and `test` splits (`governance_audit.json` + Phase 5D validation gate).
2. **Task-Specific Strict Pre-Index Temporal Cutoffs (`<` operator):**
   - **24h Mortality:** `index_time = admittime + 24 hours`. Only `chartevents`, `labevents`, `icustays`, `prescriptions`, and non-discharge `clinical_notes` with valid UTC timestamps strictly `< index_time` are admitted (`temporal_gatekeeper.py`). Records missing timestamps are rejected.
   - **30-Day Readmission:** `index_time = dischtime`. Only measurements, prescriptions, and notes strictly `< dischtime` enter predictors. In-hospital deaths (`hospital_expire_flag == 1` or `deathtime <= dischtime`) are excluded via `competing_death_flag = True` rather than labeled negative.
3. **Discharge Summary & Billing Code Exclusion:**
   - Discharge summaries (`note/discharge`) and post-discharge billing diagnosis codes (`is_billing_code = True`) must never enter In-Hospital Mortality features.
   - For real MIMIC-IV `hosp/diagnoses_icd` (which records final billing codes at discharge without intra-stay timestamps), current-stay billing codes must remain flagged `is_billing_code = True`; chronic comorbidity extraction for real data must rely strictly on **prior historical admissions** (`prior_hadm.dischtime < current_admittime`).
4. **Train-Only Preprocessing & Graph Construction:**
   - `SimpleImputer`, `StandardScaler`, physiological train clip bounds, and Branch B `diagnosis_vocab` / `(diagnosis, associated_with, medication)` graph structure are derived strictly from `split_group == "train"` rows.
   - Training `p_GBM` inputs to Late-Fusion MLP must be generated via patient-grouped Out-of-Fold CV (`subject_id` grouped); validation split is reserved for Platt/Isotonic calibration (`fitted_on_split = "val"`), and test split stays locked until final evaluation.
5. **Inductive Graph Masking:**
   - Validation/test patient nodes and held-out target `(patient, medication)` edges are strictly excluded from Branch B message passing and negative sampling.
6. **Bio_ClinicalBERT Pre-Training Overlap Disclosure:**
   - `emilyalsentzer/Bio_ClinicalBERT` was pre-trained on MIMIC-III (`NOTEEVENTS`). Because Beth Israel Deaconess Medical Center historical windows overlap between MIMIC-III (2001–2012) and early MIMIC-IV cohorts, any MIMIC-IV evaluation report must document this potential text pre-training overlap as a formal methodological limitation and run structured-only (`LightGBM`) + ablation benchmarks alongside fusion.

---

## 2. Data Quality Checks, Missing-Value Handling & De-Identification Safeguards

### 2.1 Ingestion & Schema Quality Gates (`ml/data_pipeline/ingestion.py` & `validation.py`)
- Normalize all timestamps to UTC (`pd.to_datetime(..., utc=True, errors="coerce")`) and record malformed timestamp/ID counts explicitly in ingestion summaries (never silently corrupting invalid strings).
- Enforce foreign-key integrity: drop/log orphaned admissions without valid `subject_id`, and validate `icustays` against `(subject_id, hadm_id)` while preserving hospital admissions that have zero ICU stays or chartevents.
- Deduplicate exact duplicate patient/admission/note records while logging excluded row reasons and counts.

### 2.2 Unit Standardization, Plausibility Checks & Missingness
- **Explicit Unit Whitelist (`ml/config/preprocessing_config.yaml`):** Perform affine conversions (`degF -> degC`, `umol/L -> mg/dL`, `mmol/L -> mg/dL`) only when both source unit (`valueuom`) and target unit are recognized; flag unknown/unsupported units and preserve original values for auditability (`transformations_<task>.jsonl`).
- **Physiological Plausibility Bounds:** Extreme out-of-range measurements are flagged (`is_out_of_range = 1`) and clipped to training bounds rather than silently dropped, preserving abnormal clinical signals and audit logs.
- **Explicit Missingness Indicators:** Every clinical metric pairs with binary missingness flags (`<metric>_missing`) and clinical notes pair with `clinical_note_missing` before median imputation (`fit_on_split_only: "train"`). Safety screening marks missing renal/INR/allergy/route/dose criteria as **`unresolved`**—never assuming safety.

### 2.3 De-Identification & PHI Safeguards
- **MIMIC-IV 89+ Age Policy:** Patients with `anchor_age >= 89` are flagged `is_age_89_plus = True` and capped at `89`; never back-calculate chronological birthdates or true ages from shifted `anchor_year` / date offsets.
- **Zero PHI Exposure in Logs, Artifacts & UI:**
  - `governance_audit.json`, `pipeline_report.*`, `transformations_*.jsonl`, and FastAPI responses (`xai`, `decision-support`) must never emit patient names, raw clinical note passages, or raw database/JWT secrets.
  - Integrated Gradients token attributions apply identifier/multi-digit redaction (`ml/explainability/integrated_gradients.py`).
  - React SPA keeps clinical input snapshots strictly in-memory (`ClinicalSessionContext`)—never writing clinical notes to `localStorage`, `sessionStorage`, or URL query strings.

---

## 3. Storage & Processing Requirements Estimate (Planning Reference — No Data Downloaded)

Approximate full-release footprint ranges for **MIMIC-IV (`hosp` + `icu`)** and **MIMIC-IV-Note** (published PhysioNet distribution characteristics vs measured local workstation capacity):

| Component | Approx. Compressed Download (`.csv.gz`) | Approx. Extracted CSV Footprint | Recommended Working / Processed Buffer |
| :--- | :--- | :--- | :--- |
| `MIMIC-IV` (`hosp` + `icu`) | ~6–8 GB | ~45–60 GB (primarily `icu/chartevents.csv` ~30+ GB & `hosp/labevents.csv` ~15+ GB) | +20–30 GB (filtered subsets, Parquet/CSV splits, DB tables if loaded) |
| `MIMIC-IV-Note` (`discharge` + `radiology`) | ~2–3 GB | ~6–10 GB | +5–15 GB (`Bio_ClinicalBERT` tokenized `.npz` + `float32(N, 768)` embeddings) |
| **Total Estimated Storage** | **~8–11 GB** | **~51–70 GB** | **~75–115 GB recommended total free space** |

- **Verified Local Disk Headroom:** Local drive `C:\` has **`294.64 GB` free** out of `475.67 GB`, which is sufficient for staged compressed archives, selective extraction, and processed outputs without disk exhaustion.
- **Observed Memory & Ingestion Bottleneck & Phase 12B Part 1 Mitigation:**
  - Full MIMIC-IV `icu/chartevents.csv.gz` (~313M+ rows) or `hosp/labevents.csv.gz` (~118M+ rows) cannot be loaded monolithically on 16–32 GB workstations.
  - **Implemented in Phase 12B Part 1 (`ml/data_pipeline/ingestion.py`):** Streaming chunked `.csv` / `.csv.gz` ingestion (`IngestionConfig`, default `chunk_size=250_000`) with `usecols` C-parser column projection (discarding unused raw columns before DataFrame allocation), context-managed reader cleanup, optional `filter_to_cohort_hadm_ids` and `allowed_itemids` pre-filtering, optional cross-chunk deduplication, and single post-stream concatenation. For full MIMIC-IV ingestion, keep files compressed (`.csv.gz`) and tune `chartevents_chunk_size` / `labevents_chunk_size` between `100_000` and `250_000` rows.
- **Compute & Latency Bottleneck (Grounded in Phase 11 Benchmarks):**
  - On current CPU hardware, full `Bio_ClinicalBERT` fine-tuning and embedding extraction across hundreds of thousands of MIMIC-IV-Note stays will require multi-hour/multi-day CPU execution unless **GPU acceleration (CUDA)** or **bounded cohort/batch tokenization** is used; Branch A model checkpoint memory footprint is ~`1.3 GB` RSS (`1672.94 MB` loaded alongside Python runtime).

---

## 4. Strict Synthetic vs. Future Real-Data Pipeline Isolation

MediCortex AI enforces strict physical and logical isolation between synthetic test pipelines and authorized real-data pipelines:

1. **Explicit Source Selection (`--source`):**
   - `python -m ml.data_pipeline.run_pipeline --source synthetic` reads exclusively `data/raw/synthetic/` (`is_synthetic=True`).
   - `python -m ml.data_pipeline.run_pipeline --source mimic_iv` reads exclusively `data/raw/mimic_iv/` (and `data/raw/mimic_iv_note/` when present) (`is_synthetic=False`), and **aborts immediately** if mandatory MIMIC-IV files are absent (never silently falling back to synthetic records).
2. **Isolated Output Directories (Phase 12B Enforcement):**
   - Keep synthetic outputs untouched under `data/raw/synthetic/`, `data/processed/`, and current synthetic Phase 6–8 checkpoints under `ml_artifacts/`.
   - Future real MIMIC-IV runs must target dedicated isolated directories via CLI arguments (`--processed-dir data/processed_mimic_iv`, `--artifacts-dir ml_artifacts/mimic_iv/preprocessing`, `--logs-dir ml_artifacts/mimic_iv/transformation_logs`, `--governance-audit ml_artifacts/mimic_iv/governance/governance_audit.json`, `--runs-dir ml_artifacts/mimic_iv/pipeline_runs`).
3. **Separate Database & Reference Governance:**
   - Never insert MIMIC-IV patient records alongside synthetic test fixtures in PostgreSQL `ehr` tables.
   - Replace synthetic test rule fixtures (`data/reference/drugbank_ddi_sample.csv`, `data/reference/contraindications_sample.csv`) with authorized, version-controlled clinical pharmacology rules prior to any non-prototype clinical validation study.
4. **Provenance Flags (`is_synthetic` / `data_source`):**
   - Pipeline manifests, model evaluation reports, FastAPI responses, and React UI banners inspect and surface `is_synthetic` / `is_synthetic_rules` explicitly so synthetic validation outputs can never be mistaken for real-world clinical evidence.
