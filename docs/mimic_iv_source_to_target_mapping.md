# MediCortex AI — MIMIC-IV Source-to-Target Data Mapping (Phase 12A)

This document defines the exact source-to-target mappings from authorized **MIMIC-IV (`hosp`, `icu`)** and optional **MIMIC-IV-Note (`note`)** CSV/CSV.GZ tables into MediCortex AI's canonical internal pipeline (`ml/data_pipeline/ingestion.py`), PostgreSQL schemas (`ehr`, `safety`), Branch A risk models, Branch B heterogeneous graph, and deterministic safety rules.

---

## 1. Required MIMIC-IV Modules, Tables, and Fields by Task

### 1.1 Cohort Demographics & Encounter Outcomes (Both Mortality & 30-Day Readmission)

| MIMIC-IV File | Mandatory? | Required Native Columns | Optional Native Columns | Target Mapping (`ClinicalBundle` / `ehr.*` / Model Task) |
| :--- | :--- | :--- | :--- | :--- |
| `hosp/patients.csv[.gz]` | **Yes** | `subject_id`, `gender`, `anchor_age`, `anchor_year` | `anchor_year_group`, `dod` | `patients.subject_id` (70/15/15 patient split key), `gender`, `anchor_age`, `anchor_year`, `is_age_89_plus` (`anchor_age >= 89`), `dod` (post-discharge censoring/mortality cross-check). Never derives exact age from shifted dates. |
| `hosp/admissions.csv[.gz]` | **Yes** | `subject_id`, `hadm_id`, `admittime` | `dischtime`, `deathtime`, `admission_type`, `hospital_expire_flag`, `discharge_location` | **Mortality Task:** `mortality_index_time = admittime + 24h`, `mortality_label` (`hospital_expire_flag == 1` or `deathtime` within admission).<br>**30-Day Readmission Task:** `index_time = dischtime`, excludes in-hospital deaths (`competing_death_flag = True`), `readmission_30d_label = 1` when subsequent `admittime` for same `subject_id` satisfies `0 < next_admittime - dischtime <= 30 days`. |
| `icu/icustays.csv[.gz]` | Optional | `subject_id`, `hadm_id`, `stay_id`, `intime` | `outtime`, `first_careunit`, `last_careunit`, `los` | Preserves `subject_id -> hadm_id -> stay_id`. Generates pre-index ICU exposure features (`has_icu_stay`, `icu_stay_count` where `intime < index_time`). Non-ICU admissions are retained cleanly (`stay_id = NULL`). |

### 1.2 Clinical Measurements (Vitals & Laboratory Results)

| MIMIC-IV File | Mandatory? | Required Native Columns | Optional Native Columns | Target Mapping & ItemID Configuration |
| :--- | :--- | :--- | :--- | :--- |
| `icu/chartevents.csv[.gz]` | Optional | `subject_id`, `hadm_id`, `itemid`, `charttime` | `stay_id`, `valuenum`, `valueuom` | Enriched with `icu/d_items` (`itemid -> label`). Mapped to `ehr.clinical_measurements` and structured features (`last`, `mean`, `min`, `max`, `count`, missingness, out-of-range flags) strictly where `charttime < index_time`. Not assumed present for non-ICU admissions. |
| `hosp/labevents.csv[.gz]` | Optional | `subject_id`, `itemid`, `charttime` | `labevent_id`, `hadm_id`, `valuenum`, `valueuom`, `flag` | Enriched with `hosp/d_labitems` (`itemid -> label`). Outpatient rows with null `hadm_id` are linked/filtered cleanly via admission time bounds during ingestion validation. Strictly `charttime < index_time`. |
| `icu/d_items.csv[.gz]` | Optional | `itemid`, `label` | `category`, `unitname` | Populates `item_label` metadata for `chartevents`. |
| `hosp/d_labitems.csv[.gz]` | Optional | `itemid`, `label` | `category`, `fluid` | Populates `item_label` metadata for `labevents`. |

#### Canonical Measurement ItemID Alignment (`ml/config/clinical_mappings.yaml`)

Centralized in `ml/config/clinical_mappings.yaml` and validated/hydrated by `ml/data_pipeline/item_mapping.py` into both `pipeline_config.yaml` and `preprocessing_config.yaml`. Missing (`missing_unit`) and unsupported (`unknown_unit`) source units are quarantined without conversion, while original values, units, `itemid`, `source_label`, and `measurement_modality` are preserved.

| Canonical Metric | Configured `itemid` | Canonical Unit | Accepted Unit Conversions | Physiological Plausibility Range | Modality & Real-MIMIC-IV Audit Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `heart_rate` | `220045` | `bpm` | `bpm` | `[20.0, 240.0]` | Native MIMIC-IV `chartevents` Heart Rate ID. |
| `systolic_bp` | `220179`, `220050` | `mmHg` | `mmHg` | `[40.0, 280.0]` | `220179` (`non_invasive_cuff`) and `220050` (`invasive_arterial_line`) both map to `systolic_bp` in `mmHg` while retaining distinct `itemid`, `source_label`, and `measurement_modality`. |
| `respiratory_rate` | `220210` | `breaths/min` | `breaths/min`, `insp/min` | `[4.0, 60.0]` | Native MIMIC-IV `chartevents` Respiratory Rate uses `insp/min` (1:1 breaths/min); synthetic fixtures use `breaths/min`. |
| `temperature` | `223761`, `223762` | `degC` | `223761`: `degC`/`C`/`°C`, `degF`/`F`/`°F`; `223762`: `degC`/`C`/`°C` | `[25.0, 44.0]` | `223762` (*Temperature Celsius*) restricts to Celsius unit strings so Fahrenheit measurements cannot be misread; `223761` retains Fahrenheit/Celsius conversion support for backward-compatible synthetic fixtures. |
| `spo2` | `220277` | `%` | `%` | `[50.0, 100.0]` | Native MIMIC-IV O2 Saturation Pulseoxymetry (`220277`). |
| `creatinine` | `50912` | `mg/dL` | `mg/dL`, `umol/L` (`0.011312x`) | `[0.1, 25.0]` | Native `hosp/labevents` Creatinine (`50912`). Feeds SafetyScreener renal threshold checks. |
| `glucose` | `50931` | `mg/dL` | `mg/dL`, `mmol/L` (`18.0182x`) | `[20.0, 1200.0]` | Native `hosp/labevents` Glucose (`50931`). |
| `sodium` | `50983` | `mEq/L` | `mEq/L`, `mmol/L` (`1.0x`) | `[100.0, 180.0]` | Centralized in `clinical_mappings.yaml` and synchronized across both `pipeline_config.yaml` and `preprocessing_config.yaml`. |
| `hematocrit` | `51221` | `%` | `%` | `[10.0, 75.0]` | Native `hosp/labevents` Hematocrit (`51221`). |
| `wbc` | `51301` | `K/uL` | `K/uL`, `K/mcL`, `10^3/uL` (`1.0x`) | `[0.1, 200.0]` | Native `hosp/labevents` White Blood Cells (`51301`). |
| `inr` | `51237` | `ratio` | `ratio` | `[0.5, 15.0]` | Native `hosp/labevents` INR(PT) (`51237`). Unresolved real-data question: if genuine MIMIC-IV INR rows carry NULL `valueuom`, decide explicitly in Phase 12B after PhysioNet inspection rather than bypassing missing-unit checks globally. |

### 1.3 Clinical Notes (`MIMIC-IV-Note` Separate Optional Module)

| Source File | Mandatory? | Required Native Columns | Optional Native Columns | Target Mapping & Task Policy |
| :--- | :--- | :--- | :--- | :--- |
| `note/radiology.csv[.gz]` | Optional | `subject_id`, `hadm_id`, `charttime`, `text` | `note_id`, `note_type`, `storetime` | Mapped to `clinical_notes` (`is_discharge_summary = False`). Eligible for both Mortality (`charttime < admittime + 24h`) and Readmission (`charttime < dischtime`). Tokenized in `512`-token chunks (`Bio_ClinicalBERT`), max stride `64`, preserving negation. |
| `note/discharge.csv[.gz]` | Optional | `subject_id`, `hadm_id`, `charttime`, `text` | `note_id`, `note_type`, `storetime` | Mapped to `clinical_notes` (`is_discharge_summary = True`, `note_type = "DS"`). **Blocked from Mortality features** and blocked post-`dischtime` from Readmission predictors. |

> Core `hosp` and `icu` pipelines execute normally without `MIMIC-IV-Note` by triggering missing-note fallback indicators (`clinical_note_missing` / fallback embedding).

### 1.4 Diagnosis & Medication History

| MIMIC-IV File | Mandatory? | Required Native Columns | Optional Native Columns | Target Mapping & Governance Behavior |
| :--- | :--- | :--- | :--- | :--- |
| `hosp/diagnoses_icd.csv[.gz]` | Optional | `subject_id`, `hadm_id`, `icd_code` | `seq_num`, `icd_version`, `recorded_time`, `is_billing_code` | Enriched with `hosp/d_icd_diagnoses` (`icd_code`, `icd_version -> long_title`). Supports ICD-9 and ICD-10 comorbidity prefixes (`chf`, `afib`, `diabetes`, `hypertension`, `ckd`, `pneumonia`) and Branch B `(patient, has_diagnosis, diagnosis)` graph edges. **Crucial Real-Data Rule:** Because native MIMIC-IV `hosp/diagnoses_icd` reflects discharge billing assignment without `recorded_time`, `ingestion.py` sets `is_billing_code=True` by default when timestamps are absent, excluding them from mortality predictors; Phase 12B may incorporate **prior-admission** ICD history (`prior_hadm.dischtime < current_admittime`) for leakage-free chronic comorbidities. |
| `hosp/d_icd_diagnoses.csv[.gz]` | Optional | `icd_code`, `long_title` | `icd_version` | Lookup dictionary enriching `icd_title`. |
| `hosp/prescriptions.csv[.gz]` | Optional | `subject_id`, `hadm_id`, `starttime`, `drug` | `stoptime`, `dose_val_rx`, `dose_unit_rx`, `route`, `is_historical` | Mapped to `ehr.medications` and normalized to canonical `ingredient_id` via medication normalization pipeline. Used strictly where `starttime < index_time` for Branch A historical medication counts and Branch B `(patient, received_medication, medication)` graph edges + target masking. |

---

## 2. Canonical Internal Pipeline -> Downstream Target Systems

1. **PostgreSQL Relational Storage (`ehr` & `safety` schemas):**
   - `ehr.patients`, `ehr.admissions`, `ehr.clinical_measurements`, `ehr.clinical_notes`, `ehr.diagnoses`, `ehr.medications` populated only via explicit authorized ingestion scripts (never mixed with synthetic rows).
   - `safety.drug_ingredients`, `safety.ddi_rules`, `safety.contraindication_rules` require authorized curated clinical interaction & contraindication knowledge bases prior to production clinical use (replacing `data/reference/*_sample.csv` synthetic fixtures).
2. **Branch A Risk Models (`ml/branch_a_risk/`):**
   - Separate structured matrices (`features_<split>.csv`, `labels_<split>.csv`) and Bio_ClinicalBERT note chunks (`tokenized_notes_<split>.npz`) for `mortality` and `readmission_30d`.
3. **Branch B Knowledge Graph & Safety (`ml/branch_b_medication/`):**
   - `Patient`, `Diagnosis`, and normalized `Medication` ingredient nodes with directed edges `(patient, has_diagnosis, diagnosis)`, `(patient, received_medication, medication)`, and `(diagnosis, associated_with, medication)`.
   - Independent `SafetyScreener` decoupled from BPR scores.
