# MediCortex AI — Leakage Controls & Reproducibility Rules

All data processing, model training, and evaluation pipelines must pass the following **6 strict leakage controls** defined in Section IV.D of the research paper:

1. **Strict Pre-Index Temporal Cutoff:**
   - All structured predictors, vitals, labs, clinical notes, and diagnostic context must have timestamps strictly *before* the prediction index time (`admittime + 24h` for In-Hospital Mortality; `dischtime` for 30-Day Readmission).
2. **No Post-Discharge Billing or Discharge Documentation in Mortality:**
   - Final ICD billing codes and discharge summaries must never enter the In-Hospital Mortality model.
3. **Train-Only Preprocessing Parameters:**
   - Imputation statistics, scaling parameters, outlier thresholds, and feature selection must be computed on the **Training split only** and applied unchanged to Validation and Test.
4. **Validation-Only Calibration & Threshold Selection:**
   - Decision thresholds, hyperparameter tuning, and probability calibration (`Platt` / `Isotonic`) must use the **Validation split only**. The Test split remains locked until final one-time evaluation.
5. **Out-of-Fold (OOF) LightGBM Scores for Fusion:**
   - When training the Late-Fusion MLP (`z_f = [x_s; p_GBM; z_t]`), `p_GBM` values for training examples must be generated out-of-fold (grouped by patient) so the fusion network does not overfit to LightGBM's in-sample fit.
6. **Graph Isolation for Branch B:**
   - Nodes belonging to held-out (Validation/Test) patients and target `patient -> medication` edges for training examples must never be passed as message-passing edges in the GraphSAGE training graph.

## Additional Safeguard
- **Patient-Level Partitioning (70 / 15 / 15):** Every hospital admission (`hadm_id`) belonging to a patient (`subject_id`) must reside in the **same** split (`train`, `val`, or `test`), ordered temporally where feasible.
- **Bio_ClinicalBERT Pre-Training Overlap Check:** Because `Bio_ClinicalBERT` was pre-trained on MIMIC-III notes (and MIMIC-IV overlaps partially in historical EHR populations depending on cohort release), evaluation reports must document potential pre-training/cohort overlap as a study limitation.
- **Phase 5B Implementation:** Controls #1, #2, missing-timestamp rejection, feature/label separation, competing-death exclusion, and 70/15/15 `subject_id` partitioning (`data/processed/patient_splits.csv`) are enforced in `ml/data_pipeline/validation.py`, `splitter.py`, and `temporal_gatekeeper.py`, with audit logs written to `ml_artifacts/governance/governance_audit.json`.
- **Phase 5C Implementation (Control #3):** `ml/data_pipeline/structured_preprocessor.py` and `preprocess.py` fit `SimpleImputer` and `StandardScaler` exclusively on `split_group == "train"` rows, persist fitted transformers under `ml_artifacts/preprocessing/<task>/`, apply them unchanged to `val` and `test`, and log every transformation to `ml_artifacts/transformation_logs/transformations_<task>.jsonl`.
- **Phase 5D Verification Gate:** `ml/data_pipeline/run_pipeline.py` enforces end-to-end provenance consistency, zero `subject_id` overlap in saved split CSVs, feature/label alignment, zero NaN/Inf in model-ready features, SHA-256 artifact manifests, and JSONL transformation log validation under `ml_artifacts/pipeline_runs/<run_id>/`.
- **Phase 6 Branch A Implementation (Controls #4 & #5):**
  - `ml/branch_a_risk/lightgbm_model.py` generates training `p_GBM` strictly via patient-grouped (`subject_id`) Out-of-Fold cross-validation (`oof_config.patient_overlap_verified=True`), reserving validation and test patients completely outside training.
  - `ml/branch_a_risk/clinical_bert_model.py` tokenizes raw cleaned pre-index notes using the genuine `emilyalsentzer/Bio_ClinicalBERT` tokenizer (never reusing Phase 5C fallback token IDs as BERT inputs), excluding discharge summaries and post-index notes for mortality and post-discharge notes for readmission, and performing internal patient-grouped monitoring within `train` only.
  - `ml/branch_a_risk/late_fusion_mlp.py` fuses only `[x_s; p_GBM_OOF; z_t]` on `train` (without val/test labels or early stopping on official val/test).
  - `ml/branch_a_risk/calibration.py` fits Platt Scaling / Isotonic Regression strictly on the validation split (`fitted_on_split="val"`), while `ml/evaluation/evaluate_risk.py` keeps the test split locked until final evaluation and flags small/single-class cohorts transparently.
- **Phase 7 Branch B Implementation (Control #6):**
  - `ml/branch_b_medication/graph_builder.py` guarantees `0` `subject_id` overlap across `train`/`val`/`test` graphs, computes `diagnosis_vocab` and `(diagnosis, associated_with, medication)` population edges strictly from `train` patients, excludes billing diagnoses and post-index prescriptions, and strictly masks held-out target `(patient, medication)` edges out of `(patient, received_medication, medication)` message passing.
  - `ml/branch_b_medication/graphsage_bpr.py` excludes both target and observed historical medications from BPR negative sampling and computes inductive patient embeddings for `val`/`test`/unseen patients using only permitted pre-index diagnoses and historical medication edges without retraining.
  - `ml/branch_b_medication/safety_screener.py` keeps deterministic safety screening decoupled from ML parameters; unobserved medications in BPR are never treated as clinically contraindicated, and ML scores can never override `flagged` or `unresolved` safety outcomes.
- **Phase 8 XAI Implementation:**
  - `ml/explainability/shap_explainer.py` computes global SHAP importance strictly on `train` and generates held-out `test` explanations without modifying LightGBM weights or using test samples for background fitting.
  - `ml/explainability/integrated_gradients.py` attributes only temporally gatekept pre-index notes (no discharge summaries in mortality), redacts patient identifiers/4+ digit IDs, and excludes raw clinical note dumps from JSON logs.
  - `ml/explainability/gnn_explainer.py` explains inductive masked-target `HeteroData` subgraphs with frozen GraphSAGE parameters and never allows graph explanations to override deterministic safety screening verdicts.
- **Phase 9 FastAPI API Enforcement:**
  - `backend/app/schemas/clinical_support.py` rejects `recorded_time >= prediction_index_time`, `charttime >= prediction_index_time`, `starttime >= prediction_index_time`, `note_charttime >= prediction_index_time`, and underage inputs (`age < 18`).
  - `backend/app/services/clinical_ml_service.py` blocks final billing diagnosis codes (`is_billing_code=True`) and discharge summaries on mortality predictions, applies only train-fitted Phase 5C imputer/scaler parameters, protects PHI by never returning or logging raw `clinical_note_text`, and forbids ML scores or XAI outputs from overriding deterministic `SafetyScreener` decisions.
- **Phase 12B Part 3 Controls (Prior-Admission ICD History & Sharded Feature Store):**
  - `ml/config/pipeline_config.yaml` defaults `cohort.include_prior_admission_diagnoses: false` so baseline runs never attach prior discharge codes unless explicitly enabled. When enabled, `_extract_prior_admission_diagnoses()` in `ml/data_pipeline/temporal_gatekeeper.py` enforces same `subject_id`, `prior.hadm_id != current.hadm_id`, `prior.dischtime IS NOT NULL`, strict `prior.dischtime < current.admittime`, deterministic deduplication on `(hadm_id, icd_code, icd_version)`, and explicit `derived_available_time = prior.dischtime` provenance without backfilling or modifying raw `recorded_time`. Current-admission billing diagnoses (`is_billing_code=True`) remain strictly blocked, and Branch B `diagnosis_vocab` remains fitted on `train` only.
  - `ml/data_pipeline/feature_store_reader.py` and `partitioning.py` enforce `manifest_version` validation, relative-path traversal rejection, SHA-256 verification per `.csv.gz` and `.npz` shard, atomic staging/commit, and strict source isolation (`synthetic` vs `mimic_iv`).
- **Phase 13 Controls (Serving Skew, PHI-Free Ledger & RAG Guardrails):**
  - `backend/app/services/model_registry.py` and `clinical_ml_service.py` enforce live feature-schema SHA-256 equality and `(1, 93)` vector shape validation against saved LightGBM/MLP metadata before inference.
  - `backend/app/services/prediction_history_service.py` persists strictly anonymized prediction metrics to `PREDICTION_HISTORY_PATH` without writing synthetic inference records to `medicortex_db` or storing raw clinical text/identifiers.
  - `ml/rag_knowledge/ingestor.py` and `retriever.py` forbid indexing raw clinical directories (`data/raw/`, `mimic_iv`, `.env`), reject prompt-injection or SSN/MRN queries, and return `insufficient_evidence=true` whenever corpus similarity falls below `RAG_MIN_SIMILARITY`.
