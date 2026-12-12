# MediCortex AI — MIMIC-IV Access-Readiness Checklist & PhysioNet Prerequisites (Phase 12A)

> **Status Notice:** PhysioNet credentialing and MIMIC-IV / MIMIC-IV-Note access approval are **PENDING**. No genuine MIMIC-IV files are stored in this workspace (`data/raw/mimic_iv` and `data/raw/mimic_iv_note` do not yet exist locally). All current Phase 1–11 pipelines and checkpoints use synthetic development fixtures only.

---

## 1. PhysioNet Credentialing & Data Access Prerequisites

Genuine MIMIC-IV (`hosp`, `icu`) and `MIMIC-IV-Note` require formal credentialing and signed Data Use Agreements (DUA) via PhysioNet prior to any download or processing:

1. **PhysioNet Account Creation & Institutional Affiliation:**
   - Register a PhysioNet account tied to your academic/research institution email and complete identity verification (`https://physionet.org/`).
2. **Required Human-Subjects Training (CITI Program):**
   - Complete the MIT-specified **CITI "Data or Specimens Only Research"** training course (valid completion certificate within PhysioNet's active validity window).
   - Ensure the certificate PDF/report matches the exact legal name on the PhysioNet profile and includes the completion report URL/ID for reviewer verification.
3. **Credentialed User Application:**
   - Submit the PhysioNet Credentialing application (training certificate + institutional reference/supervisor details).
   - Wait for formal email confirmation of **Credentialed User** status before requesting restricted datasets.
4. **Independent Dataset DUA Signatures:**
   - Accept and sign the **PhysioNet Credentialed Health Data Use Agreement** separately for:
     - **MIMIC-IV** (`hosp` and `icu` modules — primary clinical dataset).
     - **MIMIC-IV-Note** (`note` module — optional free-text discharge & radiology notes).
5. **Mandatory Data Use Agreement Compliance Controls:**
   - Never share PhysioNet credentials, raw CSV/CSV.GZ extracts, or individual patient snippets publicly, via email, or with unauthorized third parties.
   - Never commit `data/raw/mimic_iv/`, `data/raw/mimic_iv_note/`, `data/processed/`, or `*.csv.gz` / `*.parquet` files to Git (protected by `.gitignore`).
   - Never transmit clinical note text or row-level MIMIC records to external third-party APIs or LLM services.
   - Do not attempt to re-identify any patient, reconstruct shifted dates, or derive exact chronological ages beyond the documented `89+` cap.

---

## 2. Project Access-Readiness Checklist

| # | Readiness Control | Target Component / Path | Current Verification Status |
| :--- | :--- | :--- | :--- |
| 1 | PhysioNet credentialing approved | PhysioNet account (`https://physionet.org`) | **Pending Approval** |
| 2 | CITI "Data or Specimens Only Research" certificate verified | PhysioNet profile | **Pending Verification** |
| 3 | Signed DUA for `MIMIC-IV` (`hosp`, `icu`) | PhysioNet dataset page | **Pending Approval** |
| 4 | Signed DUA for `MIMIC-IV-Note` (`note`, optional) | PhysioNet dataset page | **Pending Approval** |
| 5 | Environment config supports `mimic_iv` & note paths | `.env.example`, `backend/app/core/config.py`, `ml/config/pipeline_config.yaml` | **Ready** (`MIMIC_IV_RAW_DIR=./data/raw/mimic_iv`, `MIMIC_IV_NOTE_DIR=./data/raw/mimic_iv_note`) |
| 6 | Native MIMIC-IV `.csv` / `.csv.gz` ingestion adapter implemented | `ml/data_pipeline/ingestion.py` (`_ingest_mimic_iv`) | **Ready for small/chunk-adapted batches** (chunked `itemid`/cohort streaming recommended for full MIMIC-IV in Phase 12B) |
| 7 | `anchor_age` & `89+` age policy implemented | `ml/data_pipeline/validation.py` (`_compute_admission_ages`) | **Ready** (`is_age_89_plus` flag preserved; no shifted-date age reconstruction) |
| 8 | Optional `icu` and `note` missing-table tolerance | `ml/data_pipeline/ingestion.py` | **Ready** (hospital-only admissions & missing notes tolerated) |
| 9 | Strict patient-level 70/15/15 splitter (`subject_id`) | `ml/data_pipeline/splitter.py` | **Ready** (zero patient overlap verified) |
| 10 | Temporal gatekeeper (`charttime < index_time`) | `ml/data_pipeline/temporal_gatekeeper.py` | **Ready** (mortality `admittime+24h`, readmission `dischtime`, competing death & billing exclusion) |
| 11 | Strict synthetic-vs-real CLI guard (`--source`) | `ml/data_pipeline/run_pipeline.py` | **Ready** (`--source mimic_iv` fails fast if mandatory files missing; zero silent synthetic fallback) |
| 12 | PostgreSQL schemas (`ehr`, `safety`, `public`) & Alembic head | `medicortex_db` (`ff11cfafec10 (head)`) | **Ready** (`0` synthetic clinical rows persisted) |
| 13 | Gitignore & Dockerignore PHI protection | `.gitignore`, `.dockerignore` | **Ready** (`data/raw/mimic_iv/`, `data/processed/`, `.env`, `*.csv.gz` excluded) |
| 14 | Host disk capacity verified for real dataset staging | Local `C:\` filesystem | **Verified (`294.64 GB` free)** |
| 15 | Dedicated real-data output paths isolated from Phase 5A–9 synthetic artifacts | Phase 12B `--processed-dir` / `--artifacts-dir` flags | **Planned for Phase 12B** (must keep `data/processed_mimic_iv/` & `ml_artifacts/mimic_iv/` separate) |

---

## 3. Authorized Download & Checksum Staging Protocol (Execute Only After Approval)

When PhysioNet credentialing is approved:

1. Create isolated local staging directories outside Git tracking:
   - `data/raw/mimic_iv/hosp/`
   - `data/raw/mimic_iv/icu/`
   - `data/raw/mimic_iv_note/note/` (optional)
2. Download compressed `.csv.gz` archives via PhysioNet-authenticated `wget` or authorized PhysioNet cloud/AWS client, and verify every archive's `SHA256SUMS.txt` digest before ingestion.
3. Run `--validate-only` / Phase 5B–5D pipeline explicitly with `--source mimic_iv` writing to isolated Phase 12B output paths (never overwriting Phase 5A–9 synthetic baselines without explicit decision).
