# MediCortex AI — Local Professor Demonstration Guide

> **Research & Synthetic Data Disclaimer:**
> MediCortex AI is an academic clinical decision support prototype. Trained checkpoints, evaluation reports, and safety reference CSV fixtures represent **synthetic development data (`is_synthetic=True`)**. Real MIMIC-IV patient data access is pending PhysioNet credentialing. The system provides decision support for **clinician review only** and **never generates autonomous prescriptions or medical diagnoses**.

---

## 1. Local Startup Commands (Windows PowerShell)

### Terminal 1 — Start FastAPI Backend
```powershell
cd C:\Projects\Medicortex-AI
.\.venv312\Scripts\Activate.ps1
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
Verify backend health & Swagger UI:
- Health endpoint: `http://127.0.0.1:8000/api/v1/health`
- API docs: `http://127.0.0.1:8000/docs`

### Terminal 2 — Start React Frontend
```powershell
cd C:\Projects\Medicortex-AI\frontend
npm run dev
```
Open in browser: `http://127.0.0.1:5173`

*(Ensure PostgreSQL 18 is running locally so `/api/v1/health`, `/api/v1/auth/login`, `/api/v1/patients`, and `/api/v1/safety/*` connect cleanly.)*

---

## 2. Login Instructions by Authorized Role

All three roles sign in through the shared login screen (`/login`):
- **Admin:** Initial local admin provisioning uses `python scripts/bootstrap_admin.py` with environment-configured credentials (never hardcode credentials in source files). Unlocks **User Management (`/admin/users`)** to provision or manage Clinician and Researcher accounts, plus clinical & safety administration.
- **Clinician:** Provisioned by an Admin in `/admin/users`. Logs in via `/login` and lands directly on Clinical Assessment / Clinical Workspace with access to Dashboard, Patients, Clinical Assessment, Risk Prediction, Medication Review, AI Insights, Decision Support, Knowledge Assistant, Assessment History, and Model Info.
- **Researcher:** Can self-register via `/register` (public registration enforces `researcher` role only; privilege escalation is blocked on backend) or be provisioned by Admin. Read-only access to dashboards, assessment workflows, history, RAG, and model metadata without EHR mutation privileges.

---

## 3. End-to-End Live Demonstration Script

### Step 1 — Dashboard Overview (`/`)
1. Point out the 4 KPI cards: **Completed Assessments** (with registered patient count + latest UTC/local timestamp), **Latest Mortality Risk**, **Latest 30-Day Readmission**, and **Medication Screening** (`Eligible / Flagged / Unresolved`).
2. Highlight **Assessment Model Readiness** (`Branch A: Mortality`, `Branch A: 30-Day Readmission`, `Branch B: Medication Engine`) and **System & Safety Rules Status** showing exact safety source (`PostgreSQL Safety Rules` or `Synthetic Reference CSV Fixtures`).

### Step 2 — Patient Clinical Assessment (`/assessment`)
1. Walk through the 8 organized clinical sections: **1. Patient Demographics**, **2. Vital Signs**, **3. Laboratory Results**, **4. Diagnosis Information**, **5. Current Medications**, **6. Medication History**, **7. Clinical Notes**, and **8. Assessment Review**.
2. Click **"Load High-Risk Case"** (explicitly labeled synthetic demo preset) to populate realistic pre-index vitals/labs (HR `122 bpm`, SpO2 `90%`, Creatinine `2.3 mg/dL`, INR `4.3`), ICD codes (`4280`, `5859`), active `synth_warfarin` exposure, and `ace_inhibitor` allergy.
3. Demonstrate optional temporal leakage protection by clicking **Validate Clinical Inputs** cleanly.
4. Click **Review & Run Unified CDSS** -> **Confirm & Open Unified CDSS**.

### Step 3 — Clinical Risk Prediction (`/risk`)
1. Click **Run Risk Prediction** (`Both: Mortality + Readmission`).
2. Show the calibrated probabilities (`Calibrated Risk Estimate`), structured vs. clinical-note breakdown (`p_gbm`, `p_text`, `late_fusion_raw_prob`), and the **Multimodal Fusion & Calibration Summary** explaining how LightGBM + Bio_ClinicalBERT signals combine and why raw fusion scores are distinct from post-hoc calibrated estimates.

### Step 4 — Medication Candidate Ranking & Safety Screening (`/medications`)
1. Click **Review Medication Candidates** under the banner **Medication Candidates (For Clinician Review)**.
2. Show the summary cards, the **Candidate Ranking Overview** table, and separated **Eligible**, **Flagged** (e.g., `synth_aspirin` DDI with `synth_warfarin`; `synth_lisinopril` allergy flag), and **Unresolved** sections (with `"No rule triggered"` rather than cryptic codes).
3. Expand **View Recommendation & Safety Rationale** on a candidate to show **"Why was this candidate ranked?"** (`GraphSAGE + BPR` diagnosis-to-medication graph paths + non-probability disclaimer) and the **Safety Explanation** alongside the **Clinician Review Summary** panel.

### Step 5 — Explainable AI (`/xai`) & Unified Decision Support (`/decision-support`)
1. On `/xai`, inspect each tab:
   - **Structured Risk Factors (LightGBM + SHAP):** Bar chart with human-readable feature labels (`Maximum Oxygen Saturation (%)`, `Latest Creatinine Measurement (mg/dL)`), per-feature explanation table, and statistical vs. clinical causation caveat.
   - **Clinical Note Highlights (Bio_ClinicalBERT + Integrated Gradients):** Redacted token attributions + narrative explanation (or clear `"Explanation unavailable"` message when notes are removed).
   - **Medication Ranking Drivers (GraphSAGE + GNNExplainer):** Graph relationship weights, narrative explanation, and explicit `overridden_by_xai: false` safety boundary.
   - **Combined Insights / `/decision-support`:** Patient-Level Unified AI Summary uniting separated risk and medication rationales without mixing them.

### Step 6 — Knowledge Assistant (`/rag`)
1. Submit the prefilled governance question (`"How does MediCortex AI prevent temporal leakage and patient split overlap?"`).
2. Show the clean 6-part response (**1. Direct Answer**, **2. Supporting Evidence & 3. Retrieved Sources**, **4. Source References**, **5. Additional Technical Details**, **6. Evidence Limitations**), then demonstrate safety refusal on an unrelated or prompt-injection query.

### Step 7 — Prediction History (`/history`) & Refresh Persistence
1. Navigate to `/history` and point out chronological anonymized records distinguishing **Recorded** (local time), **Predicted** (UTC), and **Assessment Landmark**, with a single consolidated row for Unified CDSS showing both Mortality and 30-Day Readmission probabilities plus `Eligible / Flagged / Unresolved`.
2. Return to Dashboard (`/`) and refresh the browser to prove live metrics and recent activity persist cleanly from the backend.

---

## 4. Known Limitations to Highlight Transparently
- Trained checkpoints and safety CSV fixtures are **synthetic (`is_synthetic=True`)** and must not be used for real medical decision making.
- Calibrator confidence is marked experimental pending real MIMIC-IV evaluation after PhysioNet approval.
- Live PostgreSQL persistence tests and container builds should be executed outside restricted sandboxes prior to any staging handoff.
