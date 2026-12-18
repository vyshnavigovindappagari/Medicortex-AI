# MediCortex AI — About Us Design Alternatives Report

**Official Project Title:** MediCortex AI: An Intelligent Clinical Decision Support and Personalized Healthcare Recommendation Platform
**Project Root:** `C:\Projects\Medicortex-AI`
**Preview Showcase Route:** `/about-designs`
**Decision Status:** Pending supervisor review (`C.V. Lakshmi Narayana`); **no design selected or finalized**, and `/about` (`frontend/src/pages/AboutUsPage.jsx`) remains **unchanged**.

---

## 1. UI Framework Selection & Dependencies

- **Selected UI Architecture:** Existing **React 19.3.1 + Vite 8.4.0 + Tailwind CSS v4.3.5 + Lucide React 1.89.0** component architecture (shadcn-style semantic utility components tailored to MediCortex AI's existing `#172554` / `#4f46e5` / teal design tokens from `Layout.jsx` and `DashboardPage.jsx`).
- **Rationale:** Matches React 19 and Tailwind CSS v4 cleanly with zero CSS-reset collisions, avoids mixing external styling runtimes (e.g., MUI Emotion or Ant Design CSS-in-JS bloat), keeps bundle size minimal, and ensures Design 1 and Design 2 feel like native, cohesive extensions of MediCortex AI.
- **Additional Dependencies Installed:** **None** (`0` packages added).

---

## 2. Three Design Alternatives Overview

All three designs render identically verified project metadata from `frontend/src/data/aboutProjectData.js`.

### Design 1 — Premium Clinical Research Institute (`frontend/src/components/aboutDesigns/AboutDesignClinicalInstitute.jsx`) `[NEW]`
- **Visual Direction:** Deep navy (`#0f172a` / `#172554`), clinical teal (`#0f766e`), clean white, and subtle indigo (`#4f46e5`) accents with serif editorial headings (`font-serif`) evoking an academic clinical AI research institute.
- **Layout Highlights:**
  1. Full-bleed deep navy-teal gradient Hero with architectural grid pattern overlay, **Academic Research Prototype** indicator, official title, and an embedded **Research Architecture Pillars** summary card.
  2. Editorial Project Overview (`About MediCortex AI`) paired with hairline-divided clinical capabilities rather than repetitive card grids.
  3. Top-bordered **Research Objectives** manifesto strip (`OBJECTIVE 01`–`06`).
  4. Visually structured **Technologies & AI Models** architecture grouping Frontend, Backend, Database, **AI and Machine Learning** (`LightGBM`, `Bio_ClinicalBERT`, `Multi-Layer Perceptron (MLP)`, `GraphSAGE`, `Bayesian Personalized Ranking (BPR)`), and **Explainable AI** (`SHAP`, `Integrated Gradients`, `GNNExplainer`).
  5. Prominent two-column Academic Supervisor panel (`C.V. Lakshmi Narayana`, `Associate Professor`, `Artificial Intelligence and Machine Learning (AI & ML)`).
  6. Equally balanced 4-column Team grid (`Vyshnavi Govindappa Gari`, `Sai Kalyan Paramathmuni`, `Prashanthi Chinta`, `Srinivasa Harsha Vardhan Barigela`, roll numbers, `Branch: CSE (AI)`).
  7. Refined Institutional section (`Annamacharya Institute of Technology and Sciences`), Research Prototype Disclaimer (`Medication Candidates (For Clinician Review)`), and deep navy 3-column footer.

### Design 2 — Next-Generation AI Product Experience (`frontend/src/components/aboutDesigns/AboutDesignProductExperience.jsx`) `[NEW]`
- **Visual Direction:** Clean white and soft blue-grey (`#f8fafc` / `#f1f5f9`) product canvas with deep navy typography (`#0f172a`) and refined teal-cyan-violet (`from-teal-500 via-cyan-500 to-violet-600`) accent gradients.
- **Layout Highlights:**
  1. Asymmetric split-screen Hero pairing modern product typography with a custom layered **Clinical Intelligence Loop** visual connecting **Clinical Risk Assessment** -> **Explainable AI Layer** -> **Medication Candidates (For Clinician Review)**.
  2. Connected capability storytelling panels (`CAPABILITY 01`–`06`) with top gradient rules and subtle lift interactions, followed by numbered Research Objectives.
  3. Connected-node technical architecture showcase linking Client & UI -> API & Storage -> Explainable AI alongside highlighted ML models.
  4. Dedicated **Academic Leadership** Supervisor banner separated above 4 gradient-ringed Team cards.
  5. Clean Institutional banner, Research Prototype Disclaimer, and modern dark (`#0f172a`) multi-column footer.

### Design 3 — Premium AI Innovation (`frontend/src/components/aboutDesigns/AboutDesignPremiumInnovation.jsx`) `[RETAINED]`
- Preserved **unchanged** from the prior approval.

---

## 3. Files Created, Deleted, and Modified

- **Deleted:**
  - `frontend/src/components/aboutDesigns/AboutDesignClinicalEditorial.jsx`
  - `frontend/src/components/aboutDesigns/AboutDesignFuturisticClinical.jsx`
- **Created:**
  - `frontend/src/components/aboutDesigns/AboutDesignClinicalInstitute.jsx`
  - `frontend/src/components/aboutDesigns/AboutDesignProductExperience.jsx`
- **Retained Unchanged:**
  - `frontend/src/components/aboutDesigns/AboutDesignPremiumInnovation.jsx`
  - `frontend/src/pages/AboutUsPage.jsx` (`/about`)
- **Modified:**
  - `frontend/src/pages/AboutDesignsPreviewPage.jsx` (`/about-designs` showcase selector updated to **Design 1 — Premium Clinical Research Institute (NEW)**, **Design 2 — Next-Generation AI Product Experience (NEW)**, and **Design 3 — Premium AI Innovation (RETAINED)**)
  - `frontend/src/__tests__/AboutDesignsPreview.test.jsx` (verifies switching across all 3 designs, exact stack/team/supervisor/institution/safety wording, mandatory footer, and zero console errors)
  - `docs/about_us_design_alternatives_report.md` (this report)

---

## 4. Verification Results

| Check | Command / Source | Result | Details |
|---|---|---|---|
| Frontend Unit & Integration Tests | `npm --prefix frontend test` | **PASS** | `Test Files 13 passed (13)`, `Tests 37 passed (37)` in `21.90s` (`AboutDesignsPreview.test.jsx` and unchanged `AboutUsPage.test.jsx` both pass) |
| Frontend Lint | `npm --prefix frontend run lint` (`oxlint`) | **PASS** | `0 errors`, `10 warnings` across `56` files (`0` issues in created/modified files) |
| Production Build | `npm --prefix frontend run build` | **PASS** | `vite build` clean (`2916` modules transformed, built in `2.47s`) |
| Live Local Vite Preview | `http://localhost:5173/about-designs` & `/src/pages/AboutDesignsPreviewPage.jsx` | **PASS** | HTTP `200`; all 3 updated preview labels verified in served module |
| Project Protection & Checksums | `baseline_inventory.json` | **PASS** | `BASELINE=141/141`, `ENV_MATCH=True`; backend APIs, PostgreSQL, RBAC, `.env`, datasets, checkpoints, and `/about` untouched |
| Browser Screenshot Capture | Chrome DevTools MCP (`http://localhost:5173/about-designs`) | **NOT RUN (BLOCKED IN ENVIRONMENT)** | Chrome DevTools remote debugging (`DevToolsActivePort` at `C:\Users\Vyshnavi Royal\AppData\Local\Google\Chrome\User Data\DevToolsActivePort`) was unavailable in earlier session attempts; open `http://localhost:5173/about-designs` locally after login to inspect & screenshot for Supervisor **C.V. Lakshmi Narayana** |

---

## 5. Next Step

Showcase remains in preview mode at `/about-designs` without selecting or finalizing any design. Once Supervisor **C.V. Lakshmi Narayana** selects a design, it will be applied to `/about`.
