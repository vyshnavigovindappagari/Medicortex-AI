# MediCortex AI — Phase 18C Regulatory Source Link Fix Report

**Project Root:** `C:\Projects\Medicortex-AI`
**Scope:** End-to-end remediation of FDA and CDSCO official external links across adapters, database persistence, FastAPI schemas/services, React components, and security validation.

---

## 1. Root Cause Analysis

Tracing `Adapter -> PostgreSQL -> FastAPI Schema -> API Client -> React UI -> Browser` uncovered five root causes behind non-working or misleading regulatory links:

1. **Raw JSON API Endpoints Stored as User-Facing Source URLs:**
   `safety.medication_evidence_sources` stored `https://api.fda.gov/drug/drugsfda.json` (`fda_drugsfda`) and `https://api.fda.gov/drug/label.json` (`fda_label`) in `official_url`. Clicking those links navigated users to bare openFDA API endpoints (returning raw JSON error payloads or TLS timeouts without query params) instead of human-readable FDA web pages or documentation.
2. **Broken Legacy CDSCO Path (`HTTP 404`):**
   `CDSCO_OFFICIAL_URL` pointed to `https://cdsco.gov.in/opencms/opencms/en/Approval_new/Approval_new_Drug/`, which returned HTTP `404` (`CDSCO portal returned HTTP 404; structured API feed unavailable.`).
3. **`ensure_default_sources()` Never Refreshed Existing Source URLs:**
   `backend/app/services/medication_intelligence_service.py::ensure_default_sources()` only inserted missing `source_key` rows and never updated stale `official_url` values in PostgreSQL, leaving old URLs active across restarts.
4. **Zero URL Domain/Scheme Validation & Incomplete React Link Semantics:**
   Neither backend serializers nor `MedicationIntelligencePage.jsx` validated external URLs against an HTTPS official-domain allowlist, allowing `javascript:`, `data:`, or arbitrary domains to render verbatim. Moreover, candidate rows in the Explorer table did not expose clickable `"Open Official Source"` links directly, `fda_label` was not visibly distinguished as `Label Evidence Only`, and unavailable CDSCO status rendered raw `"unavailable"` text instead of `"Source Unavailable"`.
5. **Fallback Link Confabulation Risk When Application Digits Missing:**
   `FdaDrugsAtFdaAdapter` previously fell back to `self.official_url` when an application number lacked digits, instead of marking a missing record-specific link explicitly unavailable.

---

## 2. Modified & Created Files

### Created
- [url_validation.py](file:///C:/Projects/Medicortex-AI/ml/medication_intelligence/url_validation.py) — Python HTTPS + official-domain URL validator (`validate_official_source_url`, `is_valid_official_source_url`, `APPROVED_OFFICIAL_DOMAINS`).
- [urlValidation.js](file:///C:/Projects/Medicortex-AI/frontend/src/utils/urlValidation.js) — Frontend URL validator mirroring the exact HTTPS + allowlist rules.
- [OfficialSourceLink.jsx](file:///C:/Projects/Medicortex-AI/frontend/src/components/OfficialSourceLink.jsx) — Reusable external link component (`target="_blank"`, `rel="noopener noreferrer"`, `onClick={e => e.stopPropagation()}`, disabled/unavailable badge when invalid/missing).
- [test_phase18c_source_links.py](file:///C:/Projects/Medicortex-AI/tests/unit/test_phase18c_source_links.py) — Backend unit tests for URL validation, mocked FDA/CDSCO adapters, legacy DB URL upgrades, and untrusted DB link sanitization.
- [OfficialSourceLinks.test.jsx](file:///C:/Projects/Medicortex-AI/frontend/src/__tests__/OfficialSourceLinks.test.jsx) — Frontend unit/integration tests for allowlist enforcement, XSS/malformed URL rejection, parent-click `stopPropagation`, unavailable states, `Label Evidence Only`, CDSCO `Source Unavailable`, and record-specific links.

### Modified
- [__init__.py](file:///C:/Projects/Medicortex-AI/ml/medication_intelligence/__init__.py) — Exported verified URL constants and validator helpers.
- [adapters.py](file:///C:/Projects/Medicortex-AI/ml/medication_intelligence/adapters.py) — Separated machine `api_endpoint_url` (`api.fda.gov`) from web `official_url` (`FDA_DRUGSFDA_ABOUT_URL`), added `FDA_DRUGSFDA_DOCS_URL` and `FDA_LABEL_DOCS_URL`, updated `CDSCO_OFFICIAL_URL`, validated record-specific links without fabricating missing URLs.
- [graph_extension.py](file:///C:/Projects/Medicortex-AI/ml/medication_intelligence/graph_extension.py) — Validated `evidence_url` via `validate_official_source_url`.
- [medication_intelligence.py](file:///C:/Projects/Medicortex-AI/backend/app/schemas/medication_intelligence.py) — Added `documentation_url`, nullable validated `official_url` / `official_source_url`, `link_scope` (`"record_specific" | "general_listing" | "unavailable"`), and `source_display_name`.
- [medication_intelligence_service.py](file:///C:/Projects/Medicortex-AI/backend/app/services/medication_intelligence_service.py) — Updated `_DEFAULT_SOURCES` and `ensure_default_sources()` to safely refresh stale `official_url` metadata in place while preserving sync counts/timestamps, and sanitized all serialized URLs on source cards, approvals, and KG edges.
- [MedicationIntelligencePage.jsx](file:///C:/Projects/Medicortex-AI/frontend/src/pages/MedicationIntelligencePage.jsx) — Integrated `OfficialSourceLink` across Source Cards, Explorer Table, Evidence Modal Approvals, and KG Edge pills; displays `"Source Unavailable"` and `"Label Evidence Only — does not establish FDA approval"`.
- [MedicationIntelligence.test.jsx](file:///C:/Projects/Medicortex-AI/frontend/src/__tests__/MedicationIntelligence.test.jsx) — Updated `SAMPLE_SOURCES` fixtures to match verified Phase 18C endpoints.

---

## 3. Official URLs Used

| Source / Usage | Official Destination URL | Verified Scope |
|---|---|---|
| **FDA Drugs@FDA Overview** | `https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda` | Official FDA overview page (`HTTP 200`, HTML) |
| **FDA Drugs@FDA API Docs** | `https://open.fda.gov/apis/drug/drugsfda/` | Official openFDA documentation link (`documentation_url`) |
| **FDA Drug Labeling Docs** | `https://open.fda.gov/apis/drug/label/` | `fda_label` documentation (clearly tagged `Label Evidence Only`) |
| **FDA Record-Specific Approval** | `https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=<digits>` | Record-specific Drugs@FDA application page when `ApplNo` digits exist |
| **CDSCO Approved New Drugs** | `https://cdsco.gov.in/opencms/opencms/en/Approval_new/Approved-New-Drugs/` | Official CDSCO Approved New Drugs listing (labelled general listing / `Source Unavailable` when unreachable or non-JSON) |

---

## 4. Link Validation & Security Implementation

Both Python (`ml/medication_intelligence/url_validation.py`) and React (`frontend/src/utils/urlValidation.js`) enforce an identical strict allowlist:
- **Protocol:** `https:` only (rejects `http:`, `javascript:`, `data:`, relative URLs, whitespace, embedded credentials `user:pass@`).
- **Approved Hosts (`APPROVED_OFFICIAL_DOMAINS`):** `fda.gov`, `www.fda.gov`, `open.fda.gov`, `accessdata.fda.gov`, `www.accessdata.fda.gov`, `cdsco.gov.in`, `www.cdsco.gov.in`.
- Untrusted hosts (including `api.fda.gov`, `evil.example.org`, `fda.gov.evil.com`) and malformed strings are stripped (`None` in FastAPI schemas) and rendered in React via `<OfficialSourceLink />` as a non-clickable `Official Source Link Unavailable` (`aria-disabled="true"`) badge rather than an `<a>` tag.

---

## 5. Automated Test & Build Results

Executed after final Phase 18C edits:

| Check | Command | Result |
|---|---|---|
| **Python Unit Suite** | `.\.venv312\Scripts\pytest.exe tests/unit -q` | **`118 passed, 12 warnings`** (`94.84s`) |
| **PostgreSQL Integration Suite** | `.\.venv312\Scripts\pytest.exe tests/integration -v` | **`22 passed, 8 warnings`** (`23.95s`) |
| **Frontend Vitest Suite** | `npm --prefix frontend test` | **`10 test files passed, 33 tests passed`** (`13.23s`) |
| **Frontend Static Lint** | `npm --prefix frontend run lint` | **`0 errors`**, `9` warnings (`oxlint`) |
| **Frontend Production Build** | `npm --prefix frontend run build` | Passed (`vite build` succeeded in `1.04s`) |
| **Python Dependencies** | `.\.venv312\Scripts\python.exe -m pip check` | `No broken requirements found.` (`exit 0`) |

---

## 6. Manual & Live Browser Verification Evidence

- **Live Backend & PostgreSQL State Verified (`http://127.0.0.1:8000` & `http://localhost:5173/`):**
  - Both local servers responded HTTP `200` on `/api/v1/health` and `/`.
  - `/openapi.json` confirmed live auto-reload of `MedicationSourceSyncStatusRead` including `documentation_url`.
  - PostgreSQL `safety.medication_evidence_sources` confirmed clean in-place URL update while preserving `sync_status`, `8` approval rows (`safety.medication_regulatory_approvals`), `4` clinician decisions (`ehr.medication_candidate_decisions`), and `1` patient (`ehr.patients`):
    - `fda_drugsfda` -> `https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda` (`synced`)
    - `fda_label` -> `https://open.fda.gov/apis/drug/label/` (`synced`)
    - `cdsco_approvals` -> `https://cdsco.gov.in/opencms/opencms/en/Approval_new/Approved-New-Drugs/` (`unavailable`)
- **Live Chrome Browser Click Verification (`BLOCKED / PENDING`):**
  - Invoked the `browser` subagent (`641ae852-4b17-43ae-98d9-14f9dde8c638`) to open `http://localhost:5173/medication-intelligence` and click the live links.
  - Chrome DevTools MCP failed to attach because Chrome remote debugging was not active (`ENOENT` on `C:\Users\Vyshnavi Royal\AppData\Local\Google\Chrome\User Data\DevToolsActivePort`).
  - Therefore, interactive real-Chrome clicking on `http://localhost:5173/medication-intelligence` was **NOT COMPLETED** in automation and must not be claimed as manually clicked until Chrome remote debugging (`chrome://inspect/#remote-debugging`) is enabled or manually clicked in the local browser.

---

## 7. Baseline Integrity

- **Protected 141-File Baseline (`baseline_inventory.json`):** **`141/141` verified** (`MISMATCHES=[]`).
- **Root `.env` Integrity:** **`ENV_MATCH=True`**.
- **PostgreSQL Existing Records Preserved:** `ehr.patients = 1`, `safety.medication_regulatory_approvals = 8`, `ehr.medication_candidate_decisions = 4` (zero resets or deletions).

---

## 8. Remaining Limitations

1. **Interactive Chrome Click Verification Pending:** Blocked by missing `DevToolsActivePort` (`chrome://inspect/#remote-debugging` not enabled).
2. **External Reachability of `cdsco.gov.in` & `open.fda.gov` from Current Host Network:** Earlier `httpx` probes observed `https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda` returning `HTTP 200`, while `open.fda.gov`, `accessdata.fda.gov`, and `cdsco.gov.in` timed out or failed DNS/TLS handshake from Python `httpx` in this network environment. Local links now use exact verified official URLs and render `Source Unavailable` transparently when CDSCO sync fails.
3. **Phase 18B Items Separate:** Reclassifying previously approved NDA years (e.g., 1978/2000/2016) out of `newly_approved_evidence_supported` and closing legacy `/decision-support/reviews` authorization/immutability gaps remain documented in the Phase 18B inspection report awaiting separate implementation approval.
