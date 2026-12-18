# MediCortex AI — Integration Test Isolation & Database Leakage Audit Fix Report

**Date:** 2026-12-14
**Scope:** Integration test isolation fix for `tests/integration/test_phase11_e2e_security.py` and `tests/integration/test_phase13_apis.py`
**Status:** **RESOLVED (`19 passed` integration tests, `112 passed` unit tests, `141/141` baseline checksums preserved)**

---

## 1. Root Cause Investigation

Read-only inspection of PostgreSQL connectivity, privileges, and integration test fixtures revealed:

1. **Shared Development Database Binding:** All PostgreSQL integration tests (`test_db_constraints.py`, `test_phase4_apis.py`, `test_phase9_cdss_apis.py`, `test_phase11_e2e_security.py`, `test_phase12d_api_failure_recovery.py`, and `test_phase13_apis.py`) bind to `backend.app.core.database.engine` (`medicortex_db`).
2. **Database Role Privilege Check:**
   - Active database: `medicortex_db`
   - Existing non-template databases: `['medicortex_db', 'postgres']`
   - `CREATEDB` privilege for `current_user`: `False` (`pg_roles.rolcreatedb = False`), meaning the application database role cannot create a separate disposable test database automatically.
3. **Hardcoded Global Zero Assertions vs. Legitimate Persistent Row:**
   - Aggregate baseline row count check (`SELECT COUNT(*)`) before test changes showed:
     - `ehr.patients`: `1`
     - `ehr.admissions`, `ehr.clinical_measurements`, `ehr.clinical_notes`, `ehr.diagnoses`, `ehr.medications`: `0`
     - `safety.drug_ingredients`, `safety.ddi_rules`, `safety.contraindication_rules`: `0`
   - Both `test_phase11_postgresql_tables_have_zero_unintended_synthetic_leakage` (`tests/integration/test_phase11_e2e_security.py`) and `test_risk_provenance_and_anonymized_prediction_history` (`tests/integration/test_phase13_apis.py`) hardcoded `assert count == 0` on `ehr.patients` rather than checking zero net insertion (`delta == 0`).

---

## 2. Implemented Changes

All changes preserve existing `medicortex_db` data, RBAC/JWT/SQLi protections, and transaction/savepoint rollback isolation:

| Action | File | Summary |
|---|---|---|
| Created | `tests/integration/conftest.py` | Added `MONITORED_CLINICAL_TABLES`, `capture_clinical_table_counts()`, and `scope="session", autouse=True` fixture `baseline_ehr_safety_counts()` to snapshot aggregate `COUNT(*)` across all 9 `ehr.*` and `safety.*` tables before any integration test runs. |
| Modified | `tests/integration/test_phase11_e2e_security.py` | Updated `test_phase11_postgresql_tables_have_zero_unintended_synthetic_leakage` to verify zero net persistent row delta (`current_count - baseline_count == 0`) across all 9 monitored tables against `baseline_ehr_safety_counts`. |
| Modified | `tests/integration/test_phase13_apis.py` | Updated `test_risk_provenance_and_anonymized_prediction_history` to record `before_patient_count` before `POST /api/v1/risk/mortality` and assert `after_patient_count == before_patient_count`. |

---

## 3. Existing Database & Protected Asset Preservation

- **Pre-Fix `ehr.*` / `safety.*` Counts:**
  `{'ehr.patients': 1, 'ehr.admissions': 0, 'ehr.clinical_measurements': 0, 'ehr.clinical_notes': 0, 'ehr.diagnoses': 0, 'ehr.medications': 0, 'safety.drug_ingredients': 0, 'safety.ddi_rules': 0, 'safety.contraindication_rules': 0}`
- **Post-Test `ehr.*` / `safety.*` Counts:**
  `{'ehr.patients': 1, 'ehr.admissions': 0, 'ehr.clinical_measurements': 0, 'ehr.clinical_notes': 0, 'ehr.diagnoses': 0, 'ehr.medications': 0, 'safety.drug_ingredients': 0, 'safety.ddi_rules': 0, 'safety.contraindication_rules': 0}`
- **Zero Data Modification:** No `DELETE`, `TRUNCATE`, `DROP`, `RESET`, or schema recreation was executed.
- **Protected Baseline & `.env` Checksums:** Verified against `ml_artifacts/audits/phase_12b_part3/baseline_inventory.json`:
  - `FILES_TOTAL: 141 MATCHED: 141 MISMATCHED: [] ENV_MATCH: True`

---

## 4. Verification Results

1. **Targeted Phase 11 Leakage Check:**
   `.\.venv312\Scripts\pytest.exe tests\integration\test_phase11_e2e_security.py -k test_phase11_postgresql_tables_have_zero_unintended_synthetic_leakage -v`
   - Result: **`1 passed, 2 deselected in 4.99s`** (exit code `0`)
2. **Targeted Phase 13 Prediction History Check:**
   `.\.venv312\Scripts\pytest.exe tests\integration\test_phase13_apis.py -k test_risk_provenance_and_anonymized_prediction_history -v`
   - Result: **`1 passed, 1 deselected in 10.70s`** (exit code `0`)
3. **Full Integration Test Suite:**
   `.\.venv312\Scripts\pytest.exe tests\integration -v`
   - Result: **`19 passed, 8 warnings in 22.64s`** (exit code `0`)
4. **Full Unit Test Suite:**
   `.\.venv312\Scripts\pytest.exe tests\unit -v`
   - Result: **`112 passed, 12 warnings in 93.34s`** (exit code `0`)

---

## 5. Limitation / Environment Note

- Because `medicortex_user` does not hold `CREATEDB` (`rolcreatedb = False`), integration tests continue using SQLAlchemy outer-transaction/savepoint rollback on `medicortex_db` paired with session-start baseline count delta verification (`delta == 0`). If a privileged CI or local test PostgreSQL instance is provisioned later, `TEST_DATABASE_URL` isolation can be layered on without altering these leakage assertions.
