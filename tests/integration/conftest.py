"""Shared PostgreSQL integration-test isolation and baseline snapshot fixtures.

The local development role (``medicortex_user``) does not hold ``CREATEDB``
privileges and the persistent ``medicortex_db`` database may legitimately
contain pre-existing application rows (for example, a registered patient record).
Capturing aggregate table counts at session startup—without reading or
modifying any row contents—lets leakage assertions verify a strict zero-delta
guarantee across the entire integration test suite.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from backend.app.core.database import engine

MONITORED_CLINICAL_TABLES: tuple[str, ...] = (
    "ehr.patients",
    "ehr.admissions",
    "ehr.clinical_measurements",
    "ehr.clinical_notes",
    "ehr.diagnoses",
    "ehr.medications",
    "safety.drug_ingredients",
    "safety.ddi_rules",
    "safety.contraindication_rules",
)


def capture_clinical_table_counts() -> dict[str, int]:
    """Return aggregate row counts for all monitored EHR and safety tables."""
    with engine.connect() as conn:
        return {
            table: int(conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one())
            for table in MONITORED_CLINICAL_TABLES
        }


@pytest.fixture(scope="session", autouse=True)
def baseline_ehr_safety_counts() -> dict[str, int]:
    """Snapshot persistent table counts before any integration test executes."""
    return capture_clinical_table_counts()
