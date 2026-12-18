"""PostgreSQL integration tests for Clinician Review persistence, retrieval, update, and RBAC."""

from __future__ import annotations

from collections.abc import Generator

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import Session

from backend.app.core.database import engine, get_db
from backend.app.core.rate_limit import rate_limiter
from backend.app.core.security import create_access_token, hash_password
from backend.app.main import app
from backend.app.models.user import User, UserRole


@pytest.fixture()
def review_db_session() -> Generator[Session, None, None]:
    """Isolated savepoint transaction rolling back all review test writes cleanly."""
    connection = engine.connect()
    outer_tx = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    def _override_get_db() -> Generator[Session, None, None]:
        yield session

    app.dependency_overrides[get_db] = _override_get_db
    try:
        yield session
    finally:
        app.dependency_overrides.clear()
        rate_limiter.reset()
        session.close()
        outer_tx.rollback()
        connection.close()


def _create_user_with_headers(
    session: Session,
    *,
    username: str,
    full_name: str,
    role: UserRole,
) -> tuple[User, dict[str, str]]:
    user = User(
        username=username,
        email=f"{username}@medicortex.test",
        full_name=full_name,
        hashed_password=hash_password("ClinReviewPass!123"),
        role=role.value,
        is_active=True,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    tok = create_access_token(subject=user.user_id, role=user.role)
    return user, {"Authorization": f"Bearer {tok}"}


def test_clinician_review_create_retrieve_update_and_rbac(review_db_session: Session) -> None:
    """Verify PostgreSQL persistence, audit attribution, updates, and Researcher RBAC enforcement."""
    clinician, clin_headers = _create_user_with_headers(
        review_db_session,
        username="clin_reviewer_1",
        full_name="Dr. Priya Clinician",
        role=UserRole.CLINICIAN,
    )
    _, researcher_headers = _create_user_with_headers(
        review_db_session,
        username="res_reader_1",
        full_name="Sam Researcher",
        role=UserRole.RESEARCHER,
    )

    client = TestClient(app)

    create_payload = {
        "patient_identifier": "session-patient-101",
        "assessment_identifier": "cdss-assess-9001",
        "risk_review_status": "Reviewed",
        "medication_reviews": [
            {
                "candidate_ingredient_id": 4,
                "candidate_ingredient_name": "synth_lisinopril",
                "candidate_rank": 1,
                "decision": "Accepted for Further Consideration",
                "reason_comment": "Renal function stable; candidate for team discussion.",
            },
            {
                "candidate_ingredient_id": 2,
                "candidate_ingredient_name": "synth_aspirin",
                "candidate_rank": 2,
                "decision": "Rejected",
                "reason_comment": "Flagged bleeding interaction with warfarin.",
            },
        ],
        "clinical_review_notes": "Reviewed mortality and readmission summaries alongside safety screening.",
        "review_status": "Completed",
        "is_synthetic_context": True,
    }

    # 1. Researcher must NOT be allowed to create reviews (403 Forbidden)
    forbid_resp = client.post(
        "/api/v1/decision-support/reviews",
        json=create_payload,
        headers=researcher_headers,
    )
    assert forbid_resp.status_code == 403

    # 2. Clinician saves review
    create_resp = client.post(
        "/api/v1/decision-support/reviews",
        json=create_payload,
        headers=clin_headers,
    )
    assert create_resp.status_code == 201, create_resp.text
    saved = create_resp.json()
    assert saved["clinician_user_id"] == clinician.user_id
    assert saved["clinician_username"] == "clin_reviewer_1"
    assert saved["clinician_full_name"] == "Dr. Priya Clinician"
    assert saved["clinician_role"] == "clinician"
    assert saved["patient_identifier"] == "session-patient-101"
    assert saved["assessment_identifier"] == "cdss-assess-9001"
    assert saved["risk_review_status"] == "Reviewed"
    assert len(saved["medication_reviews"]) == 2
    assert "never an automatic prescription" in saved["non_prescribing_notice"].lower()

    # 3. Duplicate create for same patient + assessment returns 409 Conflict
    dup_resp = client.post(
        "/api/v1/decision-support/reviews",
        json=create_payload,
        headers=clin_headers,
    )
    assert dup_resp.status_code == 409

    # 4. Authenticated Researcher CAN read the saved review by assessment ID
    get_resp = client.get(
        "/api/v1/decision-support/reviews/by-assessment/cdss-assess-9001",
        params={"patient_identifier": "session-patient-101"},
        headers=researcher_headers,
    )
    assert get_resp.status_code == 200
    retrieved = get_resp.json()
    assert retrieved["review_id"] == saved["review_id"]
    assert retrieved["clinical_review_notes"] == create_payload["clinical_review_notes"]

    # 5. Clinician updates review
    update_resp = client.patch(
        f"/api/v1/decision-support/reviews/{saved['review_id']}",
        json={
            "risk_review_status": "Requires Further Assessment",
            "clinical_review_notes": "Updated after repeat creatinine check.",
            "review_status": "Requires Further Assessment",
        },
        headers=clin_headers,
    )
    assert update_resp.status_code == 200
    updated = update_resp.json()
    assert updated["risk_review_status"] == "Requires Further Assessment"
    assert updated["clinical_review_notes"] == "Updated after repeat creatinine check."

    # 6. List endpoint returns matching review
    list_resp = client.get(
        "/api/v1/decision-support/reviews",
        params={"patient_identifier": "session-patient-101"},
        headers=clin_headers,
    )
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1
