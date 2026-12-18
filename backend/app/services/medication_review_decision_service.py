"""Immutable Clinician Medication Decision Service & Policy Enforcement (Phase 17.5 & 17.6)."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import logging

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..models.ehr import Patient
from ..models.medication_intelligence import (
    MedicationCandidateDecision,
    MedicationIntelligenceCandidate,
)
from ..models.user import User, UserRole
from ..schemas.medication_intelligence import (
    MedicationCandidateDecisionRead,
    MedicationDecisionCreate,
    MedicationDecisionHistoryResponse,
)
from .exceptions import ConflictError, DomainValidationError, NotFoundError
from .medication_intelligence_service import (
    NON_PRESCRIBING_MED_DECISION_NOTICE,
    get_unified_candidate_detail,
)
from .model_registry import ModelRegistry

logger = logging.getLogger(__name__)


def submit_clinician_medication_decision(
    db: Session,
    candidate_id: int,
    payload: MedicationDecisionCreate,
    *,
    current_user: User,
    registry: ModelRegistry | None = None,
) -> MedicationCandidateDecisionRead:
    """Persist an immutable clinician decision revision enforcing strict RBAC and safety policy."""
    if current_user.role != UserRole.CLINICIAN.value:
        raise PermissionError(
            "Only authorized Clinician accounts may record medication approval or rejection decisions."
        )

    if payload.subject_id is not None and db.get(Patient, payload.subject_id) is None:
        raise DomainValidationError(
            f"Referenced patient subject_id={payload.subject_id} was not found."
        )

    candidate_view = get_unified_candidate_detail(
        db,
        candidate_id,
        registry=registry,
        patient_context=payload.patient_context,
        patient_reference=payload.patient_reference.strip(),
    )

    justification = payload.clinical_justification.strip()
    if payload.decision_status in ("Approved", "Rejected") and len(justification) < 10:
        raise DomainValidationError(
            f"Decision '{payload.decision_status}' requires a meaningful clinical justification (at least 10 characters)."
        )

    safety = candidate_view.safety_screening
    if payload.decision_status == "Approved":
        if candidate_view.evidence_completeness_status == "insufficient":
            raise DomainValidationError(
                "Approval blocked: candidate lacks verified regulatory or clinical evidence."
            )
        if safety.overall_category == "unresolved":
            raise DomainValidationError(
                "Approval blocked: safety screening is unresolved due to missing clinical/rule coverage. "
                "Resolve missing data or request more information."
            )
        if safety.final_eligibility_decision == "flagged_excluded_severe":
            raise DomainValidationError(
                "Approval blocked by severe deterministic safety exclusion (major/contraindicated DDI or contraindication)."
            )
        if safety.overall_category == "flagged" and not payload.warning_acknowledged:
            raise DomainValidationError(
                "Approval blocked: flagged candidate warnings must be explicitly reviewed and acknowledged."
            )

    patient_ref = payload.patient_reference.strip()
    latest_existing = (
        db.execute(
            select(MedicationCandidateDecision)
            .where(
                MedicationCandidateDecision.candidate_id == candidate_id,
                MedicationCandidateDecision.patient_reference == patient_ref,
            )
            .order_by(MedicationCandidateDecision.revision_number.desc())
        )
        .scalars()
        .first()
    )
    current_rev = int(latest_existing.revision_number) if latest_existing is not None else 0
    if (
        payload.expected_revision_number is not None
        and int(payload.expected_revision_number) != current_rev
    ):
        raise ConflictError(
            f"Concurrent decision update detected (expected revision {payload.expected_revision_number}, "
            f"found {current_rev}). Refresh candidate decision state and retry."
        )

    snapshot = {
        "candidate_id": candidate_view.candidate_id,
        "canonical_key": candidate_view.canonical_key,
        "generic_name": candidate_view.generic_name,
        "candidate_category": candidate_view.candidate_category,
        "in_trained_model_vocab": candidate_view.in_trained_model_vocab,
        "model_ranking_status": candidate_view.model_ranking_status,
        "model_score": candidate_view.model_score,
        "provenance_type": candidate_view.provenance_type,
        "is_synthetic": candidate_view.is_synthetic,
        "regulatory_approvals": [
            {
                "jurisdiction": a.jurisdiction,
                "approval_status": a.approval_status,
                "application_or_doc_ref": a.application_or_doc_ref,
                "approval_date": a.approval_date.isoformat() if a.approval_date else None,
            }
            for a in candidate_view.regulatory_approvals
        ],
        "safety_screening": safety.model_dump(),
    }
    snapshot_bytes = json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode("utf-8")
    snapshot_hash = hashlib.sha256(snapshot_bytes).hexdigest()

    row = MedicationCandidateDecision(
        candidate_id=candidate_id,
        patient_reference=patient_ref,
        subject_id=payload.subject_id,
        assessment_identifier=payload.assessment_identifier,
        clinician_id=current_user.user_id,
        clinician_username=current_user.username,
        clinician_full_name=current_user.full_name,
        clinician_role=current_user.role,
        decision_status=payload.decision_status,
        clinical_justification=justification,
        warning_acknowledged=bool(payload.warning_acknowledged),
        evidence_snapshot_json=snapshot,
        evidence_snapshot_hash=snapshot_hash,
        safety_review_status=safety.overall_category,
        candidate_provenance=candidate_view.provenance_type,
        model_version=candidate_view.model_version or "regulatory_evidence_only",
        supersedes_decision_id=(latest_existing.decision_id if latest_existing else None),
        revision_number=current_rev + 1,
    )
    db.add(row)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(
            "Concurrent clinician decision revision conflict; please refresh and retry."
        ) from exc
    db.refresh(row)

    logger.info(
        "Clinician medication decision recorded decision_id=%s candidate_id=%s clinician_id=%s status=%s rev=%s",
        row.decision_id,
        row.candidate_id,
        row.clinician_id,
        row.decision_status,
        row.revision_number,
    )

    return MedicationCandidateDecisionRead(
        decision_id=row.decision_id,
        candidate_id=row.candidate_id,
        candidate_generic_name=candidate_view.generic_name,
        patient_reference=row.patient_reference,
        subject_id=row.subject_id,
        assessment_identifier=row.assessment_identifier,
        clinician_id=row.clinician_id,
        clinician_username=row.clinician_username,
        clinician_full_name=row.clinician_full_name,
        clinician_role=row.clinician_role,
        decision_status=row.decision_status,  # type: ignore[arg-type]
        clinical_justification=row.clinical_justification,
        warning_acknowledged=bool(row.warning_acknowledged),
        evidence_snapshot_json=dict(row.evidence_snapshot_json or {}),
        evidence_snapshot_hash=row.evidence_snapshot_hash,
        safety_review_status=row.safety_review_status,
        candidate_provenance=row.candidate_provenance,
        model_version=row.model_version,
        supersedes_decision_id=row.supersedes_decision_id,
        revision_number=int(row.revision_number),
        non_prescribing_notice=NON_PRESCRIBING_MED_DECISION_NOTICE,
        created_at_utc=row.created_at_utc,
        updated_at_utc=row.updated_at_utc,
    )


def list_medication_decision_history(
    db: Session,
    *,
    patient_reference: str | None = None,
    clinician_id: int | None = None,
    decision_status: str | None = None,
    candidate_id: int | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    limit: int = 50,
    offset: int = 0,
) -> MedicationDecisionHistoryResponse:
    """Return immutable clinician medication decision history filtered safely."""
    filters = []
    if patient_reference:
        filters.append(MedicationCandidateDecision.patient_reference == patient_reference.strip())
    if clinician_id is not None:
        filters.append(MedicationCandidateDecision.clinician_id == clinician_id)
    if decision_status:
        filters.append(MedicationCandidateDecision.decision_status == decision_status.strip())
    if candidate_id is not None:
        filters.append(MedicationCandidateDecision.candidate_id == candidate_id)
    if date_from is not None:
        filters.append(MedicationCandidateDecision.created_at_utc >= date_from)
    if date_to is not None:
        filters.append(MedicationCandidateDecision.created_at_utc <= date_to)

    count_stmt = select(func.count()).select_from(MedicationCandidateDecision)
    stmt = select(MedicationCandidateDecision, MedicationIntelligenceCandidate.generic_name).join(
        MedicationIntelligenceCandidate,
        MedicationCandidateDecision.candidate_id == MedicationIntelligenceCandidate.candidate_id,
    )
    if filters:
        count_stmt = count_stmt.where(*filters)
        stmt = stmt.where(*filters)

    total = int(db.execute(count_stmt).scalar_one())
    rows = db.execute(
        stmt.order_by(
            MedicationCandidateDecision.created_at_utc.desc(),
            MedicationCandidateDecision.decision_id.desc(),
        )
        .limit(limit)
        .offset(offset)
    ).all()

    items = [
        MedicationCandidateDecisionRead(
            decision_id=row.decision_id,
            candidate_id=row.candidate_id,
            candidate_generic_name=generic_name,
            patient_reference=row.patient_reference,
            subject_id=row.subject_id,
            assessment_identifier=row.assessment_identifier,
            clinician_id=row.clinician_id,
            clinician_username=row.clinician_username,
            clinician_full_name=row.clinician_full_name,
            clinician_role=row.clinician_role,
            decision_status=row.decision_status,  # type: ignore[arg-type]
            clinical_justification=row.clinical_justification,
            warning_acknowledged=bool(row.warning_acknowledged),
            evidence_snapshot_json=dict(row.evidence_snapshot_json or {}),
            evidence_snapshot_hash=row.evidence_snapshot_hash,
            safety_review_status=row.safety_review_status,
            candidate_provenance=row.candidate_provenance,
            model_version=row.model_version,
            supersedes_decision_id=row.supersedes_decision_id,
            revision_number=int(row.revision_number),
            non_prescribing_notice=NON_PRESCRIBING_MED_DECISION_NOTICE,
            created_at_utc=row.created_at_utc,
            updated_at_utc=row.updated_at_utc,
        )
        for row, generic_name in rows
    ]
    return MedicationDecisionHistoryResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )
