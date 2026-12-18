"""Phase 17 Medication Intelligence API routes (FDA/CDSCO sync, KG & candidate explorer)."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...core.rate_limit import rate_limit
from ...models.user import User
from ...schemas.clinical_support import PatientClinicalInput
from ...schemas.medication_intelligence import (
    MedicationSourceSyncRequest,
    MedicationSourceSyncResponse,
    MedicationSourceSyncStatusRead,
    UnifiedMedicationCandidateRead,
    UnifiedMedicationCandidatesResponse,
)
from ...services import medication_intelligence_service
from ...services.model_registry import ModelRegistry, get_model_registry
from ..deps import require_authenticated, require_clinical_writer

router = APIRouter(
    prefix="/medication-intelligence",
    tags=["Medication Intelligence & Regulatory Evidence (Phase 17)"],
)


@router.get(
    "/candidates",
    response_model=UnifiedMedicationCandidatesResponse,
    summary="List existing Graph-supported and verified newly approved medication candidates",
)
def get_medication_intelligence_candidates(
    patient_reference: str = Query(default="session-patient-1", min_length=1, max_length=128),
    candidate_category: str | None = Query(default=None),
    jurisdiction: str | None = Query(default=None),
    safety_category: str | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
    registry: ModelRegistry = Depends(get_model_registry),
) -> UnifiedMedicationCandidatesResponse:
    """List unified Type A, B, and C candidates without fabricating BPR scores for new medicines."""
    return medication_intelligence_service.list_unified_candidates(
        db,
        registry=registry,
        patient_reference=patient_reference,
        candidate_category=candidate_category,
        jurisdiction=jurisdiction,
        safety_category=safety_category,
    )


@router.post(
    "/candidates/evaluate",
    response_model=UnifiedMedicationCandidatesResponse,
    summary="Evaluate existing and newly approved medication candidates for an active patient profile",
)
def evaluate_medication_intelligence_for_patient(
    patient: PatientClinicalInput,
    patient_reference: str = Query(default="session-patient-1", min_length=1, max_length=128),
    candidate_category: str | None = Query(default=None),
    jurisdiction: str | None = Query(default=None),
    safety_category: str | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
    registry: ModelRegistry = Depends(get_model_registry),
) -> UnifiedMedicationCandidatesResponse:
    """Evaluate unified candidates using the clinician's pre-index patient clinical snapshot."""
    return medication_intelligence_service.list_unified_candidates(
        db,
        registry=registry,
        patient_context=patient,
        patient_reference=patient_reference,
        candidate_category=candidate_category,
        jurisdiction=jurisdiction,
        safety_category=safety_category,
    )


@router.get(
    "/candidates/{candidate_id}",
    response_model=UnifiedMedicationCandidateRead,
    summary="Inspect candidate evidence, regulatory approvals, KG edges, safety, and review state",
)
def get_medication_intelligence_candidate_detail(
    candidate_id: int,
    patient_reference: str = Query(default="session-patient-1", min_length=1, max_length=128),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
    registry: ModelRegistry = Depends(get_model_registry),
) -> UnifiedMedicationCandidateRead:
    """Retrieve complete provenance, regulatory approvals, KG edges, and safety screening."""
    return medication_intelligence_service.get_unified_candidate_detail(
        db,
        candidate_id,
        registry=registry,
        patient_reference=patient_reference,
    )


@router.get(
    "/sources/status",
    response_model=list[MedicationSourceSyncStatusRead],
    summary="Inspect official FDA/CDSCO regulatory source synchronization status",
)
def get_regulatory_sources_status(
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> list[MedicationSourceSyncStatusRead]:
    """Return last sync timestamp, official URLs, and availability status for each source."""
    return medication_intelligence_service.get_sources_status(db)


@router.post(
    "/sources/sync",
    response_model=MedicationSourceSyncResponse,
    summary="Manually synchronize official regulatory medication sources (Admin / Clinician)",
)
def sync_regulatory_sources(
    payload: MedicationSourceSyncRequest = MedicationSourceSyncRequest(),
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
    __: None = Depends(rate_limit("med_intel_sync", max_requests=10, window_seconds=60)),
) -> MedicationSourceSyncResponse:
    """Trigger live sync with official openFDA Drugs@FDA & CDSCO adapters cleanly."""
    return medication_intelligence_service.sync_regulatory_sources(
        db,
        include_fda=payload.include_fda,
        include_cdsco=payload.include_cdsco,
        fda_limit=payload.fda_limit,
    )
