"""SQLAlchemy 2.x ORM models for Phase 17 Medication Intelligence, KG Extension & Decision Audit."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..core.database import Base, EHR_SCHEMA, SAFETY_SCHEMA


class MedicationEvidenceSource(Base):
    """Registered external/internal regulatory or clinical evidence source and sync state."""

    __tablename__ = "medication_evidence_sources"
    __table_args__ = (
        CheckConstraint(
            "jurisdiction IN ('FDA', 'CDSCO', 'CLINICAL_REFERENCE')",
            name="valid_source_jurisdiction",
        ),
        CheckConstraint(
            "sync_status IN ('synced', 'unavailable', 'stale', 'never_synced')",
            name="valid_sync_status",
        ),
        {"schema": SAFETY_SCHEMA},
    )

    source_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_key: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    source_name: Mapped[str] = mapped_column(String(255), nullable=False)
    jurisdiction: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    official_url: Mapped[str] = mapped_column(String(512), nullable=False)
    license_or_access_note: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    sync_status: Mapped[str] = mapped_column(
        String(32), nullable=False, server_default=text("'never_synced'")
    )
    last_attempt_at_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_successful_sync_at_utc: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    records_synced_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class MedicationIntelligenceCandidate(Base):
    """Unified medicine intelligence record separating Graph-ranked vs regulatory-evidence candidates."""

    __tablename__ = "medication_intelligence_candidates"
    __table_args__ = (
        CheckConstraint(
            "candidate_category IN ('existing_model_supported', 'newly_approved_evidence_supported', 'insufficient_evidence')",
            name="valid_candidate_category",
        ),
        CheckConstraint(
            "model_ranking_status IN ('supported', 'unavailable_out_of_vocab')",
            name="valid_model_ranking_status",
        ),
        CheckConstraint(
            "evidence_completeness_status IN ('complete', 'partial', 'insufficient')",
            name="valid_evidence_completeness",
        ),
        {"schema": SAFETY_SCHEMA},
    )

    candidate_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    canonical_key: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    ingredient_id: Mapped[int | None] = mapped_column(
        ForeignKey(f"{SAFETY_SCHEMA}.drug_ingredients.ingredient_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    generic_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    brand_names_json: Mapped[list[str]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    active_ingredient: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    drug_class: Mapped[str | None] = mapped_column(String(255), nullable=True)
    dosage_forms_json: Mapped[list[str]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    routes_json: Mapped[list[str]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    approved_indications_json: Mapped[list[str]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    approved_icd_prefixes_json: Mapped[list[str]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    contraindications_summary: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''")
    )
    interactions_summary: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''")
    )
    candidate_category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    in_trained_model_vocab: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    model_ranking_status: Mapped[str] = mapped_column(
        String(64), nullable=False, server_default=text("'unavailable_out_of_vocab'")
    )
    provenance_type: Mapped[str] = mapped_column(String(64), nullable=False)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    evidence_completeness_status: Mapped[str] = mapped_column(
        String(32), nullable=False, server_default=text("'partial'")
    )
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    regulatory_approvals: Mapped[list["MedicationRegulatoryApproval"]] = relationship(
        "MedicationRegulatoryApproval",
        back_populates="candidate",
        cascade="all, delete-orphan",
    )
    kg_edges: Mapped[list["MedicationKgEdge"]] = relationship(
        "MedicationKgEdge",
        back_populates="candidate",
        cascade="all, delete-orphan",
    )


class MedicationRegulatoryApproval(Base):
    """Jurisdiction-separated regulatory approval records (FDA vs CDSCO) with URL & provenance."""

    __tablename__ = "medication_regulatory_approvals"
    __table_args__ = (
        CheckConstraint(
            "jurisdiction IN ('FDA', 'CDSCO')",
            name="valid_approval_jurisdiction",
        ),
        CheckConstraint(
            "approval_status IN ('newly_approved', 'previously_approved', 'unknown')",
            name="valid_approval_status",
        ),
        CheckConstraint(
            "verification_status IN ('verified_official', 'unverified', 'unavailable')",
            name="valid_verification_status",
        ),
        UniqueConstraint(
            "candidate_id",
            "jurisdiction",
            "application_or_doc_ref",
            name="uq_reg_approval_cand_juris_doc",
        ),
        {"schema": SAFETY_SCHEMA},
    )

    approval_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey(
            f"{SAFETY_SCHEMA}.medication_intelligence_candidates.candidate_id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )
    source_id: Mapped[int] = mapped_column(
        ForeignKey(f"{SAFETY_SCHEMA}.medication_evidence_sources.source_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    jurisdiction: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    approval_status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    verification_status: Mapped[str] = mapped_column(String(32), nullable=False)
    approval_date: Mapped[date | None] = mapped_column(Date, nullable=True, index=True)
    application_or_doc_ref: Mapped[str] = mapped_column(String(128), nullable=False)
    official_source_url: Mapped[str] = mapped_column(String(512), nullable=False)
    document_reference: Mapped[str] = mapped_column(String(255), nullable=False)
    evidence_excerpt: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    retrieved_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    candidate: Mapped["MedicationIntelligenceCandidate"] = relationship(
        "MedicationIntelligenceCandidate", back_populates="regulatory_approvals"
    )
    source: Mapped["MedicationEvidenceSource"] = relationship("MedicationEvidenceSource")


class MedicationKgEdge(Base):
    """Provenance-tracked Medication Knowledge Graph extension edges (never modifying frozen ML vocab)."""

    __tablename__ = "medication_kg_edges"
    __table_args__ = (
        CheckConstraint(
            "relation_type IN ('medication_active_ingredient', 'medication_approved_indication', "
            "'medication_drug_class', 'medication_drug_interaction', 'medication_contraindication', "
            "'medication_regulatory_approval', 'medication_evidence_source')",
            name="valid_kg_relation_type",
        ),
        UniqueConstraint(
            "candidate_id",
            "relation_type",
            "target_node_key",
            "provenance_source",
            name="uq_med_kg_edge_cand_rel_target_prov",
        ),
        Index("ix_med_kg_edges_cand_rel", "candidate_id", "relation_type"),
        {"schema": SAFETY_SCHEMA},
    )

    edge_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey(
            f"{SAFETY_SCHEMA}.medication_intelligence_candidates.candidate_id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )
    relation_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target_node_type: Mapped[str] = mapped_column(String(64), nullable=False)
    target_node_key: Mapped[str] = mapped_column(String(255), nullable=False)
    target_node_label: Mapped[str] = mapped_column(String(512), nullable=False)
    provenance_source: Mapped[str] = mapped_column(String(128), nullable=False)
    evidence_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    is_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    candidate: Mapped["MedicationIntelligenceCandidate"] = relationship(
        "MedicationIntelligenceCandidate", back_populates="kg_edges"
    )


class MedicationCandidateDecision(Base):
    """Immutable, append-only clinician medication candidate approval/rejection audit ledger."""

    __tablename__ = "medication_candidate_decisions"
    __table_args__ = (
        CheckConstraint(
            "decision_status IN ('Pending Review', 'Approved', 'Rejected', 'More Information Required')",
            name="valid_med_decision_status",
        ),
        UniqueConstraint(
            "patient_reference",
            "candidate_id",
            "revision_number",
            name="uq_med_decision_patient_cand_rev",
        ),
        Index(
            "ix_med_decisions_patient_cand_created",
            "patient_reference",
            "candidate_id",
            "created_at_utc",
        ),
        {"schema": EHR_SCHEMA},
    )

    decision_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey(
            f"{SAFETY_SCHEMA}.medication_intelligence_candidates.candidate_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    patient_reference: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    subject_id: Mapped[int | None] = mapped_column(
        ForeignKey(f"{EHR_SCHEMA}.patients.subject_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    assessment_identifier: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    clinician_id: Mapped[int] = mapped_column(
        ForeignKey("public.users.user_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    clinician_username: Mapped[str] = mapped_column(String(64), nullable=False)
    clinician_full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    clinician_role: Mapped[str] = mapped_column(String(32), nullable=False)
    decision_status: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    clinical_justification: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    warning_acknowledged: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    evidence_snapshot_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    evidence_snapshot_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    safety_review_status: Mapped[str] = mapped_column(String(64), nullable=False)
    candidate_provenance: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    supersedes_decision_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            f"{EHR_SCHEMA}.medication_candidate_decisions.decision_id",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    patient_assessment_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            f"{EHR_SCHEMA}.patient_medication_assessments.assessment_id",
            ondelete="RESTRICT",
        ),
        nullable=True,
        index=True,
    )
    patient_candidate_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            f"{EHR_SCHEMA}.patient_medication_candidates.patient_candidate_id",
            ondelete="RESTRICT",
        ),
        nullable=True,
        index=True,
    )
    revision_number: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("1"))
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
    updated_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class PatientMedicationAssessment(Base):
    """Patient- and assessment-scoped clinical medication evaluation snapshot."""

    __tablename__ = "patient_medication_assessments"
    __table_args__ = (
        CheckConstraint(
            "context_status IN ('sufficient', 'partial_context', 'unresolved_insufficient_context')",
            name="valid_pt_med_context_status",
        ),
        Index("ix_pt_med_assess_key_created", "patient_key", "created_at_utc"),
        Index("ix_pt_med_assess_subj_created", "subject_id", "created_at_utc"),
        {"schema": EHR_SCHEMA},
    )

    assessment_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    assessment_uuid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    patient_key: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    subject_id: Mapped[int | None] = mapped_column(
        ForeignKey(f"{EHR_SCHEMA}.patients.subject_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    hadm_id: Mapped[int | None] = mapped_column(
        ForeignKey(f"{EHR_SCHEMA}.admissions.hadm_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    created_by_user_id: Mapped[int] = mapped_column(
        ForeignKey("public.users.user_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    context_status: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    context_snapshot_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    data_availability_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    missing_information_json: Mapped[list[str]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    leakage_checks_passed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    is_synthetic: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    clinical_notice: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    empty_state_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )

    candidates: Mapped[list["PatientMedicationCandidate"]] = relationship(
        "PatientMedicationCandidate",
        back_populates="assessment",
        cascade="all, delete-orphan",
    )


class PatientMedicationCandidate(Base):
    """Patient-specific medication candidate strictly bound to a PatientMedicationAssessment."""

    __tablename__ = "patient_medication_candidates"
    __table_args__ = (
        CheckConstraint(
            "candidate_source IN ('model_supported', 'evidence_supported')",
            name="valid_pt_med_cand_source",
        ),
        CheckConstraint(
            "safety_status IN ('eligible', 'flagged', 'unresolved')",
            name="valid_pt_med_cand_safety_status",
        ),
        UniqueConstraint(
            "patient_assessment_id",
            "candidate_id",
            name="uq_pt_med_cand_assess_cand",
        ),
        Index("ix_pt_med_cand_key_assess", "patient_key", "patient_assessment_id"),
        {"schema": EHR_SCHEMA},
    )

    patient_candidate_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_assessment_id: Mapped[int] = mapped_column(
        ForeignKey(
            f"{EHR_SCHEMA}.patient_medication_assessments.assessment_id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey(
            f"{SAFETY_SCHEMA}.medication_intelligence_candidates.candidate_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    patient_key: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    subject_id: Mapped[int | None] = mapped_column(
        ForeignKey(f"{EHR_SCHEMA}.patients.subject_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    ingredient_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    generic_name: Mapped[str] = mapped_column(String(255), nullable=False)
    active_ingredient: Mapped[str] = mapped_column(String(255), nullable=False)
    candidate_source: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    in_trained_model_vocab: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    model_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_provenance: Mapped[str] = mapped_column(String(128), nullable=False)
    patient_rationale: Mapped[str] = mapped_column(Text, nullable=False)
    supporting_context_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    kg_evidence_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    safety_status: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    safety_snapshot_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    regulatory_evidence_snapshot_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    missing_information_json: Mapped[list[str]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"), nullable=False
    )
    is_synthetic: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    generated_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )

    assessment: Mapped["PatientMedicationAssessment"] = relationship(
        "PatientMedicationAssessment",
        back_populates="candidates",
    )
    catalog_candidate: Mapped["MedicationIntelligenceCandidate"] = relationship(
        "MedicationIntelligenceCandidate"
    )
