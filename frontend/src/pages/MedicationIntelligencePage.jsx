import { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  ClipboardCheck,
  Eye,
  FlaskConical,
  History,
  Lock,
  RefreshCw,
  ShieldAlert,
  X,
} from 'lucide-react';
import { formatApiError } from '../api/client';
import {
  medicationIntelligenceService,
  medicationReviewDecisionService,
} from '../api/services';
import { CandidateDecisionDialog } from '../components/CandidateDecisionDialog';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { OfficialSourceLink } from '../components/OfficialSourceLink';
import { StatusBadge } from '../components/StatusBadge';
import { useAuth } from '../context/AuthContext';
import { useClinicalSession } from '../context/ClinicalSessionContext';
import { formatLocalDateTime, formatUtcTimestamp } from '../utils/dateUtils';

const CATEGORY_LABELS = {
  existing_model_supported: 'Existing Model-Supported (Type A)',
  newly_approved_evidence_supported: 'Newly Approved Evidence-Supported (Type B)',
  insufficient_evidence: 'Insufficient Evidence (Type C)',
};

const DECISION_BADGE_MAP = {
  'Pending Review': 'primary',
  Approved: 'eligible',
  Rejected: 'flagged',
  'More Information Required': 'warn',
};

function CandidateEvidenceModal({ candidate, onClose }) {
  useEffect(() => {
    if (!candidate) return undefined;
    const onKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [candidate, onClose]);

  if (!candidate) return null;

  const safety = candidate.safety_screening || {};
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="evidence-modal-title"
        onClick={(e) => e.stopPropagation()}
        className="max-h-[90vh] w-full max-w-4xl overflow-y-auto rounded-2xl border border-slate-200 bg-white p-6 shadow-2xl"
      >
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h4 id="evidence-modal-title" className="text-lg font-bold text-slate-900">
                {candidate.generic_name}
              </h4>
              <StatusBadge status={candidate.is_synthetic ? 'flagged_caution' : 'ok'}>
                {CATEGORY_LABELS[candidate.candidate_category] || candidate.candidate_category}
              </StatusBadge>
              <StatusBadge status={safety.overall_category || 'unresolved'}>
                Safety: {safety.overall_category || 'unresolved'}
              </StatusBadge>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              Active Ingredient: <strong>{candidate.active_ingredient}</strong> &bull; Canonical
              Key: <span className="font-mono">{candidate.canonical_key}</span>
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close evidence details"
            className="rounded-xl border border-slate-200 p-1.5 text-slate-500 hover:bg-slate-100"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="mt-4 space-y-4 text-xs text-slate-700">
          {/* Pharmacology & Provenance */}
          <dl className="grid gap-3 rounded-xl border border-slate-200 bg-[#f6f8fc] p-4 sm:grid-cols-3">
            <div>
              <dt className="text-slate-500">Brand Name(s)</dt>
              <dd className="mt-0.5 font-semibold text-slate-900">
                {candidate.brand_names?.length > 0 ? candidate.brand_names.join(', ') : 'Not listed'}
              </dd>
            </div>
            <div>
              <dt className="text-slate-500">Drug Class</dt>
              <dd className="mt-0.5 font-semibold text-slate-900">
                {candidate.drug_class || 'Not classified'}
              </dd>
            </div>
            <div>
              <dt className="text-slate-500">Model Ranking Status</dt>
              <dd className="mt-0.5 font-mono font-semibold text-[#4f46e5]">
                {candidate.in_trained_model_vocab && candidate.model_score !== null
                  ? `GraphSAGE+BPR: ${Number(candidate.model_score).toFixed(3)}`
                  : 'Unavailable (Out of Trained Vocab)'}
              </dd>
            </div>
            <div>
              <dt className="text-slate-500">Dosage Forms &amp; Routes</dt>
              <dd className="mt-0.5 text-slate-800">
                {[...(candidate.dosage_forms || []), ...(candidate.routes || [])].join(' • ') ||
                  'Not specified'}
              </dd>
            </div>
            <div>
              <dt className="text-slate-500">Provenance Type</dt>
              <dd className="mt-0.5 font-mono text-slate-800">{candidate.provenance_type}</dd>
            </div>
            <div>
              <dt className="text-slate-500">Evidence Completeness</dt>
              <dd className="mt-0.5 font-semibold uppercase text-slate-900">
                {candidate.evidence_completeness_status}
              </dd>
            </div>
          </dl>

          {/* Inclusion Rationale */}
          <div className="rounded-xl border border-indigo-200 bg-indigo-50/50 p-4">
            <p className="font-semibold text-[#172554]">Why This Candidate Appears</p>
            <p className="mt-1 leading-relaxed">{candidate.inclusion_rationale}</p>
          </div>

          {/* Regulatory Approvals */}
          <div className="rounded-xl border border-slate-200 p-4">
            <p className="font-semibold text-slate-900">
              Regulatory Approvals ({candidate.regulatory_approvals?.length || 0})
            </p>
            {candidate.regulatory_approvals?.length > 0 ? (
              <div className="mt-2 space-y-2">
                {candidate.regulatory_approvals.map((app) => (
                  <div
                    key={app.approval_id}
                    className="rounded-lg border border-slate-200 bg-[#f6f8fc]/70 p-3"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <StatusBadge status={app.jurisdiction === 'FDA' ? 'primary' : 'ok'}>
                          {app.jurisdiction}
                        </StatusBadge>
                        <StatusBadge
                          status={app.verification_status === 'label_only' ? 'warn' : 'neutral'}
                        >
                          {app.verification_status === 'label_only'
                            ? 'Label Evidence Only'
                            : app.approval_status}
                        </StatusBadge>
                        <span className="font-mono font-semibold text-slate-900">
                          {app.document_reference}
                        </span>
                      </div>
                      <span className="font-mono text-[11px] text-slate-500">
                        Approval Date: {app.approval_date || 'Unknown'}
                      </span>
                    </div>
                    {app.source_display_name && (
                      <p className="mt-1 text-[11px] font-medium text-slate-600">
                        Source: {app.source_display_name}
                      </p>
                    )}
                    {app.evidence_excerpt && (
                      <p className="mt-1.5 leading-relaxed text-slate-700">{app.evidence_excerpt}</p>
                    )}
                    <div className="mt-2">
                      <OfficialSourceLink
                        url={app.official_source_url}
                        sourceName={app.source_display_name || app.document_reference}
                        label="Open Official Source"
                        scopeHint={
                          app.link_scope === 'general_listing'
                            ? 'General listing only — not medicine-specific approval'
                            : app.link_scope === 'record_specific'
                              ? 'Record-specific evidence'
                              : ''
                        }
                        unavailableText="Official Source Link Unavailable"
                      />
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="mt-1 text-slate-500">
                No official FDA or CDSCO approval records attached to this entry.
              </p>
            )}
          </div>

          {/* Approved Indications & Clinical Safety Summaries */}
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-xl border border-slate-200 p-4">
              <p className="font-semibold text-slate-900">Approved Indications</p>
              {candidate.approved_indications?.length > 0 ? (
                <ul className="mt-1.5 list-disc space-y-1 pl-4">
                  {candidate.approved_indications.map((ind, idx) => (
                    <li key={idx}>{ind}</li>
                  ))}
                </ul>
              ) : (
                <p className="mt-1 text-slate-500">No regulatory indications recorded.</p>
              )}
            </div>

            <div className="rounded-xl border border-slate-200 p-4">
              <p className="font-semibold text-slate-900">Safety Screening &amp; Warnings</p>
              <p className="mt-1">
                DDI: <strong>{safety.ddi_status}</strong> &bull; Contraindication:{' '}
                <strong>{safety.contraindication_status}</strong> &bull; Allergy:{' '}
                <strong>{safety.allergy_status}</strong>
              </p>
              {safety.explanation?.length > 0 && (
                <ul className="mt-1.5 list-disc space-y-0.5 pl-4 text-slate-700">
                  {safety.explanation.map((line, i) => (
                    <li key={i}>{line}</li>
                  ))}
                </ul>
              )}
              {candidate.missing_data_warnings?.length > 0 && (
                <ul className="mt-2 list-disc space-y-0.5 pl-4 text-amber-900">
                  {candidate.missing_data_warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              )}
            </div>
          </div>

          {/* Knowledge Graph Extension Edges */}
          <div className="rounded-xl border border-slate-200 p-4">
            <p className="font-semibold text-slate-900">
              Medication Knowledge Graph Relationships ({candidate.kg_edges?.length || 0})
            </p>
            {candidate.kg_edges?.length > 0 ? (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {candidate.kg_edges.map((edge) => (
                  <span
                    key={edge.edge_id}
                    className={`inline-flex flex-wrap items-center gap-1.5 rounded-md border px-2 py-0.5 text-[11px] ${
                      edge.is_synthetic
                        ? 'border-amber-200 bg-amber-50 text-amber-950'
                        : 'border-teal-200 bg-teal-50 text-teal-900'
                    }`}
                  >
                    <span>
                      <strong>{edge.relation_type}</strong>: {edge.target_node_label} (
                      {edge.provenance_source})
                    </span>
                    {edge.evidence_url && (
                      <OfficialSourceLink
                        url={edge.evidence_url}
                        sourceName={`${edge.relation_type} (${edge.provenance_source})`}
                        label="Open Source"
                        className="text-[10px]"
                      />
                    )}
                  </span>
                ))}
              </div>
            ) : (
              <p className="mt-1 text-slate-500">No knowledge graph relationships recorded.</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export function MedicationIntelligencePage() {
  const { user, hasRole } = useAuth();
  const { activePatientContext, currentAssessmentId, getSanitizedPayload } = useClinicalSession();

  const patientReference = activePatientContext?.patientIdentifier || 'session-patient-1';
  const subjectId = activePatientContext?.subjectId ?? null;
  const isClinician = user?.role === 'clinician';
  const canSyncSources = hasRole('admin', 'clinician');

  const [sources, setSources] = useState([]);
  const [candidatesResp, setCandidatesResp] = useState(null);
  const [historyItems, setHistoryItems] = useState([]);
  const [historyTotal, setHistoryTotal] = useState(0);

  const [typeFilter, setTypeFilter] = useState('');
  const [jurisdictionFilter, setJurisdictionFilter] = useState('');
  const [safetyFilter, setSafetyFilter] = useState('');
  const [historyStatusFilter, setHistoryStatusFilter] = useState('');
  const [historyPatientFilter, setHistoryPatientFilter] = useState('');

  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [error, setError] = useState('');
  const [syncNotice, setSyncNotice] = useState('');

  const [selectedEvidenceCandidate, setSelectedEvidenceCandidate] = useState(null);
  const [decisionCandidate, setDecisionCandidate] = useState(null);
  const [decisionSubmitting, setDecisionSubmitting] = useState(false);
  const [decisionError, setDecisionError] = useState('');
  const [decisionSuccess, setDecisionSuccess] = useState('');

  const loadAll = useCallback(async () => {
    setError('');
    try {
      const patient = getSanitizedPayload();
      const [srcRes, candRes, histRes] = await Promise.all([
        medicationIntelligenceService.getSourcesStatus(),
        medicationIntelligenceService.evaluateForPatient({
          patient,
          patient_reference: patientReference,
          candidate_category: typeFilter || null,
          jurisdiction: jurisdictionFilter || null,
          safety_category: safetyFilter || null,
        }),
        medicationReviewDecisionService.listHistory({
          patient_reference: historyPatientFilter.trim() || null,
          decision_status: historyStatusFilter || null,
          limit: 30,
        }),
      ]);
      setSources(srcRes || []);
      setCandidatesResp(candRes || null);
      setHistoryItems(histRes?.items || []);
      setHistoryTotal(histRes?.total ?? 0);
    } catch (err) {
      setError(formatApiError(err, 'Failed to load Medication Intelligence workspace.'));
    } finally {
      setLoading(false);
    }
  }, [
    getSanitizedPayload,
    patientReference,
    typeFilter,
    jurisdictionFilter,
    safetyFilter,
    historyPatientFilter,
    historyStatusFilter,
  ]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const handleSyncSources = async () => {
    if (!canSyncSources || syncing) return;
    setSyncing(true);
    setError('');
    setSyncNotice('');
    try {
      const res = await medicationIntelligenceService.syncSources({
        fda_limit: 8,
        include_fda: true,
        include_cdsco: true,
      });
      setSyncNotice(
        `${res.notice} Imported ${res.imported_candidates_count}, updated ${res.updated_candidates_count}.`
      );
      await loadAll();
    } catch (err) {
      setError(formatApiError(err, 'Regulatory source synchronization failed.'));
    } finally {
      setSyncing(false);
    }
  };

  const handleSubmitDecision = async (formPayload) => {
    if (!decisionCandidate || !isClinician) return;
    setDecisionSubmitting(true);
    setDecisionError('');
    setDecisionSuccess('');
    try {
      const patient = getSanitizedPayload();
      const saved = await medicationReviewDecisionService.submitDecision(
        decisionCandidate.candidate_id,
        {
          patient_reference: patientReference,
          subject_id: subjectId,
          assessment_identifier: currentAssessmentId,
          ...formPayload,
          patient_context: patient,
        }
      );
      setDecisionSuccess(
        `Recorded '${saved.decision_status}' (Revision #${saved.revision_number}) for ${saved.candidate_generic_name}.`
      );
      setDecisionCandidate(null);
      await loadAll();
    } catch (err) {
      setDecisionError(formatApiError(err, 'Failed to submit clinician decision.'));
    } finally {
      setDecisionSubmitting(false);
    }
  };

  const countsByType = candidatesResp?.counts_by_type || {};
  const countsBySafety = candidatesResp?.counts_by_safety || {};
  const candidates = candidatesResp?.candidates || [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-wider text-indigo-600">
            Research &amp; Catalog Tools / Global Regulatory Catalog Explorer
          </p>
          <h2 className="mt-0.5 text-xl font-bold tracking-tight text-slate-900">
            Global Regulatory Catalog Explorer (Research &amp; Reference)
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Catalog reference of trained graph-vocabulary drugs alongside externally synced FDA
            Drugs@FDA &amp; CDSCO entries. For individual patient recommendations, use{' '}
            <strong>Medication Decision Support</strong>.
          </p>
        </div>
        <button
          type="button"
          onClick={() => {
            setLoading(true);
            void loadAll();
          }}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-60"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Refresh Workspace
        </button>
      </div>

      <ErrorAlert message={error} />
      {syncNotice && (
        <div className="flex items-start gap-2 rounded-xl border border-indigo-200 bg-indigo-50 px-4 py-3 text-xs font-medium text-[#172554]">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{syncNotice}</span>
        </div>
      )}
      {decisionSuccess && (
        <div className="flex items-center gap-2 rounded-xl border border-teal-200 bg-teal-50 px-4 py-3 text-xs font-semibold text-teal-900">
          <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{decisionSuccess}</span>
        </div>
      )}

      {/* 1. Medication Intelligence Summary Metrics */}
      <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium text-slate-500">Type A: Model-Supported (Vocab)</p>
          <p className="mt-1 text-2xl font-bold text-[#172554]">
            {countsByType.existing_model_supported ?? 0}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">GraphSAGE + BPR synthetic cohort</p>
        </div>
        <div className="rounded-2xl border border-teal-200 bg-teal-50/40 p-4 shadow-xs">
          <p className="text-xs font-medium text-teal-800">Type B: Newly Approved Evidence</p>
          <p className="mt-1 text-2xl font-bold text-teal-900">
            {countsByType.newly_approved_evidence_supported ?? 0}
          </p>
          <p className="mt-0.5 text-[11px] text-teal-700">Official FDA / CDSCO approvals</p>
        </div>
        <div className="rounded-2xl border border-amber-200 bg-amber-50/40 p-4 shadow-xs">
          <p className="text-xs font-medium text-amber-900">Type C: Insufficient Evidence</p>
          <p className="mt-1 text-2xl font-bold text-amber-950">
            {countsByType.insufficient_evidence ?? 0}
          </p>
          <p className="mt-0.5 text-[11px] text-amber-800">Approval blocked until verified</p>
        </div>
        <div className="rounded-2xl border border-indigo-200 bg-indigo-50/40 p-4 shadow-xs">
          <p className="text-xs font-medium text-indigo-900">Safety Breakdown</p>
          <p className="mt-1 text-sm font-bold text-slate-900">
            {countsBySafety.eligible ?? 0} Eligible &bull; {countsBySafety.flagged ?? 0} Flagged
            &bull; {countsBySafety.unresolved ?? 0} Unresolved
          </p>
          <p className="mt-1 text-[11px] text-slate-600">
            Eligible never implies guaranteed clinical safety
          </p>
        </div>
      </section>

      {/* 2. Regulatory Source & Synchronization Status */}
      <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3.5">
          <div>
            <h3 className="flex items-center gap-2 text-base font-bold text-slate-900">
              <FlaskConical className="h-4 w-4 text-[#4f46e5]" aria-hidden="true" />
              Regulatory Source &amp; Synchronization Status
            </h3>
            <p className="text-xs text-slate-500">
              External sources are queried cleanly with official attribution; unreachable sources
              are reported transparently without fabricating approvals.
            </p>
          </div>
          {canSyncSources && (
            <button
              type="button"
              disabled={syncing}
              onClick={handleSyncSources}
              className="inline-flex items-center gap-2 rounded-xl bg-[#4f46e5] px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-60"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${syncing ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              {syncing ? 'Synchronizing Sources...' : 'Sync Regulatory Sources'}
            </button>
          )}
        </div>

        <div className="grid gap-3 md:grid-cols-3">
          {sources.map((src) => (
            <div
              key={src.source_key}
              className="rounded-xl border border-slate-200/80 bg-[#f6f8fc]/70 p-4 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <StatusBadge status={src.jurisdiction === 'FDA' ? 'primary' : 'ok'}>
                  {src.jurisdiction}
                </StatusBadge>
                <StatusBadge
                  status={
                    src.sync_status === 'synced'
                      ? 'ok'
                      : src.sync_status === 'unavailable'
                        ? 'warn'
                        : 'neutral'
                  }
                >
                  {src.sync_status === 'unavailable' ? 'Source Unavailable' : src.sync_status}
                </StatusBadge>
              </div>
              <p className="mt-2 font-bold text-slate-900">{src.source_name}</p>
              {src.source_key === 'fda_label' && (
                <p className="mt-1 inline-block rounded-md border border-amber-200 bg-amber-50 px-2 py-0.5 text-[10px] font-semibold text-amber-950">
                  Label Evidence Only — does not establish FDA approval
                </p>
              )}
              <p className="mt-1 text-[11px] text-slate-600">
                Last Successful Sync:{' '}
                {src.last_successful_sync_at_utc
                  ? formatLocalDateTime(src.last_successful_sync_at_utc)
                  : 'Never synced'}
              </p>
              {src.last_error && (
                <p className="mt-1.5 rounded-lg border border-amber-200 bg-amber-50 p-2 text-[11px] text-amber-950">
                  {src.last_error}
                </p>
              )}
              <div className="mt-2.5 flex flex-wrap items-center gap-3">
                <OfficialSourceLink
                  url={src.official_url}
                  sourceName={src.source_name}
                  label="Open Official Source"
                  scopeHint={
                    src.sync_status === 'unavailable' ? 'General registry portal — currently unavailable' : ''
                  }
                  unavailableText="Official Source Link Unavailable"
                />
                {src.documentation_url && (
                  <OfficialSourceLink
                    url={src.documentation_url}
                    sourceName={`${src.source_name} API Documentation`}
                    label="openFDA API Docs"
                  />
                )}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* 3. Existing & Newly Approved Medicine Explorer */}
      <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3.5">
          <div>
            <h3 className="text-base font-bold text-slate-900">
              Medication Candidates (For Clinician Review)
            </h3>
            <p className="text-xs text-slate-500">
              Separates trained GraphSAGE+BPR scores from out-of-vocab regulatory medicines. Never
              merges incomparable metrics or implies automatic prescribing.
            </p>
          </div>
          {!isClinician && (
            <span className="inline-flex items-center gap-1.5 rounded-xl border border-amber-200 bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-950">
              <Lock className="h-3.5 w-3.5" aria-hidden="true" />
              Read-only ({user?.role}): Only Clinician accounts may approve or reject candidates
            </span>
          )}
        </div>

        {/* Explorer Filters */}
        <div className="grid gap-3 rounded-xl border border-slate-200/80 bg-[#f6f8fc]/70 p-3.5 text-xs sm:grid-cols-3">
          <div>
            <label htmlFor="intel-type-filter" className="block font-medium text-slate-700">
              Candidate Type
            </label>
            <select
              id="intel-type-filter"
              value={typeFilter}
              onChange={(e) => setTypeFilter(e.target.value)}
              className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs"
            >
              <option value="">All Candidate Types</option>
              <option value="existing_model_supported">Type A — Existing Model-Supported</option>
              <option value="newly_approved_evidence_supported">
                Type B — Newly Approved Evidence-Supported
              </option>
              <option value="insufficient_evidence">Type C — Insufficient Evidence</option>
            </select>
          </div>

          <div>
            <label htmlFor="intel-juris-filter" className="block font-medium text-slate-700">
              Regulatory Jurisdiction
            </label>
            <select
              id="intel-juris-filter"
              value={jurisdictionFilter}
              onChange={(e) => setJurisdictionFilter(e.target.value)}
              className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs"
            >
              <option value="">All Jurisdictions</option>
              <option value="FDA">FDA (U.S.)</option>
              <option value="CDSCO">CDSCO (India)</option>
            </select>
          </div>

          <div>
            <label htmlFor="intel-safety-filter" className="block font-medium text-slate-700">
              Safety Screening Status
            </label>
            <select
              id="intel-safety-filter"
              value={safetyFilter}
              onChange={(e) => setSafetyFilter(e.target.value)}
              className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs"
            >
              <option value="">All Safety Statuses</option>
              <option value="eligible">Eligible (No Rule Triggered)</option>
              <option value="flagged">Flagged (Safety Warning)</option>
              <option value="unresolved">Unresolved (Missing Data / Coverage)</option>
            </select>
          </div>
        </div>

        {loading ? (
          <p className="py-6 text-sm text-slate-500">Loading medication intelligence candidates...</p>
        ) : candidates.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-300 bg-[#f6f8fc]/50 p-6 text-center text-xs text-slate-500">
            No candidates match the selected filters. Try clearing filters or syncing official
            regulatory sources.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-[#f6f8fc] font-semibold uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2.5">Medicine &amp; Class</th>
                  <th className="px-3 py-2.5">Candidate Type</th>
                  <th className="px-3 py-2.5">Regulatory Approval</th>
                  <th className="px-3 py-2.5">Model Ranking</th>
                  <th className="px-3 py-2.5">Safety Screening</th>
                  <th className="px-3 py-2.5">Clinician Decision</th>
                  <th className="px-3 py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {candidates.map((cand) => {
                  const safety = cand.safety_screening || {};
                  const decisionStatus =
                    cand.current_decision?.decision_status || 'Pending Review';
                  return (
                    <tr key={cand.candidate_id} className="hover:bg-slate-50/70">
                      <td className="px-3 py-3">
                        <p className="font-bold text-slate-900">{cand.generic_name}</p>
                        {cand.brand_names?.length > 0 && (
                          <p className="text-[11px] text-slate-500">
                            Brand: {cand.brand_names.slice(0, 2).join(', ')}
                          </p>
                        )}
                        <p className="text-[11px] text-slate-500">
                          {cand.drug_class || cand.active_ingredient}
                        </p>
                      </td>
                      <td className="px-3 py-3">
                        <StatusBadge
                          status={
                            cand.candidate_category === 'newly_approved_evidence_supported'
                              ? 'ok'
                              : cand.candidate_category === 'existing_model_supported'
                                ? 'primary'
                                : 'warn'
                          }
                        >
                          {cand.candidate_category === 'existing_model_supported'
                            ? 'Type A: Graph Vocab'
                            : cand.candidate_category === 'newly_approved_evidence_supported'
                              ? 'Type B: New Evidence'
                              : 'Type C: Insufficient'}
                        </StatusBadge>
                      </td>
                      <td className="px-3 py-3">
                        {cand.regulatory_approvals?.length > 0 ? (
                          <div className="space-y-1.5">
                            {cand.regulatory_approvals.map((a) => (
                              <div key={a.approval_id} className="space-y-0.5">
                                <div className="flex flex-wrap items-center gap-1">
                                  <StatusBadge status={a.jurisdiction === 'FDA' ? 'primary' : 'ok'}>
                                    {a.jurisdiction} ({a.approval_date || a.approval_status})
                                  </StatusBadge>
                                  {a.verification_status === 'label_only' && (
                                    <StatusBadge status="warn">Label Evidence Only</StatusBadge>
                                  )}
                                </div>
                                <OfficialSourceLink
                                  url={a.official_source_url}
                                  sourceName={a.source_display_name || a.document_reference}
                                  label="Open Official Source"
                                  scopeHint={
                                    a.link_scope === 'general_listing' ? 'General registry' : ''
                                  }
                                  unavailableText="Source Link Unavailable"
                                  className="text-[11px]"
                                />
                              </div>
                            ))}
                          </div>
                        ) : (
                          <span className="text-slate-400">
                            {cand.is_synthetic ? 'Synthetic Vocab Only' : 'None verified'}
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-3 font-mono">
                        {cand.in_trained_model_vocab && cand.model_score !== null ? (
                          <span className="font-semibold text-[#4f46e5]">
                            BPR: {Number(cand.model_score).toFixed(3)}
                          </span>
                        ) : (
                          <span className="text-slate-500">Out-of-Vocab (N/A)</span>
                        )}
                      </td>
                      <td className="px-3 py-3">
                        <StatusBadge status={safety.overall_category || 'unresolved'}>
                          {safety.overall_category === 'eligible'
                            ? 'Eligible (Review)'
                            : safety.overall_category === 'flagged'
                              ? `Flagged (${safety.severity || 'warn'})`
                              : 'Unresolved'}
                        </StatusBadge>
                      </td>
                      <td className="px-3 py-3">
                        <StatusBadge status={DECISION_BADGE_MAP[decisionStatus] || 'primary'}>
                          {decisionStatus}
                        </StatusBadge>
                        {cand.current_decision && (
                          <p className="mt-0.5 text-[10px] text-slate-400">
                            Rev #{cand.current_decision.revision_number} by{' '}
                            {cand.current_decision.clinician_username}
                          </p>
                        )}
                      </td>
                      <td className="px-3 py-3 text-right">
                        <div className="flex flex-wrap justify-end gap-1.5">
                          <button
                            type="button"
                            onClick={() => setSelectedEvidenceCandidate(cand)}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                          >
                            <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                            Inspect Evidence
                          </button>
                          {isClinician && (
                            <button
                              type="button"
                              onClick={() => {
                                setDecisionError('');
                                setDecisionCandidate(cand);
                              }}
                              className="inline-flex items-center gap-1 rounded-lg bg-[#172554] px-2.5 py-1 text-xs font-semibold text-white hover:bg-indigo-950"
                            >
                              <ClipboardCheck className="h-3.5 w-3.5" aria-hidden="true" />
                              Review Decision
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 4. Immutable Medication Decision History */}
      <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3.5">
          <div>
            <h3 className="flex items-center gap-2 text-base font-bold text-slate-900">
              <History className="h-4 w-4 text-[#4f46e5]" aria-hidden="true" />
              Medication Decision History &amp; Audit Trail ({historyTotal})
            </h3>
            <p className="text-xs text-slate-500">
              Append-only clinician decision ledger preserving all prior revisions and evidence
              hashes. Never triggers automatic prescriptions.
            </p>
          </div>
          <div className="flex flex-wrap gap-2 text-xs">
            <input
              type="text"
              value={historyPatientFilter}
              onChange={(e) => setHistoryPatientFilter(e.target.value)}
              placeholder="Filter patient ref..."
              aria-label="Filter decision history by patient reference"
              className="rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs"
            />
            <select
              value={historyStatusFilter}
              onChange={(e) => setHistoryStatusFilter(e.target.value)}
              aria-label="Filter decision history by status"
              className="rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs"
            >
              <option value="">All Decision Statuses</option>
              <option value="Approved">Approved</option>
              <option value="Rejected">Rejected</option>
              <option value="More Information Required">More Information Required</option>
              <option value="Pending Review">Pending Review</option>
            </select>
          </div>
        </div>

        {historyItems.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-200 bg-[#f6f8fc]/70 p-6 text-center text-xs text-slate-500">
            No clinician medication decisions have been recorded yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-[#f6f8fc] font-semibold uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2.5">Audit ID / Rev</th>
                  <th className="px-3 py-2.5">Candidate</th>
                  <th className="px-3 py-2.5">Patient Ref</th>
                  <th className="px-3 py-2.5">Decision</th>
                  <th className="px-3 py-2.5">Clinician</th>
                  <th className="px-3 py-2.5">Justification &amp; Snapshot</th>
                  <th className="px-3 py-2.5">Timestamp (UTC)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {historyItems.map((item) => (
                  <tr key={item.decision_id} className="hover:bg-slate-50/70">
                    <td className="px-3 py-2.5 font-mono font-semibold text-slate-900">
                      #{item.decision_id} &bull; Rev {item.revision_number}
                      {item.supersedes_decision_id && (
                        <p className="text-[10px] font-normal text-slate-400">
                          Supersedes #{item.supersedes_decision_id}
                        </p>
                      )}
                    </td>
                    <td className="px-3 py-2.5 font-semibold text-slate-900">
                      {item.candidate_generic_name}
                    </td>
                    <td className="px-3 py-2.5 font-mono text-slate-700">
                      {item.patient_reference}
                    </td>
                    <td className="px-3 py-2.5">
                      <StatusBadge status={DECISION_BADGE_MAP[item.decision_status] || 'primary'}>
                        {item.decision_status}
                      </StatusBadge>
                    </td>
                    <td className="px-3 py-2.5 text-slate-700">
                      <p className="font-semibold">{item.clinician_full_name}</p>
                      <p className="font-mono text-[10px] text-slate-500">
                        @{item.clinician_username} ({item.clinician_role})
                      </p>
                    </td>
                    <td className="px-3 py-2.5 max-w-xs">
                      <p className="text-slate-700">{item.clinical_justification || '—'}</p>
                      <p className="mt-0.5 font-mono text-[10px] text-slate-400">
                        SHA-256: {item.evidence_snapshot_hash?.slice(0, 12)}...
                      </p>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] text-slate-600">
                      {formatUtcTimestamp(item.created_at_utc) || '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <div className="flex items-start gap-2 rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-700">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[#4f46e5]" aria-hidden="true" />
        <span>
          Decision support only: clinician approval indicates candidacy for further clinical
          evaluation. MediCortex AI never generates autonomous prescriptions, medication orders, or
          dosage authorizations.
        </span>
      </div>

      <CandidateEvidenceModal
        candidate={selectedEvidenceCandidate}
        onClose={() => setSelectedEvidenceCandidate(null)}
      />

      <CandidateDecisionDialog
        candidate={decisionCandidate}
        patientReference={patientReference}
        onClose={() => setDecisionCandidate(null)}
        onConfirmSubmit={handleSubmitDecision}
        submitting={decisionSubmitting}
        errorMessage={decisionError}
      />
    </div>
  );
}
