import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ClipboardCheck,
  FileSearch,
  Lock,
  Pill,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Stethoscope,
} from 'lucide-react';
import { formatApiError } from '../api/client';
import { medicationCdssService, patientMedicationSupportService } from '../api/services';
import { CandidateDecisionDialog } from '../components/CandidateDecisionDialog';
import { ErrorAlert, MissingInfoAlert } from '../components/DisclaimerBanner';
import { MedicationCandidatesView } from '../components/MedicationCandidatesView';
import { OfficialSourceLink } from '../components/OfficialSourceLink';
import { StatusBadge } from '../components/StatusBadge';
import { useAuth } from '../context/AuthContext';
import { useClinicalSession } from '../context/ClinicalSessionContext';
import { SYNTHETIC_INGREDIENT_OPTIONS } from '../utils/clinicalDefaults';
import { formatLocalDateTime, formatUtcTimestamp } from '../utils/dateUtils';

const SAFETY_STATUS_LABELS = {
  eligible: 'Eligible for clinician consideration',
  flagged: 'Flagged — additional safety review required',
  unresolved: 'Unresolved — insufficient information',
};

const DECISION_BADGE_MAP = {
  'Pending Review': 'primary',
  Approved: 'eligible',
  Rejected: 'flagged',
  'More Information Required': 'warn',
};

export function MedicationSafetyPage() {
  const { user } = useAuth();
  const {
    activePatientContext,
    currentAssessmentId,
    patientDraft,
    patientContextMeta,
    getSanitizedPayload,
    lastMedResult,
    lastPatientAssessment,
    setLastPatientAssessment,
    recordMedResult,
  } = useClinicalSession();

  const patientKey = activePatientContext?.patientIdentifier || 'session-patient-1';
  const subjectId = activePatientContext?.subjectId ?? null;
  const isClinician = user?.role === 'clinician';

  const [mode, setMode] = useState(() =>
    lastMedResult && !lastPatientAssessment ? 'recommend' : 'patient_specific'
  );
  const [topK, setTopK] = useState(5);
  const [ruleSourceMode, setRuleSourceMode] = useState('auto');
  const [selectedCandidateIds, setSelectedCandidateIds] = useState([1, 2, 4, 6]);

  const [loading, setLoading] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [error, setError] = useState('');
  const [decisionSuccess, setDecisionSuccess] = useState('');
  const [decisionError, setDecisionError] = useState('');
  const [decisionSubmitting, setDecisionSubmitting] = useState(false);

  const [patientAssessmentsList, setPatientAssessmentsList] = useState([]);
  const [expandedEvidence, setExpandedEvidence] = useState({});
  const [decisionCandidate, setDecisionCandidate] = useState(null);
  const [screenOnlyResult, setScreenOnlyResult] = useState(null);

  const loadPatientHistory = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const list = await patientMedicationSupportService.listAssessments(patientKey, {
        subject_id: subjectId,
        limit: 15,
      });
      const rows = Array.isArray(list) ? list : [];
      setPatientAssessmentsList(rows);
      if (rows.length > 0 && (!lastPatientAssessment || lastPatientAssessment.patient_key !== patientKey)) {
        const latest = await patientMedicationSupportService.getAssessment(rows[0].assessment_id, {
          patient_key: patientKey,
          subject_id: subjectId,
        });
        if (latest && latest.patient_key === patientKey) {
          setLastPatientAssessment(latest);
        }
      }
    } catch {
      setPatientAssessmentsList([]);
    } finally {
      setHistoryLoading(false);
    }
  }, [patientKey, subjectId, lastPatientAssessment, setLastPatientAssessment]);

  // Reset transient per-patient UI state whenever patient selection switches
  useEffect(() => {
    setExpandedEvidence({});
    setDecisionCandidate(null);
    setDecisionError('');
    setDecisionSuccess('');
    setScreenOnlyResult(null);
    if (lastPatientAssessment && lastPatientAssessment.patient_key !== patientKey) {
      setLastPatientAssessment(null);
    }
    void loadPatientHistory();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [patientKey, subjectId]);

  const toggleCandidateId = (id) => {
    setSelectedCandidateIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id].sort((a, b) => a - b)
    );
  };

  const handleGeneratePatientSupport = async () => {
    setError('');
    setDecisionSuccess('');
    setLoading(true);
    try {
      const patient = getSanitizedPayload();
      const created = await patientMedicationSupportService.createAssessment({
        subject_id: subjectId,
        patient_key: patientKey,
        hadm_id: activePatientContext?.hadmId ?? null,
        top_k: Number(topK),
        rule_source_mode: ruleSourceMode,
        patient,
      });
      setLastPatientAssessment(created);
      setExpandedEvidence({});
      await loadPatientHistory();
    } catch (err) {
      setError(formatApiError(err, 'Patient-specific medication support assessment failed.'));
    } finally {
      setLoading(false);
    }
  };

  const handleSelectHistoricalAssessment = async (assessId) => {
    if (!assessId) return;
    setError('');
    setLoading(true);
    try {
      const loaded = await patientMedicationSupportService.getAssessment(Number(assessId), {
        patient_key: patientKey,
        subject_id: subjectId,
      });
      setLastPatientAssessment(loaded);
      setExpandedEvidence({});
    } catch (err) {
      setError(formatApiError(err, 'Unable to load selected patient assessment.'));
    } finally {
      setLoading(false);
    }
  };

  const handleSubmitDecision = async (formPayload) => {
    if (!decisionCandidate || !lastPatientAssessment || !isClinician) return;
    setDecisionSubmitting(true);
    setDecisionError('');
    setDecisionSuccess('');
    try {
      const saved = await patientMedicationSupportService.submitDecision(
        decisionCandidate.patient_candidate_id,
        {
          assessment_id: lastPatientAssessment.assessment_id,
          patient_key: lastPatientAssessment.patient_key,
          subject_id: lastPatientAssessment.subject_id ?? null,
          ...formPayload,
        }
      );
      setDecisionSuccess(
        `Recorded '${saved.decision_status}' (Revision #${saved.revision_number}) for ${saved.candidate_generic_name} under ${lastPatientAssessment.patient_key}.`
      );
      setDecisionCandidate(null);
      const refreshed = await patientMedicationSupportService.getAssessment(
        lastPatientAssessment.assessment_id,
        {
          patient_key: lastPatientAssessment.patient_key,
          subject_id: lastPatientAssessment.subject_id ?? null,
        }
      );
      setLastPatientAssessment(refreshed);
    } catch (err) {
      setDecisionError(formatApiError(err, 'Failed to record clinician medication decision.'));
    } finally {
      setDecisionSubmitting(false);
    }
  };

  const handleRecommend = async () => {
    setError('');
    setLoading(true);
    try {
      const patient = getSanitizedPayload();
      const res = await medicationCdssService.recommend({
        patient,
        top_k: Number(topK),
        rule_source_mode: ruleSourceMode,
      });
      recordMedResult(res);
      setMode('recommend');
    } catch (err) {
      setError(formatApiError(err, 'Medication candidate review failed.'));
    } finally {
      setLoading(false);
    }
  };

  const handleScreenOnly = async () => {
    if (selectedCandidateIds.length === 0) {
      setError('Select at least one medication candidate to run safety screening.');
      return;
    }
    setError('');
    setLoading(true);
    try {
      const patient = getSanitizedPayload();
      const res = await medicationCdssService.screenSafety({
        candidate_ingredient_ids: selectedCandidateIds,
        patient,
        rule_source_mode: ruleSourceMode,
      });
      setScreenOnlyResult(res);
      recordMedResult(res);
      setMode('safety_only');
    } catch (err) {
      setError(formatApiError(err, 'Medication safety screening failed.'));
    } finally {
      setLoading(false);
    }
  };

  // Show direct legacy/CDSS view if an active assessment from Unified CDSS populated lastMedResult
  const activeLegacyResult = mode === 'safety_only' ? screenOnlyResult : lastMedResult;
  const scopedAssessment =
    lastPatientAssessment && lastPatientAssessment.patient_key === patientKey
      ? lastPatientAssessment
      : null;
  const scopedCandidates = scopedAssessment?.candidates || [];

  const diagCount = (patientDraft.pre_index_diagnoses || []).filter((d) =>
    String(d.icd_code || '').trim()
  ).length;
  const nonNullLabCount = Object.values(patientDraft.vitals_and_labs || {}).filter(
    (v) => v !== null && v !== undefined && v !== ''
  ).length;
  const allergyText =
    patientDraft.known_allergy_classes === null || patientDraft.known_allergy_classes === undefined
      ? 'Unknown / Undocumented (never assumed absent)'
      : patientDraft.known_allergy_classes.length === 0
        ? 'No Known Drug Allergies (Documented)'
        : patientDraft.known_allergy_classes.join(', ');
  const activeMedNames = (patientDraft.historical_medications || [])
    .map((m) => m.drug_name || (m.ingredient_id ? `Ingredient #${m.ingredient_id}` : null))
    .filter(Boolean);

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-wider text-indigo-600">
            Clinical Intelligence / Patient-Centric Medication Decision Support
          </p>
          <h2 className="mt-0.5 text-xl font-bold tracking-tight text-slate-900">
            Medication Decision Support
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Evaluates the selected patient&apos;s pre-index clinical context, generates candidates
            scoped to this patient&apos;s assessment, enforces deterministic safety screening, and
            records clinician-only decisions.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Link
            to="/patients"
            className="rounded-xl border border-teal-200 bg-teal-50 px-4 py-2 text-xs font-semibold text-teal-800 transition hover:bg-teal-100"
          >
            Switch Patient
          </Link>
          <Link
            to="/assessment"
            className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
          >
            Edit Patient Profile
          </Link>
          <Link
            to="/decision-support"
            className="rounded-xl border border-indigo-200 bg-indigo-50 px-4 py-2 text-xs font-semibold text-[#4f46e5] transition hover:bg-indigo-100"
          >
            View Decision Support Summary
          </Link>
        </div>
      </div>

      {/* Section A: Patient Context Header */}
      <section
        aria-label="Patient Clinical Context Header"
        className="rounded-2xl border border-indigo-200/80 bg-white p-5 shadow-xs space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3.5">
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-indigo-50 text-[#4f46e5]">
              <Stethoscope className="h-4 w-4" aria-hidden="true" />
            </span>
            <div>
              <h3 className="text-sm font-bold text-[#172554]">
                Active Patient Context:{' '}
                <span className="font-mono text-[#4f46e5]">{patientKey}</span>
                {subjectId !== null && (
                  <span className="ml-2 rounded-md bg-teal-50 px-2 py-0.5 font-mono text-[11px] text-teal-800">
                    EHR Subject #{subjectId}
                  </span>
                )}
              </h3>
              <p className="text-[11px] text-slate-500">
                <span className="font-mono font-semibold text-slate-700">
                  Assessment: {scopedAssessment?.assessment_uuid || currentAssessmentId || 'Not generated yet'}
                </span>
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {scopedAssessment && (
              <StatusBadge
                status={
                  scopedAssessment.context_status === 'sufficient'
                    ? 'ok'
                    : scopedAssessment.context_status === 'partial_context'
                      ? 'warn'
                      : 'flagged'
                }
              >
                Completeness: {scopedAssessment.context_status.replaceAll('_', ' ')}
              </StatusBadge>
            )}
            {patientAssessmentsList.length > 0 && (
              <select
                aria-label="Select saved assessment for active patient"
                value={scopedAssessment?.assessment_id || ''}
                onChange={(e) => void handleSelectHistoricalAssessment(e.target.value)}
                disabled={historyLoading || loading}
                className="rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-700"
              >
                <option value="" disabled>
                  Saved Assessments ({patientAssessmentsList.length})
                </option>
                {patientAssessmentsList.map((a) => (
                  <option key={a.assessment_id} value={a.assessment_id}>
                    {a.assessment_uuid} ({a.candidate_count} candidates)
                  </option>
                ))}
              </select>
            )}
          </div>
        </div>

        <dl className="grid gap-3 rounded-xl border border-slate-200/80 bg-[#f6f8fc] p-4 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <dt className="font-medium text-slate-500">Clinical Context Summary</dt>
            <dd className="mt-1 font-semibold text-slate-900">
              {patientDraft.age_at_admission ?? '?'}y {patientDraft.gender || 'Unknown'} &bull;{' '}
              {diagCount} diagnosis(es) &bull; {nonNullLabCount}/11 vitals/labs
            </dd>
          </div>
          <div>
            <dt className="font-medium text-slate-500">Allergy Documentation Status</dt>
            <dd className="mt-1 font-semibold text-slate-900">{allergyText}</dd>
          </div>
          <div>
            <dt className="font-medium text-slate-500">Current / Previous Medications</dt>
            <dd className="mt-1 font-semibold text-slate-900">
              {scopedAssessment || patientContextMeta || mode === 'patient_specific'
                ? activeMedNames.length > 0
                  ? activeMedNames.join(', ')
                  : patientDraft.active_ingredient_ids?.length > 0
                    ? `${patientDraft.active_ingredient_ids.length} active ingredient ID(s)`
                    : 'Undocumented / None recorded'
                : activeMedNames.length > 0
                  ? `${activeMedNames.length} pre-index medication(s) recorded`
                  : 'Undocumented / None recorded'}
            </dd>
          </div>
          <div>
            <dt className="font-medium text-slate-500">Data Completeness Indicator</dt>
            <dd className="mt-1 font-semibold text-slate-900">
              {scopedAssessment?.data_availability
                ? `${scopedAssessment.data_availability.vitals_labs_count ?? nonNullLabCount} labs, ${scopedAssessment.data_availability.diagnoses_count ?? diagCount} ICDs`
                : patientContextMeta?.dataAvailability
                  ? `${patientContextMeta.dataAvailability.available_vitals_labs_count ?? 0}/11 EHR labs loaded`
                  : `${nonNullLabCount}/11 vitals & labs entered`}
            </dd>
          </div>
        </dl>

        {scopedAssessment?.missing_information?.length > 0 && (
          <MissingInfoAlert warnings={scopedAssessment.missing_information} />
        )}
      </section>

      {/* Assessment Controls */}
      <section className="rounded-2xl border border-slate-200/80 bg-[#f6f8fc]/70 p-5">
        <div className="flex flex-wrap gap-2 border-b border-slate-200/80 pb-4">
          <button
            type="button"
            onClick={() => setMode('patient_specific')}
            className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition ${
              mode === 'patient_specific'
                ? 'bg-[#172554] text-white shadow-sm'
                : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-100'
            }`}
          >
            <ClipboardCheck className="h-3.5 w-3.5" aria-hidden="true" />
            Patient-Specific Assessment
          </button>
          <button
            type="button"
            onClick={() => setMode('recommend')}
            className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition ${
              mode === 'recommend'
                ? 'bg-[#4f46e5] text-white shadow-sm'
                : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-100'
            }`}
          >
            <Pill className="h-3.5 w-3.5" aria-hidden="true" />
            Candidate Ranking &amp; Safety
          </button>
          <button
            type="button"
            onClick={() => setMode('safety_only')}
            className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition ${
              mode === 'safety_only'
                ? 'bg-teal-600 text-white shadow-sm'
                : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-100'
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
            Direct Safety Screen
          </button>
        </div>

        <div className="mt-4 flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4">
            {mode !== 'safety_only' ? (
              <div>
                <label htmlFor="top-k-select" className="block text-xs font-medium text-slate-700">
                  Max Model Candidates (1–10)
                </label>
                <input
                  id="top-k-select"
                  type="number"
                  min={1}
                  max={10}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value || 5))}
                  className="mt-1 w-28 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-sm"
                />
              </div>
            ) : (
              <div>
                <p className="text-xs font-medium text-slate-700">
                  Select Candidate Medications to Screen
                </p>
                <div className="mt-1.5 flex flex-wrap gap-2">
                  {SYNTHETIC_INGREDIENT_OPTIONS.map((opt) => {
                    const selected = selectedCandidateIds.includes(opt.id);
                    return (
                      <label
                        key={opt.id}
                        className={`inline-flex cursor-pointer items-center gap-1 rounded-lg border px-2.5 py-1 text-xs ${
                          selected
                            ? 'border-teal-600 bg-teal-50 font-semibold text-teal-900'
                            : 'border-slate-200 bg-white text-slate-700'
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={selected}
                          onChange={() => toggleCandidateId(opt.id)}
                          className="sr-only"
                        />
                        #{opt.id} {opt.name}
                      </label>
                    );
                  })}
                </div>
              </div>
            )}

            <div>
              <label htmlFor="rule-source" className="block text-xs font-medium text-slate-700">
                Safety Reference Source
              </label>
              <select
                id="rule-source"
                value={ruleSourceMode}
                onChange={(e) => setRuleSourceMode(e.target.value)}
                className="mt-1 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-sm"
              >
                <option value="auto">Auto (Database &rarr; Synthetic Reference Fallback)</option>
                <option value="postgresql">Database Safety Rules Only</option>
                <option value="synthetic_reference">Synthetic Reference Rules</option>
              </select>
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            {mode === 'patient_specific' && (
              <button
                type="button"
                disabled={loading}
                onClick={handleGeneratePatientSupport}
                className="inline-flex items-center gap-2 rounded-xl bg-[#172554] px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-950 disabled:opacity-60"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`}
                  aria-hidden="true"
                />
                {loading ? 'Evaluating Patient Context...' : 'Evaluate Patient Medication Support'}
              </button>
            )}
            {mode !== 'safety_only' && (
              <button
                type="button"
                disabled={loading}
                onClick={handleRecommend}
                className={`rounded-xl px-4 py-2 text-sm font-semibold transition disabled:opacity-60 ${
                  mode === 'recommend'
                    ? 'bg-[#4f46e5] text-white shadow-sm shadow-indigo-600/20 hover:bg-indigo-700'
                    : 'border border-indigo-200 bg-white text-[#4f46e5] hover:bg-indigo-50'
                }`}
              >
                Review Medication Candidates
              </button>
            )}
            {mode === 'safety_only' && (
              <button
                type="button"
                disabled={loading}
                onClick={handleScreenOnly}
                className="rounded-xl bg-teal-600 px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:bg-teal-700 disabled:opacity-60"
              >
                {loading ? 'Screening...' : 'Run Safety Screen'}
              </button>
            )}
          </div>
        </div>
      </section>

      <ErrorAlert message={error} />
      {decisionSuccess && (
        <div className="flex items-center gap-2 rounded-xl border border-teal-200 bg-teal-50 px-4 py-3 text-xs font-semibold text-teal-900">
          <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{decisionSuccess}</span>
        </div>
      )}

      {/* Primary Patient-Centric Medication Candidates View (Sections B, C, D, E) */}
      {mode === 'patient_specific' ? (
        <section className="space-y-4">
          {!scopedAssessment ? (
            <div className="rounded-2xl border border-dashed border-slate-300 bg-[#f6f8fc]/60 p-8 text-center text-sm text-slate-600">
              Click <strong>Evaluate Patient Medication Support</strong> to analyze{' '}
              <span className="font-mono font-semibold">{patientKey}</span>&apos;s pre-index
              clinical history and generate patient-specific{' '}
              <strong>Screened Medication Candidates</strong> for clinician review.
            </div>
          ) : scopedCandidates.length === 0 ? (
            /* Section E: Explicit Empty / Unresolved State (Never falls back to global catalog) */
            <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-6 space-y-3">
              <div className="flex items-start gap-3">
                <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" aria-hidden="true" />
                <div>
                  <h3 className="text-base font-bold text-amber-950">
                    No patient-specific medication candidates could be established from the available
                    clinical information.
                  </h3>
                  <p className="mt-1 text-xs leading-relaxed text-amber-900">
                    {scopedAssessment.empty_state_reason ||
                      'Insufficient clinical context or no matching validated patient diagnoses/medications.'}
                  </p>
                </div>
              </div>
              {scopedAssessment.context_snapshot?.abnormal_observations?.length > 0 && (
                <div className="rounded-xl border border-amber-200 bg-white/80 p-3 text-xs text-slate-800">
                  <p className="font-semibold">Clinical Observations Evaluated:</p>
                  <ul className="mt-1 list-disc space-y-0.5 pl-4">
                    {scopedAssessment.context_snapshot.abnormal_observations.map((obs, i) => (
                      <li key={i}>{obs}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-base font-bold text-slate-900">
                    {scopedAssessment.output_label} ({scopedCandidates.length})
                  </h3>
                  <p className="text-xs text-slate-500">
                    Generated {formatLocalDateTime(scopedAssessment.created_at_utc)} for{' '}
                    <span className="font-mono">{scopedAssessment.patient_key}</span> &bull;{' '}
                    {scopedAssessment.counts_by_source?.model_supported ?? 0} Model-Supported &bull;{' '}
                    {scopedAssessment.counts_by_source?.evidence_supported ?? 0} Evidence-Supported
                  </p>
                </div>
                {!isClinician && (
                  <span className="inline-flex items-center gap-1.5 rounded-xl border border-amber-200 bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-950">
                    <Lock className="h-3.5 w-3.5" aria-hidden="true" />
                    Read-only ({user?.role}): Clinician account required for approval decisions
                  </span>
                )}
              </div>

              {/* Section B: Patient-Specific Candidate Cards */}
              <div className="space-y-4">
                {scopedCandidates.map((cand) => {
                  const safety = cand.safety_screening || {};
                  const isExpanded = Boolean(expandedEvidence[cand.patient_candidate_id]);
                  const decisionStatus =
                    cand.current_decision?.decision_status || 'Pending Review';

                  return (
                    <article
                      key={cand.patient_candidate_id}
                      className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs space-y-4"
                    >
                      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
                        <div className="space-y-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <h4 className="text-base font-bold text-[#172554]">
                              {cand.generic_name}
                            </h4>
                            <StatusBadge
                              status={
                                cand.candidate_source === 'model_supported' ? 'primary' : 'ok'
                              }
                            >
                              {cand.candidate_source === 'model_supported'
                                ? 'Model-Supported'
                                : 'Evidence-Supported'}
                            </StatusBadge>
                            <StatusBadge status={cand.safety_status || 'unresolved'}>
                              {SAFETY_STATUS_LABELS[cand.safety_status] || cand.safety_status}
                            </StatusBadge>
                            <StatusBadge status={DECISION_BADGE_MAP[decisionStatus] || 'primary'}>
                              Decision: {decisionStatus}
                            </StatusBadge>
                          </div>
                          <p className="text-xs text-slate-500">
                            Active Ingredient: <strong>{cand.active_ingredient}</strong> &bull;
                            Provenance: <span className="font-mono">{cand.model_provenance}</span>
                            {' '}&bull;{' '}
                            {cand.in_trained_model_vocab && cand.model_score !== null ? (
                              <span className="font-mono font-semibold text-[#4f46e5]">
                                Model Score: {Number(cand.model_score).toFixed(3)}
                              </span>
                            ) : (
                              <span className="font-mono text-slate-600">
                                Out-of-Vocab (model_score=null)
                              </span>
                            )}
                          </p>
                        </div>

                        {/* Section D: Clinician Decision Trigger */}
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            aria-expanded={isExpanded}
                            onClick={() =>
                              setExpandedEvidence((prev) => ({
                                ...prev,
                                [cand.patient_candidate_id]: !prev[cand.patient_candidate_id],
                              }))
                            }
                            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                          >
                            <FileSearch className="h-3.5 w-3.5" aria-hidden="true" />
                            View Regulatory Evidence
                            {isExpanded ? (
                              <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                            ) : (
                              <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                            )}
                          </button>

                          {isClinician && (
                            <button
                              type="button"
                              onClick={() => {
                                setDecisionError('');
                                setDecisionCandidate(cand);
                              }}
                              className="inline-flex items-center gap-1.5 rounded-xl bg-[#172554] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-950"
                            >
                              <ClipboardCheck className="h-3.5 w-3.5" aria-hidden="true" />
                              Review Decision
                            </button>
                          )}
                        </div>
                      </div>

                      {/* Patient-Specific Rationale & Safety Breakdown */}
                      <div className="grid gap-3 md:grid-cols-2 text-xs">
                        <div className="rounded-xl border border-indigo-100 bg-indigo-50/40 p-3.5 space-y-1.5">
                          <p className="font-semibold text-[#172554]">
                            Patient-Specific Consideration Rationale
                          </p>
                          <p className="leading-relaxed text-slate-700">{cand.patient_rationale}</p>
                          {cand.supporting_context?.matched_diagnoses?.length > 0 && (
                            <p className="text-[11px] text-slate-600">
                              Matched Patient Diagnoses:{' '}
                              <span className="font-mono font-semibold">
                                {cand.supporting_context.matched_diagnoses.join(', ')}
                              </span>
                            </p>
                          )}
                        </div>

                        <div className="rounded-xl border border-slate-200 bg-[#f6f8fc] p-3.5 space-y-1.5">
                          <p className="font-semibold text-slate-900">
                            Deterministic Patient Safety Screening ({safety.rule_source})
                          </p>
                          <p className="text-[11px] text-slate-700">
                            DDI: <strong>{safety.ddi_status}</strong> &bull; Contraindication:{' '}
                            <strong>{safety.contraindication_status}</strong> &bull; Allergy:{' '}
                            <strong>{safety.allergy_status}</strong>
                          </p>
                          {safety.explanation?.length > 0 && (
                            <ul className="list-disc space-y-0.5 pl-4 text-slate-700">
                              {safety.explanation.map((line, i) => (
                                <li key={i}>{line}</li>
                              ))}
                            </ul>
                          )}
                          {cand.missing_information?.length > 0 && (
                            <ul className="list-disc space-y-0.5 pl-4 text-amber-900">
                              {cand.missing_information.map((msg, i) => (
                                <li key={i}>{msg}</li>
                              ))}
                            </ul>
                          )}
                        </div>
                      </div>

                      {cand.current_decision && (
                        <div className="rounded-xl border border-teal-200 bg-teal-50/60 px-3.5 py-2.5 text-xs text-teal-950">
                          <strong>Latest Clinician Decision (Rev #{cand.current_decision.revision_number}):</strong>{' '}
                          {cand.current_decision.decision_status} by{' '}
                          {cand.current_decision.clinician_full_name} (@
                          {cand.current_decision.clinician_username}) &mdash;{' '}
                          {cand.current_decision.clinical_justification}
                        </div>
                      )}

                      {/* Section C: Collapsible View Regulatory Evidence (Collapsed by Default) */}
                      {isExpanded && (
                        <div className="rounded-xl border border-slate-200 bg-[#f6f8fc]/70 p-4 text-xs space-y-3">
                          <p className="font-bold text-slate-900">
                            Regulatory Evidence, Knowledge Graph &amp; Provenance Details
                          </p>

                          <div>
                            <p className="font-semibold text-slate-700">
                              Regulatory Approvals / Label Records ({cand.regulatory_evidence?.length || 0})
                            </p>
                            {cand.regulatory_evidence?.length > 0 ? (
                              <div className="mt-2 space-y-2">
                                {cand.regulatory_evidence.map((app) => (
                                  <div
                                    key={app.approval_id}
                                    className="rounded-lg border border-slate-200 bg-white p-3 space-y-1"
                                  >
                                    <div className="flex flex-wrap items-center justify-between gap-2">
                                      <div className="flex flex-wrap items-center gap-1.5">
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
                                        Approval Date: {app.approval_date || 'Unknown'} &bull;
                                        Retrieved: {formatUtcTimestamp(app.retrieved_at_utc) || '—'}
                                      </span>
                                    </div>
                                    {app.evidence_excerpt && (
                                      <p className="text-slate-700">{app.evidence_excerpt}</p>
                                    )}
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
                                ))}
                              </div>
                            ) : (
                              <p className="mt-1 text-slate-500">
                                {cand.is_synthetic
                                  ? 'No external FDA/CDSCO approval record attached (synthetic model vocabulary candidate).'
                                  : 'Regulatory evidence unresolved or unavailable for this candidate.'}
                              </p>
                            )}
                          </div>

                          <div>
                            <p className="font-semibold text-slate-700">
                              Knowledge Graph Relationships ({cand.kg_evidence?.length || 0})
                            </p>
                            {cand.kg_evidence?.length > 0 ? (
                              <div className="mt-1.5 flex flex-wrap gap-1.5">
                                {cand.kg_evidence.map((edge, idx) => (
                                  <span
                                    key={idx}
                                    className={`inline-flex flex-wrap items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] ${
                                      edge.is_synthetic
                                        ? 'border-amber-200 bg-amber-50 text-amber-950'
                                        : 'border-teal-200 bg-teal-50 text-teal-900'
                                    }`}
                                  >
                                    <span>
                                      <strong>{edge.relation_type}</strong>:{' '}
                                      {edge.target_node_label || `${edge.source} -> ${edge.target}`} (
                                      {edge.provenance_source})
                                    </span>
                                    {edge.evidence_url && (
                                      <OfficialSourceLink
                                        url={edge.evidence_url}
                                        sourceName={edge.provenance_source}
                                        label="Source"
                                        className="text-[10px]"
                                      />
                                    )}
                                  </span>
                                ))}
                              </div>
                            ) : (
                              <p className="mt-1 text-slate-500">No graph relationships recorded.</p>
                            )}
                          </div>
                        </div>
                      )}
                    </article>
                  );
                })}
              </div>

              <div className="flex items-start gap-2 rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-700">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[#4f46e5]" aria-hidden="true" />
                <span>
                  {scopedAssessment.clinical_notice} Clinician approval records clinical review only
                  and never triggers a prescription or medication order.
                </span>
              </div>
            </div>
          )}
        </section>
      ) : activeLegacyResult ? (
        <MedicationCandidatesView result={activeLegacyResult} />
      ) : (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-[#f6f8fc]/50 p-8 text-center text-sm text-slate-500">
          Run medication candidate ranking or direct safety screening to view{' '}
          <strong>Screened Medication Candidates</strong> categorized as Review Eligible, Flagged,
          and Unresolved.
        </div>
      )}

      <CandidateDecisionDialog
        candidate={
          decisionCandidate
            ? {
                ...decisionCandidate,
                safety_screening: decisionCandidate.safety_screening,
                evidence_completeness_status:
                  !decisionCandidate.in_trained_model_vocab &&
                  (!decisionCandidate.regulatory_evidence ||
                    decisionCandidate.regulatory_evidence.length === 0)
                    ? 'insufficient'
                    : 'complete',
              }
            : null
        }
        patientReference={patientKey}
        onClose={() => setDecisionCandidate(null)}
        onConfirmSubmit={handleSubmitDecision}
        submitting={decisionSubmitting}
        errorMessage={decisionError}
      />
    </div>
  );
}
