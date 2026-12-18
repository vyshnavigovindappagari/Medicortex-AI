import { useEffect, useMemo, useState } from 'react';
import { CheckCircle2, ClipboardCheck, Lock, RefreshCw, Save } from 'lucide-react';
import { formatApiError } from '../api/client';
import { decisionSupportService } from '../api/services';
import { useAuth } from '../context/AuthContext';
import { useClinicalSession } from '../context/ClinicalSessionContext';
import { formatLocalDateTime } from '../utils/dateUtils';
import { ErrorAlert } from './DisclaimerBanner';
import { StatusBadge } from './StatusBadge';

const RISK_REVIEW_OPTIONS = [
  'Pending Review',
  'Reviewed',
  'Requires Further Assessment',
];

const MED_DECISION_OPTIONS = [
  'Pending',
  'Accepted for Further Consideration',
  'Rejected',
  'Requires Further Investigation',
];

const REVIEW_OVERALL_STATUS_OPTIONS = [
  'Pending Review',
  'Completed',
  'Requires Further Assessment',
];

function buildInitialMedReviews(medicationCandidates, savedMedReviews = []) {
  const savedByKey = new Map();
  for (const item of savedMedReviews || []) {
    const k = item.candidate_ingredient_id ?? item.candidate_ingredient_name;
    savedByKey.set(String(k), item);
  }

  const allCandidates = [
    ...(medicationCandidates?.eligible_candidates || []),
    ...(medicationCandidates?.flagged_candidates || []),
    ...(medicationCandidates?.unresolved_candidates || []),
  ].sort((a, b) => Number(a.candidate_rank || 0) - Number(b.candidate_rank || 0));

  if (allCandidates.length === 0 && (savedMedReviews || []).length > 0) {
    return savedMedReviews;
  }

  return allCandidates.map((c) => {
    const key = String(c.candidate_ingredient_id ?? c.candidate_ingredient_name);
    const prev = savedByKey.get(key);
    return {
      candidate_ingredient_id: c.candidate_ingredient_id ?? null,
      candidate_ingredient_name:
        c.candidate_ingredient_name || `Ingredient #${c.candidate_ingredient_id}`,
      candidate_rank: c.candidate_rank ?? null,
      decision: prev?.decision || 'Pending',
      reason_comment: prev?.reason_comment || '',
    };
  });
}

export function ClinicianReviewSection({ assessmentId, medicationCandidates }) {
  const { user, hasRole } = useAuth();
  const {
    activePatientContext,
    lastClinicianReview,
    setLastClinicianReview,
  } = useClinicalSession();

  const canWriteReview = hasRole('clinician', 'admin');
  const patientIdentifier = activePatientContext?.patientIdentifier || 'session-patient-1';
  const subjectId = activePatientContext?.subjectId ?? null;

  const [riskReviewStatus, setRiskReviewStatus] = useState('Pending Review');
  const [overallReviewStatus, setOverallReviewStatus] = useState('Pending Review');
  const [medReviews, setMedReviews] = useState(() =>
    buildInitialMedReviews(medicationCandidates, [])
  );
  const [clinicalNotes, setClinicalNotes] = useState('');
  const [loadingExisting, setLoadingExisting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [successMsg, setSuccessMsg] = useState('');

  // Retrieve persisted review when reopening or switching assessment
  useEffect(() => {
    let cancelled = false;
    if (!assessmentId) {
      setMedReviews(buildInitialMedReviews(medicationCandidates, []));
      return undefined;
    }

    const loadReview = async () => {
      setLoadingExisting(true);
      setError('');
      try {
        const existing = await decisionSupportService.getReviewByAssessment(
          assessmentId,
          patientIdentifier
        );
        if (cancelled) return;
        setLastClinicianReview(existing);
        setRiskReviewStatus(existing.risk_review_status || 'Pending Review');
        setOverallReviewStatus(existing.review_status || 'Pending Review');
        setClinicalNotes(existing.clinical_review_notes || '');
        setMedReviews(
          buildInitialMedReviews(medicationCandidates, existing.medication_reviews || [])
        );
      } catch (err) {
        if (cancelled) return;
        if (err?.response?.status === 404) {
          setLastClinicianReview(null);
          setRiskReviewStatus('Pending Review');
          setOverallReviewStatus('Pending Review');
          setClinicalNotes('');
          setMedReviews(buildInitialMedReviews(medicationCandidates, []));
        } else {
          setError(formatApiError(err, 'Unable to load existing clinician review.'));
        }
      } finally {
        if (!cancelled) setLoadingExisting(false);
      }
    };

    void loadReview();
    return () => {
      cancelled = true;
    };
  }, [assessmentId, patientIdentifier, medicationCandidates, setLastClinicianReview]);

  const handleMedFieldChange = (index, field, value) => {
    setSuccessMsg('');
    setMedReviews((prev) =>
      prev.map((item, idx) => (idx === index ? { ...item, [field]: value } : item))
    );
  };

  const handleSaveOrUpdate = async (e) => {
    e.preventDefault();
    if (!assessmentId || !canWriteReview || saving) return;
    setError('');
    setSuccessMsg('');
    setSaving(true);
    try {
      let saved;
      if (lastClinicianReview?.review_id) {
        saved = await decisionSupportService.updateReview(lastClinicianReview.review_id, {
          risk_review_status: riskReviewStatus,
          medication_reviews: medReviews,
          clinical_review_notes: clinicalNotes,
          review_status: overallReviewStatus,
        });
        setSuccessMsg('Clinician review updated in PostgreSQL audit log.');
      } else {
        saved = await decisionSupportService.createReview({
          patient_identifier: patientIdentifier,
          subject_id: subjectId,
          assessment_identifier: assessmentId,
          risk_review_status: riskReviewStatus,
          medication_reviews: medReviews,
          clinical_review_notes: clinicalNotes,
          review_status: overallReviewStatus,
          is_synthetic_context: true,
        });
        setSuccessMsg('Clinician review saved to PostgreSQL.');
      }
      setLastClinicianReview(saved);
    } catch (err) {
      setError(formatApiError(err, 'Failed to persist clinician review.'));
    } finally {
      setSaving(false);
    }
  };

  const metadataClinician = useMemo(() => {
    if (lastClinicianReview) {
      return `${lastClinicianReview.clinician_full_name} (@${lastClinicianReview.clinician_username}, ${lastClinicianReview.clinician_role})`;
    }
    if (user) {
      return `${user.full_name || user.username} (@${user.username}, ${user.role})`;
    }
    return 'Authenticated session';
  }, [lastClinicianReview, user]);

  return (
    <section
      aria-labelledby="clinician-review-heading"
      className="space-y-5 rounded-2xl border border-indigo-200/80 bg-white p-6 shadow-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
        <div>
          <h3
            id="clinician-review-heading"
            className="flex items-center gap-2 text-lg font-bold text-[#172554]"
          >
            <ClipboardCheck className="h-5 w-5 text-[#4f46e5]" aria-hidden="true" />
            Clinician Review
          </h3>
          <p className="mt-0.5 text-xs text-slate-600">
            Record auditable clinician decisions for the risk assessment and screened medication
            candidates. Acceptance never triggers an automatic prescription or treatment order.
          </p>
        </div>
        <StatusBadge
          status={
            overallReviewStatus === 'Completed'
              ? 'ok'
              : overallReviewStatus === 'Requires Further Assessment'
                ? 'warn'
                : 'primary'
          }
        >
          {lastClinicianReview ? `Saved Review (#${lastClinicianReview.review_id})` : 'Pending Review'}
        </StatusBadge>
      </div>

      {/* Review Metadata Bar */}
      <dl className="grid gap-3 rounded-xl border border-slate-200/80 bg-[#f6f8fc] p-4 text-xs sm:grid-cols-2 lg:grid-cols-5">
        <div>
          <dt className="font-medium text-slate-500">Clinician Identifier</dt>
          <dd className="mt-0.5 font-semibold text-slate-900">{metadataClinician}</dd>
        </div>
        <div>
          <dt className="font-medium text-slate-500">Patient Identifier</dt>
          <dd className="mt-0.5 font-mono font-semibold text-slate-900">{patientIdentifier}</dd>
        </div>
        <div>
          <dt className="font-medium text-slate-500">Assessment Identifier</dt>
          <dd className="mt-0.5 font-mono font-semibold text-slate-900">
            {assessmentId || 'Run assessment first'}
          </dd>
        </div>
        <div>
          <dt className="font-medium text-slate-500">Review Date &amp; Time</dt>
          <dd className="mt-0.5 font-mono text-slate-700">
            {lastClinicianReview?.updated_at
              ? formatLocalDateTime(lastClinicianReview.updated_at)
              : 'Not yet persisted'}
          </dd>
        </div>
        <div>
          <dt className="font-medium text-slate-500">Review Status</dt>
          <dd className="mt-0.5 font-semibold text-[#4f46e5]">{overallReviewStatus}</dd>
        </div>
      </dl>

      {!canWriteReview && (
        <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-950">
          <Lock className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
          <span>
            Read-only preview: Researcher accounts can inspect saved reviews, while only
            authenticated Clinician or Administrator accounts can save or update clinical reviews.
          </span>
        </div>
      )}

      <ErrorAlert message={error} />
      {successMsg && (
        <div className="flex items-center gap-2 rounded-xl border border-teal-200 bg-teal-50 px-4 py-2.5 text-xs font-semibold text-teal-900">
          <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{successMsg}</span>
        </div>
      )}

      {loadingExisting ? (
        <p className="flex items-center gap-2 text-xs text-slate-500">
          <RefreshCw className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
          Checking saved review for assessment {assessmentId}...
        </p>
      ) : (
        <form onSubmit={handleSaveOrUpdate} className="space-y-5">
          {/* Risk Assessment Review + Overall Review Status */}
          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label
                htmlFor="risk-assessment-review"
                className="block text-xs font-semibold text-slate-800"
              >
                Risk Assessment Review
              </label>
              <select
                id="risk-assessment-review"
                value={riskReviewStatus}
                disabled={!canWriteReview}
                onChange={(e) => {
                  setSuccessMsg('');
                  setRiskReviewStatus(e.target.value);
                }}
                className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none disabled:bg-slate-100"
              >
                {RISK_REVIEW_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="overall-review-status"
                className="block text-xs font-semibold text-slate-800"
              >
                Overall Review Status
              </label>
              <select
                id="overall-review-status"
                value={overallReviewStatus}
                disabled={!canWriteReview}
                onChange={(e) => {
                  setSuccessMsg('');
                  setOverallReviewStatus(e.target.value);
                }}
                className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none disabled:bg-slate-100"
              >
                {REVIEW_OVERALL_STATUS_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Medication Candidate Review */}
          <div className="space-y-2.5">
            <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-700">
              Medication Candidate Review ({medReviews.length})
            </h4>
            {medReviews.length === 0 ? (
              <p className="rounded-xl border border-dashed border-slate-200 bg-[#f6f8fc]/70 p-4 text-xs text-slate-500">
                No medication candidates are present in this assessment.
              </p>
            ) : (
              <div className="space-y-3">
                {medReviews.map((item, idx) => (
                  <div
                    key={`${item.candidate_ingredient_id || item.candidate_ingredient_name}-${idx}`}
                    className="grid gap-3 rounded-xl border border-slate-200 bg-[#f6f8fc]/60 p-3.5 sm:grid-cols-12 sm:items-center"
                  >
                    <div className="sm:col-span-4">
                      <p className="text-xs font-bold text-slate-900">
                        {item.candidate_rank ? `#${item.candidate_rank} ` : ''}
                        {item.candidate_ingredient_name}
                      </p>
                      {item.candidate_ingredient_id && (
                        <p className="font-mono text-[10px] text-slate-500">
                          Ingredient ID: {item.candidate_ingredient_id}
                        </p>
                      )}
                    </div>

                    <div className="sm:col-span-4">
                      <label
                        htmlFor={`med-decision-${idx}`}
                        className="block text-[11px] font-medium text-slate-600"
                      >
                        Clinician Decision
                      </label>
                      <select
                        id={`med-decision-${idx}`}
                        value={item.decision}
                        disabled={!canWriteReview}
                        onChange={(e) => handleMedFieldChange(idx, 'decision', e.target.value)}
                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs disabled:bg-slate-100"
                      >
                        {MED_DECISION_OPTIONS.map((opt) => (
                          <option key={opt} value={opt}>
                            {opt}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="sm:col-span-4">
                      <label
                        htmlFor={`med-comment-${idx}`}
                        className="block text-[11px] font-medium text-slate-600"
                      >
                        Reason / Comment
                      </label>
                      <input
                        id={`med-comment-${idx}`}
                        type="text"
                        value={item.reason_comment}
                        disabled={!canWriteReview}
                        onChange={(e) =>
                          handleMedFieldChange(idx, 'reason_comment', e.target.value)
                        }
                        placeholder="Optional rationale or follow-up note..."
                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs disabled:bg-slate-100"
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Clinical Review Notes */}
          <div>
            <label
              htmlFor="clinical-review-notes"
              className="block text-xs font-semibold text-slate-800"
            >
              Clinical Review Notes
            </label>
            <textarea
              id="clinical-review-notes"
              rows={3}
              value={clinicalNotes}
              disabled={!canWriteReview}
              onChange={(e) => {
                setSuccessMsg('');
                setClinicalNotes(e.target.value);
              }}
              placeholder="Document clinical observations, monitoring plans, or reasons for further assessment..."
              className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs text-slate-800 focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none disabled:bg-slate-100"
            />
          </div>

          {/* Required Non-Prescribing Disclaimer */}
          <div className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs font-medium text-slate-700">
            This system supports clinical decision-making and does not replace professional clinical
            judgment. Clinician review acceptance is an assessment record only and never authorizes
            an automatic prescription, medication order, or treatment.
          </div>

          {canWriteReview && (
            <div className="flex flex-wrap items-center justify-end gap-2">
              <button
                type="submit"
                disabled={!assessmentId || saving}
                className="inline-flex items-center gap-2 rounded-xl bg-[#4f46e5] px-5 py-2.5 text-xs font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700 disabled:opacity-60"
              >
                <Save className="h-4 w-4" aria-hidden="true" />
                {saving
                  ? 'Saving...'
                  : lastClinicianReview?.review_id
                    ? 'Update Review'
                    : 'Save Review'}
              </button>
            </div>
          )}
        </form>
      )}
    </section>
  );
}
