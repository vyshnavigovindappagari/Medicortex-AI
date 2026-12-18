import { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowRight,
  HeartPulse,
  Lightbulb,
  Pill,
  ShieldCheck,
  UserCheck,
} from 'lucide-react';
import { formatApiError } from '../api/client';
import { decisionSupportService } from '../api/services';
import { ClinicianReviewSection } from '../components/ClinicianReviewSection';
import { ErrorAlert, MissingInfoAlert } from '../components/DisclaimerBanner';
import { StatusBadge } from '../components/StatusBadge';
import { useClinicalSession } from '../context/ClinicalSessionContext';
import { formatPct, getRiskTier } from '../utils/clinicalDefaults';
import { formatLocalDateTime } from '../utils/dateUtils';
import { describeFeatureTerm } from '../utils/featureLabels';

const MED_STATUS_LABEL = {
  eligible: 'Review Eligible',
  flagged_excluded_severe: 'Flagged',
  flagged_caution: 'Flagged',
  unresolved: 'Unresolved',
};

const MED_BADGE_KEY = {
  eligible: 'eligible',
  flagged_excluded_severe: 'flagged',
  flagged_caution: 'flagged',
  unresolved: 'unresolved',
};

function RiskSummaryCard({ title, item }) {
  if (!item) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-200 bg-white p-5 text-xs text-slate-500">
        <p className="font-semibold text-slate-700">{title}</p>
        <p className="mt-1">Not included in the current assessment selection.</p>
      </div>
    );
  }
  const tier = getRiskTier(item.calibrated_probability);
  return (
    <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
        <h4 className="text-sm font-bold text-slate-900">{title}</h4>
        <span className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${tier.badgeClass}`}>
          {tier.label}
        </span>
      </div>
      <div className="mt-3 flex items-baseline justify-between">
        <div>
          <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
            Calibrated Risk Summary
          </p>
          <p className="tabular-nums mt-0.5 text-3xl font-bold text-[#4f46e5]">
            {formatPct(item.calibrated_probability)}
          </p>
        </div>
        <div className="text-right text-[11px] text-slate-500">
          <p>Calibration: {item.calibration_method}</p>
          <p>{item.missing_note_fallback_used ? 'Structured inputs only' : 'Structured + Note'}</p>
        </div>
      </div>
      {item.late_fusion_explanation?.summary && (
        <p className="mt-3 rounded-xl bg-[#f6f8fc] p-3 text-xs leading-relaxed text-slate-700">
          {item.late_fusion_explanation.summary}
        </p>
      )}
    </div>
  );
}

export function UnifiedCdssPage() {
  const {
    activePatientContext,
    currentAssessmentId,
    patientDraft,
    getSanitizedPayload,
    lastUnifiedResult,
    recordUnifiedResult,
  } = useClinicalSession();

  const [riskTask, setRiskTask] = useState('both');
  const [topKMeds, setTopKMeds] = useState(5);
  const [ruleSourceMode, setRuleSourceMode] = useState('auto');
  const [loading, setLoading] = useState(false);
  const submitGuardRef = useRef(false);
  const [error, setError] = useState('');

  const handleAssess = async () => {
    if (submitGuardRef.current || loading) return;
    submitGuardRef.current = true;
    setError('');
    setLoading(true);
    try {
      const patient = getSanitizedPayload();
      const res = await decisionSupportService.assess({
        risk_task: riskTask,
        top_k_medications: Number(topKMeds),
        shap_top_k: 10,
        ig_n_steps: 8,
        gnn_epochs: 20,
        rule_source_mode: ruleSourceMode,
        patient,
      });
      recordUnifiedResult(res);
    } catch (err) {
      setError(formatApiError(err, 'Clinical decision support evaluation failed.'));
    } finally {
      setLoading(false);
      submitGuardRef.current = false;
    }
  };

  const meds = lastUnifiedResult?.medication_candidates || {};
  const eligible = meds.eligible_candidates || [];
  const flagged = meds.flagged_candidates || [];
  const unresolved = meds.unresolved_candidates || [];
  const allCandidates = [...eligible, ...flagged, ...unresolved].sort(
    (a, b) => Number(a.candidate_rank || 0) - Number(b.candidate_rank || 0)
  );
  const safetyConcerns = meds.clinician_review_summary?.safety_concerns || [];

  const mortalityShap =
    lastUnifiedResult?.risk_prediction_explanations?.mortality?.structured_shap ||
    lastUnifiedResult?.risk_prediction_explanations?.readmission_30d?.structured_shap;
  const topShapFactors = (mortalityShap?.top_contributing_features || []).slice(0, 3);
  const gnnEvidence = lastUnifiedResult?.medication_ranking_explanations?.model_evidence;
  const gnnEdges = gnnEvidence?.top_graph_relationships || [];

  const activeAssessmentId =
    lastUnifiedResult?.assessment_id || currentAssessmentId || null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-wider text-indigo-600">
            Clinical Intelligence / Decision Support
          </p>
          <h2 className="mt-0.5 text-xl font-bold tracking-tight text-slate-900">
            Integrated Clinical Decision Support
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Concise patient-level integrated summary of risk predictions, screened medication
            candidates, key explainability findings, safety warnings, and clinician review.
          </p>
        </div>
        <Link
          to="/assessment"
          className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
        >
          Adjust Patient Inputs
        </Link>
      </div>

      {/* Assessment Execution Controls */}
      <section className="rounded-2xl border border-slate-200/80 bg-[#f6f8fc]/70 p-5">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4">
            <div>
              <label htmlFor="cdss-task" className="block text-xs font-medium text-slate-700">
                Risk Outcomes
              </label>
              <select
                id="cdss-task"
                value={riskTask}
                onChange={(e) => setRiskTask(e.target.value)}
                className="mt-1 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-sm"
              >
                <option value="both">Both (Mortality + Readmission)</option>
                <option value="mortality">In-Hospital Mortality (24h)</option>
                <option value="readmission_30d">30-Day Readmission</option>
              </select>
            </div>

            <div>
              <label htmlFor="cdss-topk" className="block text-xs font-medium text-slate-700">
                Medication Candidates (Max)
              </label>
              <input
                id="cdss-topk"
                type="number"
                min={1}
                max={20}
                value={topKMeds}
                onChange={(e) => setTopKMeds(Number(e.target.value || 5))}
                className="mt-1 w-24 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-sm"
              />
            </div>

            <div>
              <label htmlFor="cdss-rules" className="block text-xs font-medium text-slate-700">
                Safety Rules Source
              </label>
              <select
                id="cdss-rules"
                value={ruleSourceMode}
                onChange={(e) => setRuleSourceMode(e.target.value)}
                className="mt-1 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-sm"
              >
                <option value="auto">Auto (Database + Fallback)</option>
                <option value="postgresql">Database Only</option>
                <option value="synthetic_reference">Synthetic Reference Rules</option>
              </select>
            </div>
          </div>

          <button
            type="button"
            disabled={loading}
            onClick={handleAssess}
            className="inline-flex items-center gap-2 rounded-xl bg-[#4f46e5] px-5 py-2.5 text-sm font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700 disabled:opacity-60"
          >
            <ShieldCheck className="h-4 w-4" aria-hidden="true" />
            {loading ? 'Generating Assessment...' : 'Run Decision Support Assessment'}
          </button>
        </div>
      </section>

      <ErrorAlert message={error} />

      {/* 1. Patient Information Summary (Always Visible for Active Session Context) */}
      <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <UserCheck className="h-4 w-4 text-[#4f46e5]" aria-hidden="true" />
            Patient Information Summary
          </h3>
          {activeAssessmentId && (
            <span className="rounded-md bg-indigo-50 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-800">
              Assessment ID: {activeAssessmentId}
            </span>
          )}
        </div>
        <dl className="mt-3 grid gap-3 text-xs sm:grid-cols-3 lg:grid-cols-6">
          <div className="rounded-xl bg-[#f6f8fc] p-3">
            <dt className="text-slate-500">Patient Identifier</dt>
            <dd className="mt-0.5 font-mono font-semibold text-slate-900">
              {activePatientContext?.patientIdentifier || 'session-patient-1'}
            </dd>
          </div>
          <div className="rounded-xl bg-[#f6f8fc] p-3">
            <dt className="text-slate-500">Age / Gender</dt>
            <dd className="mt-0.5 font-semibold text-slate-900">
              {patientDraft?.age_at_admission ?? 'N/A'} yrs &bull; {patientDraft?.gender || 'N/A'}
            </dd>
          </div>
          <div className="rounded-xl bg-[#f6f8fc] p-3">
            <dt className="text-slate-500">ICU Exposure</dt>
            <dd className="mt-0.5 font-semibold text-slate-900">
              {patientDraft?.has_icu_stay
                ? `Yes (${patientDraft.icu_stay_count || 1})`
                : 'No ICU stay'}
            </dd>
          </div>
          <div className="rounded-xl bg-[#f6f8fc] p-3">
            <dt className="text-slate-500">Pre-Index Diagnoses</dt>
            <dd className="mt-0.5 font-semibold text-slate-900">
              {(patientDraft?.pre_index_diagnoses || []).length} recorded
            </dd>
          </div>
          <div className="rounded-xl bg-[#f6f8fc] p-3">
            <dt className="text-slate-500">Active Medications</dt>
            <dd className="mt-0.5 font-semibold text-slate-900">
              {(patientDraft?.active_ingredient_ids || []).length} checked
            </dd>
          </div>
          <div className="rounded-xl bg-[#f6f8fc] p-3">
            <dt className="text-slate-500">Clinical Note</dt>
            <dd className="mt-0.5 font-semibold text-slate-900">
              {patientDraft?.clinical_note_text?.trim() ? 'Provided (pre-index)' : 'Not provided'}
            </dd>
          </div>
        </dl>
      </section>

      {lastUnifiedResult ? (
        <div className="space-y-6">
          {/* Quick Navigation Preserving Patient & Assessment Context */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-indigo-200/80 bg-indigo-50/50 p-4">
            <div className="text-xs text-slate-700">
              <p className="font-semibold text-[#172554]">
                Explore Dedicated Model, Safety &amp; Explanation Pages
              </p>
              <p className="text-slate-600">
                Generated {formatLocalDateTime(lastUnifiedResult.generated_at_utc)}. Navigating
                preserves your active patient profile and assessment results.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <Link
                to="/risk"
                className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-200 bg-white px-3.5 py-2 text-xs font-semibold text-[#4f46e5] shadow-xs transition hover:bg-indigo-50"
              >
                <HeartPulse className="h-3.5 w-3.5" aria-hidden="true" />
                View Detailed Risk Prediction
                <ArrowRight className="h-3 w-3" aria-hidden="true" />
              </Link>
              <Link
                to="/medications"
                className="inline-flex items-center gap-1.5 rounded-xl border border-teal-200 bg-white px-3.5 py-2 text-xs font-semibold text-teal-800 shadow-xs transition hover:bg-teal-50"
              >
                <Pill className="h-3.5 w-3.5" aria-hidden="true" />
                View Medication Decision Support
                <ArrowRight className="h-3 w-3" aria-hidden="true" />
              </Link>
              <Link
                to="/xai"
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 shadow-xs transition hover:bg-slate-50"
              >
                <Lightbulb className="h-3.5 w-3.5" aria-hidden="true" />
                View Explainable AI
                <ArrowRight className="h-3 w-3" aria-hidden="true" />
              </Link>
            </div>
          </div>

          {/* 2 & 3. In-Hospital Mortality & 30-Day Readmission Risk Summaries */}
          <section className="grid gap-4 md:grid-cols-2">
            <RiskSummaryCard
              title="In-Hospital Mortality Risk Summary (24h)"
              item={lastUnifiedResult.risk_assessment?.mortality}
            />
            <RiskSummaryCard
              title="30-Day Readmission Risk Summary"
              item={lastUnifiedResult.risk_assessment?.readmission_30d}
            />
          </section>

          {/* 4. Medication Candidate & Safety Screening Summary */}
          <section className="space-y-4 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
              <div>
                <h3 className="text-base font-bold text-slate-900">
                  Medication Candidate &amp; Safety Screening Summary
                </h3>
                <p className="text-xs text-slate-500">
                  {lastUnifiedResult.output_label || 'Medication Candidates (For Clinician Review)'}{' '}
                  &bull; Inspect full 9-column screening details on Medication Decision Support.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <StatusBadge status="eligible">Review Eligible: {eligible.length}</StatusBadge>
                <StatusBadge status="flagged">Flagged: {flagged.length}</StatusBadge>
                <StatusBadge status="unresolved">Unresolved: {unresolved.length}</StatusBadge>
              </div>
            </div>

            {allCandidates.length === 0 ? (
              <p className="text-xs text-slate-500">
                No medication candidates were returned for this assessment.
              </p>
            ) : (
              <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                {allCandidates.slice(0, 6).map((c, idx) => (
                  <div
                    key={`${c.candidate_ingredient_id || idx}-${c.candidate_rank}`}
                    className="flex items-center justify-between gap-2 rounded-xl border border-slate-200/80 bg-[#f6f8fc]/70 px-3.5 py-2.5 text-xs"
                  >
                    <div className="min-w-0">
                      <p className="truncate font-semibold text-slate-900">
                        #{c.candidate_rank} {c.candidate_ingredient_name}
                      </p>
                      <p className="text-[11px] text-slate-500">
                        Severity: {c.severity || 'None triggered'}
                      </p>
                    </div>
                    <StatusBadge
                      status={MED_BADGE_KEY[c.final_eligibility_decision] || 'unresolved'}
                    >
                      {MED_STATUS_LABEL[c.final_eligibility_decision] || 'Unresolved'}
                    </StatusBadge>
                  </div>
                ))}
              </div>
            )}
          </section>

          {/* 5. Key Explainability Findings */}
          <section className="space-y-3 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
            <div className="border-b border-slate-100 pb-3">
              <h3 className="text-base font-bold text-slate-900">Key Explainability Findings</h3>
              <p className="text-xs text-slate-500">
                Concise highlights across structured features, clinical text, and medication graph
                relationships. Full interactive charts and subgraphs live on Explainable AI.
              </p>
            </div>

            {lastUnifiedResult.unified_narrative_summary?.executive_summary && (
              <p className="rounded-xl bg-[#f6f8fc] p-3.5 text-xs leading-relaxed text-slate-700">
                {lastUnifiedResult.unified_narrative_summary.executive_summary}
              </p>
            )}

            <div className="grid gap-3 md:grid-cols-3 text-xs">
              <div className="rounded-xl border border-slate-200/80 p-3.5">
                <p className="font-semibold text-slate-900">Top Structured Risk Drivers (TreeSHAP)</p>
                {topShapFactors.length > 0 ? (
                  <ul className="mt-1.5 space-y-1 text-slate-700">
                    {topShapFactors.map((f, idx) => (
                      <li key={idx}>
                        <strong>{describeFeatureTerm(f.feature_name).label}</strong>:{' '}
                        <span className="font-mono">
                          {Number(f.shap_value) >= 0 ? '+' : ''}
                          {Number(f.shap_value).toFixed(3)}
                        </span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-1 text-slate-500">Open Explainable AI to inspect TreeSHAP factors.</p>
                )}
              </div>

              <div className="rounded-xl border border-slate-200/80 p-3.5">
                <p className="font-semibold text-slate-900">Clinical Note Attribution (IG)</p>
                <p className="mt-1.5 leading-relaxed text-slate-700">
                  {lastUnifiedResult.risk_prediction_explanations?.mortality
                    ?.clinical_note_integrated_gradients?.narrative?.summary ||
                    'Open Explainable AI to inspect token-level Integrated Gradients highlights.'}
                </p>
              </div>

              <div className="rounded-xl border border-slate-200/80 p-3.5">
                <p className="font-semibold text-slate-900">Medication Graph Evidence (GNN)</p>
                {gnnEvidence ? (
                  <p className="mt-1.5 leading-relaxed text-slate-700">
                    Top candidate <strong>{gnnEvidence.target_ingredient_name}</strong> linked via{' '}
                    {gnnEdges.length} graph relationship(s).
                  </p>
                ) : (
                  <p className="mt-1.5 text-slate-500">
                    Open Explainable AI to inspect patient–diagnosis–medication subgraphs.
                  </p>
                )}
              </div>
            </div>
          </section>

          {/* 6. Important Clinical & Safety Warnings */}
          <section className="space-y-3 rounded-2xl border border-amber-200/80 bg-amber-50/40 p-5">
            <h3 className="flex items-center gap-2 text-sm font-bold text-amber-950">
              <AlertTriangle className="h-4 w-4 text-amber-700" aria-hidden="true" />
              Important Clinical &amp; Safety Warnings
            </h3>
            <p className="text-xs leading-relaxed text-slate-700">
              {lastUnifiedResult.decision_support_disclaimer}
            </p>
            {safetyConcerns.length > 0 && (
              <ul className="list-disc space-y-1 pl-4 text-xs text-rose-900">
                {safetyConcerns.map((c, idx) => (
                  <li key={idx}>{c}</li>
                ))}
              </ul>
            )}
            <MissingInfoAlert warnings={lastUnifiedResult.missing_information_warnings || []} />
          </section>

          {/* 7. Clinician Review Section (Persisted to PostgreSQL) */}
          <ClinicianReviewSection
            assessmentId={activeAssessmentId}
            medicationCandidates={lastUnifiedResult.medication_candidates}
          />
        </div>
      ) : (
        <div className="space-y-6">
          <div className="rounded-2xl border border-dashed border-slate-300 bg-[#f6f8fc]/50 p-8 text-center text-sm text-slate-500">
            Run the integrated decision support assessment to view the patient summary, mortality and
            readmission risk summaries, medication screening summary, explainability findings, and
            clinician review workflow.
          </div>

          <div className="flex flex-wrap justify-center gap-2">
            <Link
              to="/risk"
              className="rounded-xl border border-indigo-200 bg-white px-3.5 py-2 text-xs font-semibold text-[#4f46e5] hover:bg-indigo-50"
            >
              View Detailed Risk Prediction
            </Link>
            <Link
              to="/medications"
              className="rounded-xl border border-teal-200 bg-white px-3.5 py-2 text-xs font-semibold text-teal-800 hover:bg-teal-50"
            >
              View Medication Decision Support
            </Link>
            <Link
              to="/xai"
              className="rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50"
            >
              View Explainable AI
            </Link>
          </div>
        </div>
      )}
    </div>
  );
}
