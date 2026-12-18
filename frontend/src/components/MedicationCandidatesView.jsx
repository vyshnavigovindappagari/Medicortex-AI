import { useEffect, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  HelpCircle,
  ShieldAlert,
  X,
} from 'lucide-react';
import { MissingInfoAlert } from './DisclaimerBanner';
import { StatusBadge } from './StatusBadge';

const SAFETY_CHECK_LABELS = {
  not_found: 'No rule triggered',
  flagged: 'Rule triggered',
  unresolved: 'Missing clinical data',
};

const OVERALL_STATUS_LABELS = {
  eligible: 'Review Eligible',
  flagged_excluded_severe: 'Flagged',
  flagged_caution: 'Flagged',
  unresolved: 'Unresolved',
};

const SAFETY_SOURCE_LABELS = {
  postgresql_safety_orm: 'PostgreSQL Safety Rules',
  synthetic_reference_csv: 'Synthetic Reference CSV Fixtures',
  synthetic_reference_fixtures: 'Synthetic Reference CSV Fixtures',
  unavailable: 'Safety Rule Source Unavailable',
};

const EXPLANATION_STATUS_LABELS = {
  available: 'Graph Evidence Available',
  baseline_embedding_only: 'Baseline Profile Only',
  unavailable_direct_screening: 'Direct Safety Check (Unranked)',
};

function resolveOverallCategory(cand) {
  if (cand.final_eligibility_decision === 'eligible' || cand.is_eligible) {
    return 'eligible';
  }
  if (
    cand.final_eligibility_decision === 'flagged_excluded_severe' ||
    cand.final_eligibility_decision === 'flagged_caution'
  ) {
    return 'flagged';
  }
  return 'unresolved';
}

function CandidateDetailsModal({ candidate, result, onClose }) {
  useEffect(() => {
    if (!candidate) return undefined;
    const handleKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', handleKey);
    return () => document.removeEventListener('keydown', handleKey);
  }, [candidate, onClose]);

  if (!candidate) return null;

  const overallLabel =
    OVERALL_STATUS_LABELS[candidate.final_eligibility_decision] || 'Unresolved';
  const category = resolveOverallCategory(candidate);
  const badgeKey =
    category === 'eligible' ? 'eligible' : category === 'flagged' ? 'flagged' : 'unresolved';

  const allergyStatus = candidate.allergy_status || 'not_found';
  const ddiDetails = candidate.ddi_details || [];
  const contraDetails = candidate.contraindication_details || [];
  const allergyDetails = candidate.allergy_details || [];
  const missingInfo = candidate.missing_clinical_information || [];
  const safetyFactors = candidate.patient_specific_safety_factors || [];
  const ruleVersions =
    candidate.rule_source_versions?.length > 0
      ? candidate.rule_source_versions.join(', ')
      : candidate.is_synthetic_rules
        ? 'SYNTHETIC_TEST_FIXTURE_V1'
        : 'postgresql_safety_schema';
  const provenanceLabel =
    SAFETY_SOURCE_LABELS[candidate.rule_source || result?.safety_rule_source] ||
    (candidate.is_synthetic_rules
      ? 'Synthetic Reference Data Fixtures'
      : 'Real PostgreSQL Reference Rules');

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="candidate-modal-title"
        onClick={(e) => e.stopPropagation()}
        className="max-h-[90vh] w-full max-w-3xl overflow-y-auto rounded-2xl border border-slate-200 bg-white p-6 shadow-2xl"
      >
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded-lg bg-[#172554] px-2.5 py-0.5 font-mono text-xs font-semibold text-white">
                Rank #{candidate.candidate_rank}
              </span>
              <h4 id="candidate-modal-title" className="text-lg font-bold text-slate-900">
                {candidate.candidate_ingredient_name ||
                  `Ingredient #${candidate.candidate_ingredient_id}`}
              </h4>
              <StatusBadge status={badgeKey}>{overallLabel}</StatusBadge>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              {candidate.clinician_review_status ||
                (category === 'eligible'
                  ? 'Eligible for Clinician Review (no relevant safety rule triggered in available coverage)'
                  : category === 'flagged'
                    ? 'Flagged — potential clinical safety concern detected'
                    : 'Unresolved — missing clinical context or incomplete coverage')}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close candidate details"
            className="rounded-xl border border-slate-200 p-1.5 text-slate-500 transition hover:bg-slate-100 hover:text-slate-800"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="mt-4 space-y-4 text-xs text-slate-700">
          {/* Status Overview Grid */}
          <div className="grid gap-3 sm:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-[#f6f8fc] p-3">
              <p className="text-[11px] font-medium text-slate-500">Severity</p>
              <p className="mt-1 font-semibold uppercase text-slate-900">
                {candidate.severity || 'None triggered'}
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-[#f6f8fc] p-3">
              <p className="text-[11px] font-medium text-slate-500">DDI Check</p>
              <div className="mt-1">
                <StatusBadge status={candidate.ddi_status}>
                  {SAFETY_CHECK_LABELS[candidate.ddi_status] || candidate.ddi_status}
                </StatusBadge>
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-[#f6f8fc] p-3">
              <p className="text-[11px] font-medium text-slate-500">Contraindication</p>
              <div className="mt-1">
                <StatusBadge status={candidate.contraindication_status}>
                  {SAFETY_CHECK_LABELS[candidate.contraindication_status] ||
                    candidate.contraindication_status}
                </StatusBadge>
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-[#f6f8fc] p-3">
              <p className="text-[11px] font-medium text-slate-500">Allergy Check</p>
              <div className="mt-1">
                <StatusBadge status={allergyStatus}>
                  {SAFETY_CHECK_LABELS[allergyStatus] || allergyStatus}
                </StatusBadge>
              </div>
            </div>
          </div>

          {/* DDI Details */}
          <div className="rounded-xl border border-slate-200 p-4">
            <p className="font-semibold text-slate-900">Drug–Drug Interaction Details</p>
            {ddiDetails.length > 0 ? (
              <ul className="mt-2 space-y-1.5">
                {ddiDetails.map((d, i) => (
                  <li key={i} className="rounded-lg border border-rose-200 bg-rose-50/70 p-2.5 text-rose-950">
                    <span className="font-mono font-semibold">{d.rule_id}</span> ({d.severity}) with{' '}
                    <strong>{d.interacting_ingredient_name}</strong>: {d.description}
                  </li>
                ))}
              </ul>
            ) : candidate.interacting_ingredients?.length > 0 ? (
              <p className="mt-1.5 text-rose-800">
                Interacting Medications: {candidate.interacting_ingredients.join(', ')}
              </p>
            ) : (
              <p className="mt-1 text-slate-600">
                {candidate.ddi_disclaimer ||
                  'No matching drug–drug interaction rule triggered in active screening coverage.'}
              </p>
            )}
          </div>

          {/* Contraindication & Allergy Information */}
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-xl border border-slate-200 p-4">
              <p className="font-semibold text-slate-900">Contraindication Details</p>
              {contraDetails.length > 0 ? (
                <ul className="mt-2 space-y-1.5">
                  {contraDetails.map((c, i) => (
                    <li key={i} className="rounded-lg border border-rose-200 bg-rose-50/70 p-2 text-rose-950">
                      <span className="font-mono font-semibold">{c.rule_id}</span> ({c.rule_type},{' '}
                      {c.severity}): {c.description}
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="mt-1 text-slate-600">
                  No organ-function, diagnosis, dosage, or route contraindication rule triggered.
                </p>
              )}
            </div>

            <div className="rounded-xl border border-slate-200 p-4">
              <p className="font-semibold text-slate-900">Allergy Information</p>
              {allergyDetails.length > 0 ? (
                <ul className="mt-2 space-y-1.5">
                  {allergyDetails.map((a, i) => (
                    <li key={i} className="rounded-lg border border-rose-200 bg-rose-50/70 p-2 text-rose-950">
                      <span className="font-mono font-semibold">{a.rule_id}</span> (matched class:{' '}
                      <strong>{a.matched_allergy_class}</strong>): {a.description}
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="mt-1 text-slate-600">
                  {allergyStatus === 'unresolved'
                    ? 'Patient allergy history unavailable or incomplete; allergy clearance cannot be confirmed.'
                    : 'No matching medication class allergy rule triggered for recorded allergies.'}
                </p>
              )}
            </div>
          </div>

          {/* Missing Safety Info & Patient-Specific Factors */}
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-xl border border-slate-200 p-4">
              <p className="font-semibold text-slate-900">Missing Safety Information</p>
              {missingInfo.length > 0 ? (
                <ul className="mt-1.5 list-disc space-y-1 pl-4 text-amber-900">
                  {missingInfo.map((m, i) => (
                    <li key={i}>{m}</li>
                  ))}
                </ul>
              ) : (
                <p className="mt-1 text-slate-600">
                  No missing required fields flagged for the evaluated safety rules.
                </p>
              )}
            </div>

            <div className="rounded-xl border border-slate-200 p-4">
              <p className="font-semibold text-slate-900">Patient-Specific Safety Factors</p>
              {safetyFactors.length > 0 ? (
                <ul className="mt-1.5 list-disc space-y-1 pl-4 text-slate-700">
                  {safetyFactors.map((factor, i) => (
                    <li key={i}>{factor}</li>
                  ))}
                </ul>
              ) : (
                <p className="mt-1 text-slate-600">
                  Evaluated against pre-index patient diagnoses, active ingredients, and available
                  labs.
                </p>
              )}
            </div>
          </div>

          {/* Screening Rationale & Graph Ranking Context */}
          <div className="rounded-xl border border-slate-200 bg-[#f6f8fc]/70 p-4 space-y-2.5">
            <div>
              <p className="font-semibold text-slate-900">Screening Rationale</p>
              <p className="mt-1 leading-relaxed text-slate-700">
                {candidate.safety_explanation_summary ||
                  (candidate.explanation?.length > 0
                    ? candidate.explanation.join(' ')
                    : 'Deterministic safety screening completed with configured reference rules.')}
              </p>
            </div>
            <div className="border-t border-slate-200 pt-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="font-semibold text-slate-900">Model Ranking Context</p>
                <StatusBadge status={candidate.ranking_evidence_available ? 'primary' : 'neutral'}>
                  {EXPLANATION_STATUS_LABELS[candidate.explanation_status] ||
                    (candidate.ranking_evidence_available
                      ? 'Graph Evidence Available'
                      : 'Limited Ranking Evidence')}
                </StatusBadge>
              </div>
              <p className="mt-1 leading-relaxed text-slate-700">
                {candidate.ranking_explanation ||
                  'Model ranking explanation unavailable for direct safety-only checks.'}
              </p>
              {candidate.supporting_graph_relationships?.length > 0 && (
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {candidate.supporting_graph_relationships.map((rel, rIdx) => (
                    <span
                      key={rIdx}
                      className="rounded-md border border-indigo-200 bg-indigo-50 px-2 py-0.5 font-mono text-[11px] text-indigo-900"
                    >
                      {rel.source} &rarr; {rel.target}
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Source, Version & Provenance */}
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <p className="font-semibold text-slate-900">
              Safety Rule Source, Version &amp; Provenance
            </p>
            <dl className="mt-2 grid gap-2 sm:grid-cols-3">
              <div>
                <dt className="text-[11px] text-slate-500">Data Provenance</dt>
                <dd className="font-semibold text-slate-900">{provenanceLabel}</dd>
              </div>
              <div>
                <dt className="text-[11px] text-slate-500">Rule Version(s)</dt>
                <dd className="font-mono text-slate-800">{ruleVersions}</dd>
              </div>
              <div>
                <dt className="text-[11px] text-slate-500">Triggered Rule IDs</dt>
                <dd className="font-mono text-slate-800">
                  {candidate.rule_identifiers?.length > 0
                    ? candidate.rule_identifiers.join(', ')
                    : 'None'}
                </dd>
              </div>
            </dl>
          </div>
        </div>
      </div>
    </div>
  );
}

export function MedicationCandidatesView({ result }) {
  const [statusFilter, setStatusFilter] = useState('all');
  const [selectedCandidate, setSelectedCandidate] = useState(null);

  if (!result) return null;

  const eligible = result.eligible_candidates || [];
  const flagged = result.flagged_candidates || [];
  const unresolved = result.unresolved_candidates || [];

  const allSorted = [...eligible, ...flagged, ...unresolved].sort(
    (a, b) => Number(a.candidate_rank || 0) - Number(b.candidate_rank || 0)
  );
  const filteredRows = allSorted.filter((cand) => {
    if (statusFilter === 'all') return true;
    return resolveOverallCategory(cand) === statusFilter;
  });

  const reviewSummary = result.clinician_review_summary || {};
  const totalCount = reviewSummary.total_candidates_reviewed ?? allSorted.length;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-indigo-200/80 bg-indigo-50/60 p-5">
        <div>
          <h3 className="text-base font-bold text-slate-900">Screened Medication Candidates</h3>
          <p className="mt-0.5 text-xs text-slate-700">
            Eligible for Clinician Review indicates no relevant issue identified within available
            screening coverage; it never implies guaranteed medication safety.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <StatusBadge status={result.is_synthetic_rules ? 'flagged_caution' : 'ok'}>
            {SAFETY_SOURCE_LABELS[result.safety_rule_source] ||
              (result.is_synthetic_rules
                ? 'Synthetic Safety Reference Rules'
                : 'PostgreSQL Safety Rules')}
          </StatusBadge>
        </div>
      </div>

      {/* Explicit Required Disclaimer */}
      <div className="flex items-start gap-2.5 rounded-xl border border-indigo-200 bg-white px-4 py-3 text-xs font-medium text-[#172554]">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#4f46e5]" aria-hidden="true" />
        <span>
          Medication candidates are provided for research and clinician review only. Screening does
          not guarantee medication safety. Final medication decisions remain with the clinician.
        </span>
      </div>

      {/* Summary Metric Cards & Interactive Filters */}
      <div className="grid gap-3 sm:grid-cols-4">
        <button
          type="button"
          onClick={() => setStatusFilter('all')}
          className={`rounded-xl border p-4 text-left shadow-xs transition ${
            statusFilter === 'all'
              ? 'border-[#4f46e5] bg-indigo-50/50 ring-2 ring-[#4f46e5]/20'
              : 'border-slate-200/80 bg-white hover:bg-slate-50'
          }`}
        >
          <p className="text-xs font-medium text-slate-500">Total Screened</p>
          <p className="mt-1 text-2xl font-bold text-slate-900">{totalCount}</p>
        </button>
        <button
          type="button"
          onClick={() => setStatusFilter('eligible')}
          className={`rounded-xl border p-4 text-left shadow-xs transition ${
            statusFilter === 'eligible'
              ? 'border-teal-500 bg-teal-50 ring-2 ring-teal-500/20'
              : 'border-teal-200 bg-teal-50/40 hover:bg-teal-50/70'
          }`}
        >
          <p className="flex items-center gap-1.5 text-xs font-medium text-teal-800">
            <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
            Review Eligible
          </p>
          <p className="mt-1 text-2xl font-bold text-teal-900">{eligible.length}</p>
        </button>
        <button
          type="button"
          onClick={() => setStatusFilter('flagged')}
          className={`rounded-xl border p-4 text-left shadow-xs transition ${
            statusFilter === 'flagged'
              ? 'border-rose-500 bg-rose-50 ring-2 ring-rose-500/20'
              : 'border-rose-200 bg-rose-50/40 hover:bg-rose-50/70'
          }`}
        >
          <p className="flex items-center gap-1.5 text-xs font-medium text-rose-800">
            <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
            Flagged
          </p>
          <p className="mt-1 text-2xl font-bold text-rose-900">{flagged.length}</p>
        </button>
        <button
          type="button"
          onClick={() => setStatusFilter('unresolved')}
          className={`rounded-xl border p-4 text-left shadow-xs transition ${
            statusFilter === 'unresolved'
              ? 'border-amber-500 bg-amber-50 ring-2 ring-amber-500/20'
              : 'border-amber-200 bg-amber-50/40 hover:bg-amber-50/70'
          }`}
        >
          <p className="flex items-center gap-1.5 text-xs font-medium text-amber-800">
            <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
            Unresolved
          </p>
          <p className="mt-1 text-2xl font-bold text-amber-900">{unresolved.length}</p>
        </button>
      </div>

      <MissingInfoAlert warnings={result.missing_information_warnings || []} />

      {/* 9-Column Responsive Medication Screening Table */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div>
            <h4 className="text-sm font-semibold text-slate-900">
              Medication Screening Table ({filteredRows.length})
            </h4>
            <p className="mt-0.5 text-xs text-slate-500">
              Independent drug interaction, contraindication, and allergy checks never get
              overridden by model ranking scores.
            </p>
          </div>
          {statusFilter !== 'all' && (
            <button
              type="button"
              onClick={() => setStatusFilter('all')}
              className="text-xs font-semibold text-[#4f46e5] hover:underline"
            >
              Show All Candidates ({allSorted.length})
            </button>
          )}
        </div>

        {filteredRows.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-500">
            No screened candidates match this filter.
          </p>
        ) : (
          <div className="mt-3 overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-[#f6f8fc] font-semibold uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2.5">Rank</th>
                  <th className="px-3 py-2.5">Medication Candidate</th>
                  <th className="px-3 py-2.5">Ranking Score</th>
                  <th className="px-3 py-2.5">Drug–Drug Interaction Status</th>
                  <th className="px-3 py-2.5">Contraindication Status</th>
                  <th className="px-3 py-2.5">Allergy Screening Status</th>
                  <th className="px-3 py-2.5">Safety Severity</th>
                  <th className="px-3 py-2.5">Overall Screening Status</th>
                  <th className="px-3 py-2.5 text-right">View Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredRows.map((cand, idx) => {
                  const overallCategory = resolveOverallCategory(cand);
                  const overallStatusLabel =
                    OVERALL_STATUS_LABELS[cand.final_eligibility_decision] || 'Unresolved';
                  const overallBadge =
                    overallCategory === 'eligible'
                      ? 'eligible'
                      : overallCategory === 'flagged'
                        ? 'flagged'
                        : 'unresolved';
                  const allergyStatus = cand.allergy_status || 'not_found';

                  return (
                    <tr
                      key={`scr-${cand.candidate_ingredient_id || idx}-${cand.candidate_rank}`}
                      className="transition hover:bg-slate-50/80"
                    >
                      <td className="px-3 py-3 font-mono font-semibold text-slate-900">
                        #{cand.candidate_rank}
                      </td>
                      <td className="px-3 py-3">
                        <p className="font-semibold text-slate-900">
                          {cand.candidate_ingredient_name || `ID ${cand.candidate_ingredient_id}`}
                        </p>
                        {cand.candidate_ingredient_id && (
                          <span className="font-mono text-[10px] text-slate-400">
                            ID: {cand.candidate_ingredient_id}
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-3 font-mono text-slate-700">
                        {cand.model_score !== null && cand.model_score !== undefined
                          ? Number(cand.model_score).toFixed(3)
                          : 'N/A'}
                      </td>
                      <td className="px-3 py-3">
                        <StatusBadge status={cand.ddi_status}>
                          {SAFETY_CHECK_LABELS[cand.ddi_status] || cand.ddi_status}
                        </StatusBadge>
                      </td>
                      <td className="px-3 py-3">
                        <StatusBadge status={cand.contraindication_status}>
                          {SAFETY_CHECK_LABELS[cand.contraindication_status] ||
                            cand.contraindication_status}
                        </StatusBadge>
                      </td>
                      <td className="px-3 py-3">
                        <StatusBadge status={allergyStatus}>
                          {SAFETY_CHECK_LABELS[allergyStatus] || allergyStatus}
                        </StatusBadge>
                      </td>
                      <td className="px-3 py-3 font-medium capitalize text-slate-700">
                        {cand.severity || 'None triggered'}
                      </td>
                      <td className="px-3 py-3">
                        <StatusBadge status={overallBadge}>{overallStatusLabel}</StatusBadge>
                      </td>
                      <td className="px-3 py-3 text-right">
                        <button
                          type="button"
                          onClick={() => setSelectedCandidate(cand)}
                          className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-xs font-semibold text-[#4f46e5] transition hover:bg-indigo-100"
                        >
                          <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                          View Details
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Explicit Clinician Review Guidance Box */}
      <div className="rounded-2xl border border-slate-200/80 bg-[#f6f8fc] p-5 text-xs text-slate-700">
        <h4 className="text-sm font-bold text-[#172554]">Clinician Review Summary</h4>
        <p className="mt-1 font-medium text-slate-800">
          {reviewSummary.review_status ||
            `${eligible.length} Review Eligible, ${flagged.length} Flagged, and ${unresolved.length} Unresolved candidate(s) evaluated.`}
        </p>
        {reviewSummary.review_guidance && (
          <p className="mt-1 text-slate-600">{reviewSummary.review_guidance}</p>
        )}
        {Array.isArray(reviewSummary.safety_concerns) && reviewSummary.safety_concerns.length > 0 && (
          <div className="mt-2.5">
            <p className="font-semibold text-rose-900">Safety Concerns &amp; Unresolved Items:</p>
            <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-700">
              {reviewSummary.safety_concerns.map((concern, cIdx) => (
                <li key={cIdx}>{concern}</li>
              ))}
            </ul>
          </div>
        )}
        <p className="mt-3 rounded-lg border border-indigo-200 bg-white px-3 py-2 font-medium text-[#172554]">
          {reviewSummary.no_autonomous_prescribing_notice ||
            'Decision support only: no medication order or prescription is automatically generated. Final prescribing authority remains solely with the clinician.'}
        </p>
      </div>

      <CandidateDetailsModal
        candidate={selectedCandidate}
        result={result}
        onClose={() => setSelectedCandidate(null)}
      />
    </div>
  );
}
