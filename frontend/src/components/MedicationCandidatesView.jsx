import { AlertCircle, CheckCircle2, HelpCircle, ShieldAlert } from 'lucide-react';
import { MEDICATION_REVIEW_LABEL } from '../utils/clinicalDefaults';
import { MissingInfoAlert } from './DisclaimerBanner';
import { StatusBadge } from './StatusBadge';

function CandidateSection({ title, subtitle, candidates, icon: Icon, borderClass, emptyText }) {
  return (
    <div className={`rounded-2xl border bg-white p-6 shadow-sm ${borderClass}`}>
      <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-3.5">
        <div className="flex items-center gap-2.5">
          <Icon className="h-5 w-5 text-slate-700" aria-hidden="true" />
          <div>
            <h4 className="text-sm font-semibold text-slate-900">
              {title} ({candidates.length})
            </h4>
            <p className="text-xs text-slate-500">{subtitle}</p>
          </div>
        </div>
      </div>

      {candidates.length === 0 ? (
        <p className="mt-4 text-xs text-slate-500">{emptyText}</p>
      ) : (
        <div className="mt-4 space-y-3">
          {candidates.map((cand, idx) => (
            <div
              key={`${cand.candidate_ingredient_id || cand.candidate_ingredient_name || idx}-${cand.candidate_rank}`}
              className="rounded-xl border border-slate-200/80 bg-[#f6f8fc]/70 p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded-lg bg-[#172554] px-2.5 py-0.5 font-mono text-xs font-semibold text-white">
                    Rank #{cand.candidate_rank}
                  </span>
                  <span className="text-sm font-bold text-slate-900">
                    {cand.candidate_ingredient_name || `Ingredient #${cand.candidate_ingredient_id}`}
                  </span>
                  {cand.candidate_ingredient_id && (
                    <span className="font-mono text-xs text-slate-500">
                      ID: {cand.candidate_ingredient_id}
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  {cand.model_score !== null && cand.model_score !== undefined && (
                    <span className="rounded-lg bg-indigo-50 px-2.5 py-0.5 font-mono text-xs font-semibold text-[#4f46e5]">
                      BPR Score: {Number(cand.model_score).toFixed(3)}
                    </span>
                  )}
                  <StatusBadge status={cand.final_eligibility_decision}>
                    {cand.final_eligibility_decision}
                  </StatusBadge>
                </div>
              </div>

              <div className="mt-3 grid gap-2 text-xs sm:grid-cols-3">
                <div className="rounded border border-slate-200 bg-white px-2.5 py-1.5">
                  <span className="text-slate-500">DDI Status: </span>
                  <StatusBadge status={cand.ddi_status}>{cand.ddi_status}</StatusBadge>
                </div>
                <div className="rounded border border-slate-200 bg-white px-2.5 py-1.5">
                  <span className="text-slate-500">Contraindication: </span>
                  <StatusBadge status={cand.contraindication_status}>
                    {cand.contraindication_status}
                  </StatusBadge>
                </div>
                <div className="rounded border border-slate-200 bg-white px-2.5 py-1.5">
                  <span className="text-slate-500">Severity: </span>
                  <span className="font-semibold text-slate-800">{cand.severity || 'none / n/a'}</span>
                </div>
              </div>

              {cand.interacting_ingredients?.length > 0 && (
                <p className="mt-2 text-xs text-rose-800">
                  <strong>Interacting Active Ingredients:</strong>{' '}
                  {cand.interacting_ingredients.join(', ')}
                </p>
              )}

              {cand.rule_identifiers?.length > 0 && (
                <p className="mt-1 font-mono text-xs text-slate-600">
                  Triggered Rules: {cand.rule_identifiers.join(', ')}
                </p>
              )}

              {cand.explanation?.length > 0 && (
                <ul className="mt-2 list-disc space-y-0.5 pl-4 text-xs text-slate-700">
                  {cand.explanation.map((line, lineIdx) => (
                    <li key={lineIdx}>{line}</li>
                  ))}
                </ul>
              )}

              {cand.missing_clinical_information?.length > 0 && (
                <p className="mt-2 text-xs font-medium text-amber-900">
                  Missing clinical fields for screening:{' '}
                  {cand.missing_clinical_information.join(', ')}
                </p>
              )}

              {cand.ddi_disclaimer && (
                <p className="mt-2 rounded border border-sky-200 bg-sky-50 px-2.5 py-1.5 text-xs text-sky-900">
                  {cand.ddi_disclaimer}
                </p>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function MedicationCandidatesView({ result }) {
  if (!result) return null;

  const eligible = result.eligible_candidates || [];
  const flagged = result.flagged_candidates || [];
  const unresolved = result.unresolved_candidates || [];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-indigo-200/80 bg-indigo-50/60 p-5">
        <div>
          <h3 className="text-base font-bold text-slate-900">
            {result.output_label || MEDICATION_REVIEW_LABEL}
          </h3>
          <p className="text-xs text-slate-700">
            Candidates only &mdash; not prescriptions. Deterministic safety rules override GraphSAGE
            + BPR scores and cannot be bypassed.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <StatusBadge status="neutral">Rule Source: {result.safety_rule_source}</StatusBadge>
          {result.is_synthetic_rules && (
            <StatusBadge status="flagged_caution">Synthetic Reference Rules</StatusBadge>
          )}
        </div>
      </div>

      <MissingInfoAlert warnings={result.missing_information_warnings || []} />

      <div className="space-y-4">
        <CandidateSection
          title="Eligible Candidates"
          subtitle="Passed deterministic DDI, contraindication, allergy, organ, dose, and route screening."
          candidates={eligible}
          icon={CheckCircle2}
          borderClass="border-teal-200"
          emptyText="No candidates cleared deterministic screening without flags or missing clinical inputs."
        />

        <CandidateSection
          title="Flagged Candidates"
          subtitle="Severe interactions/contraindications are excluded; moderate/minor cautions require explicit clinician evaluation."
          candidates={flagged}
          icon={ShieldAlert}
          borderClass="border-rose-200"
          emptyText="No DDI or contraindication flags triggered for the evaluated candidates."
        />

        <CandidateSection
          title="Unresolved Candidates"
          subtitle="Required patient clinical parameters (e.g., renal/INR labs, allergy status, dose/route) were unavailable; never assumed safe."
          candidates={unresolved}
          icon={HelpCircle}
          borderClass="border-amber-200"
          emptyText="No candidates had unresolved screening requirements."
        />
      </div>

      {result.clinical_notice && (
        <div className="flex items-start gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-600">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" aria-hidden="true" />
          <span>{result.clinical_notice}</span>
        </div>
      )}
    </div>
  );
}
