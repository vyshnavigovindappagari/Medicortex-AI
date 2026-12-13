import { useState } from 'react';
import { Link } from 'react-router-dom';
import { ShieldCheck } from 'lucide-react';
import { formatApiError } from '../api/client';
import { decisionSupportService } from '../api/services';
import { ErrorAlert, MissingInfoAlert } from '../components/DisclaimerBanner';
import { MedicationCandidatesView } from '../components/MedicationCandidatesView';
import { RiskResultsView } from '../components/RiskResultsView';
import {
  GnnExplainerView,
  IntegratedGradientsView,
  ShapChart,
} from '../components/XaiVisualizers';
import { useClinicalSession } from '../context/ClinicalSessionContext';

export function UnifiedCdssPage() {
  const { getSanitizedPayload, lastUnifiedResult, recordUnifiedResult } = useClinicalSession();

  const [riskTask, setRiskTask] = useState('both');
  const [topKMeds, setTopKMeds] = useState(5);
  const [ruleSourceMode, setRuleSourceMode] = useState('auto');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleAssess = async () => {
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
      setError(formatApiError(err, 'Unified Clinical Decision Support evaluation failed.'));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-200/80 bg-white px-6 py-5 shadow-sm">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            Unified Clinical Decision Support Assessment
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            End-to-end multimodal risk assessment, deterministic medication safety screening, and
            separated Branch A / Branch B XAI evidence.
          </p>
        </div>
        <Link
          to="/assessment"
          className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
        >
          Adjust Patient Assessment Inputs
        </Link>
      </div>

      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4">
            <div>
              <label htmlFor="cdss-task" className="block text-xs font-medium text-slate-700">
                Risk Endpoint Scope
              </label>
              <select
                id="cdss-task"
                value={riskTask}
                onChange={(e) => setRiskTask(e.target.value)}
                className="mt-1 rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
              >
                <option value="both">Both (Mortality + Readmission)</option>
                <option value="mortality">24h Mortality Only</option>
                <option value="readmission_30d">30-Day Readmission Only</option>
              </select>
            </div>

            <div>
              <label htmlFor="cdss-topk" className="block text-xs font-medium text-slate-700">
                Medication Candidates (Top-K)
              </label>
              <input
                id="cdss-topk"
                type="number"
                min={1}
                max={20}
                value={topKMeds}
                onChange={(e) => setTopKMeds(Number(e.target.value || 5))}
                className="mt-1 w-24 rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
              />
            </div>

            <div>
              <label htmlFor="cdss-rules" className="block text-xs font-medium text-slate-700">
                Safety Rule Source
              </label>
              <select
                id="cdss-rules"
                value={ruleSourceMode}
                onChange={(e) => setRuleSourceMode(e.target.value)}
                className="mt-1 rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
              >
                <option value="auto">Auto (PostgreSQL -&gt; Synthetic Reference)</option>
                <option value="postgresql">PostgreSQL Only</option>
                <option value="synthetic_reference">Synthetic Reference Only</option>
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
            {loading ? 'Generating Assessment...' : 'Run Unified CDSS Assessment'}
          </button>
        </div>
      </section>

      <ErrorAlert message={error} />

      {lastUnifiedResult ? (
        <div className="space-y-8">
          <div className="rounded-2xl border border-slate-200/80 bg-white p-4 text-xs text-slate-700 shadow-xs">
            <strong>Decision Support Notice:</strong> {lastUnifiedResult.decision_support_disclaimer}
          </div>

          <MissingInfoAlert warnings={lastUnifiedResult.missing_information_warnings || []} />

          <section className="space-y-3">
            <h3 className="text-lg font-bold text-slate-900">1. Calibrated Risk Assessment</h3>
            <RiskResultsView predictions={lastUnifiedResult.risk_assessment} />
          </section>

          <section className="space-y-3">
            <h3 className="text-lg font-bold text-slate-900">
              2. {lastUnifiedResult.output_label}
            </h3>
            <MedicationCandidatesView
              result={{
                ...lastUnifiedResult.medication_candidates,
                output_label: lastUnifiedResult.output_label,
                clinical_notice: lastUnifiedResult.decision_support_disclaimer,
              }}
            />
          </section>

          <section className="space-y-4">
            <h3 className="text-lg font-bold text-slate-900">
              3. Explainable AI &mdash; Branch A (Risk) &amp; Branch B (Medications) Kept Separate
            </h3>

            {Object.entries(lastUnifiedResult.risk_prediction_explanations || {}).map(
              ([ep, bundle]) => (
                <div key={ep} className="space-y-4">
                  <ShapChart data={bundle.structured_shap} />
                  <IntegratedGradientsView data={bundle.clinical_note_integrated_gradients} />
                </div>
              )
            )}

            {lastUnifiedResult.medication_ranking_explanations?.model_evidence && (
              <GnnExplainerView data={lastUnifiedResult.medication_ranking_explanations} />
            )}
          </section>
        </div>
      ) : (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-500">
          Run the Unified CDSS endpoint (<code className="font-mono">/api/v1/decision-support/assess</code>)
          to inspect combined calibrated risk predictions, medication candidates, deterministic safety
          verdicts, and separated XAI evidence.
        </div>
      )}
    </div>
  );
}
