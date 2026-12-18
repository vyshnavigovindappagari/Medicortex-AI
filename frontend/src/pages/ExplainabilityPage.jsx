import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { FileText, GitFork, TreePine } from 'lucide-react';
import { formatApiError } from '../api/client';
import { xaiService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import {
  GnnExplainerView,
  IntegratedGradientsView,
  ShapChart,
} from '../components/XaiVisualizers';
import { useClinicalSession } from '../context/ClinicalSessionContext';
import { SYNTHETIC_INGREDIENT_OPTIONS } from '../utils/clinicalDefaults';

const XAI_TABS = [
  { id: 'shap', label: 'TreeSHAP – Structured Data', icon: TreePine },
  { id: 'ig', label: 'Integrated Gradients – Clinical Notes', icon: FileText },
  { id: 'gnn', label: 'GNNExplainer – Medication Ranking', icon: GitFork },
];

export function ExplainabilityPage() {
  const {
    activePatientContext,
    currentAssessmentId,
    patientDraft,
    getSanitizedPayload,
    lastMedResult,
    lastXaiResult,
    setLastXaiResult,
  } = useClinicalSession();

  const [activeTab, setActiveTab] = useState('shap');
  const [riskTask, setRiskTask] = useState('mortality');
  const [topKFeatures, setTopKFeatures] = useState(10);
  const [igSteps, setIgSteps] = useState(8);
  const [targetIngredientId, setTargetIngredientId] = useState(1);
  const [gnnEpochs, setGnnEpochs] = useState(25);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  // Combine currently screened candidates (if available) with synthetic catalog options
  const candidateOptions = useMemo(() => {
    const byId = new Map();
    const screened = [
      ...(lastMedResult?.eligible_candidates || []),
      ...(lastMedResult?.flagged_candidates || []),
      ...(lastMedResult?.unresolved_candidates || []),
    ];
    for (const c of screened) {
      if (c.candidate_ingredient_id) {
        byId.set(Number(c.candidate_ingredient_id), {
          id: Number(c.candidate_ingredient_id),
          name: c.candidate_ingredient_name || `ingredient_${c.candidate_ingredient_id}`,
          rank: c.candidate_rank,
        });
      }
    }
    for (const opt of SYNTHETIC_INGREDIENT_OPTIONS) {
      if (!byId.has(opt.id)) {
        byId.set(opt.id, { id: opt.id, name: opt.name, rank: null });
      }
    }
    return Array.from(byId.values());
  }, [lastMedResult]);

  const runExplanation = async () => {
    setError('');
    setLoading(true);
    try {
      const patient = getSanitizedPayload();
      if (activeTab === 'shap') {
        const res = await xaiService.explainShap({
          task: riskTask,
          top_k_features: Number(topKFeatures),
          patient,
        });
        setLastXaiResult((prev) => ({
          ...(prev || {}),
          shapByEndpoint: { ...(prev?.shapByEndpoint || {}), [riskTask]: res },
          shap: res,
        }));
      } else if (activeTab === 'ig') {
        const res = await xaiService.explainIntegratedGradients({
          task: riskTask,
          n_steps: Number(igSteps),
          top_k_tokens: 15,
          patient,
        });
        setLastXaiResult((prev) => ({
          ...(prev || {}),
          igByEndpoint: { ...(prev?.igByEndpoint || {}), [riskTask]: res },
          ig: res,
        }));
      } else {
        const ingId = Number(targetIngredientId);
        const res = await xaiService.explainGnn({
          target_ingredient_id: ingId,
          epochs: Number(gnnEpochs),
          top_k_edges: 8,
          rule_source_mode: 'auto',
          patient,
        });
        setLastXaiResult((prev) => ({
          ...(prev || {}),
          gnnByIngredient: { ...(prev?.gnnByIngredient || {}), [ingId]: res },
          gnn: res,
        }));
      }
    } catch (err) {
      setError(formatApiError(err, 'Unable to generate Explainable AI outputs.'));
    } finally {
      setLoading(false);
    }
  };

  const activeShapData =
    lastXaiResult?.shapByEndpoint?.[riskTask] ||
    (lastXaiResult?.shap?.endpoint === riskTask ? lastXaiResult.shap : null) ||
    (!lastXaiResult?.shap?.endpoint ? lastXaiResult?.shap : null);

  const activeIgData =
    lastXaiResult?.igByEndpoint?.[riskTask] ||
    (lastXaiResult?.ig?.endpoint === riskTask ? lastXaiResult.ig : null) ||
    (!lastXaiResult?.ig?.endpoint ? lastXaiResult?.ig : null);

  const activeGnnData =
    lastXaiResult?.gnnByIngredient?.[Number(targetIngredientId)] ||
    (lastXaiResult?.gnn?.model_evidence?.target_ingredient_id === Number(targetIngredientId)
      ? lastXaiResult.gnn
      : null) ||
    lastXaiResult?.gnn ||
    null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-wider text-indigo-600">
            Clinical Intelligence / Explainable AI
          </p>
          <h2 className="mt-0.5 text-xl font-bold tracking-tight text-slate-900">
            Explainable AI
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Inspect model-specific feature attributions, clinical note token highlights, and
            patient–diagnosis–medication ranking subgraphs. Model attributions reflect statistical
            influence, not causal clinical conclusions.
          </p>
          <div className="mt-2 flex flex-wrap items-center gap-2 text-[11px] text-slate-600">
            <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono">
              Patient: {activePatientContext?.patientIdentifier || 'session-patient-1'}
            </span>
            {currentAssessmentId && (
              <span className="rounded-md bg-indigo-50 px-2 py-0.5 font-mono text-indigo-800">
                Assessment: {currentAssessmentId}
              </span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          <Link
            to="/decision-support"
            className="rounded-xl border border-indigo-200 bg-indigo-50 px-4 py-2 text-xs font-semibold text-[#4f46e5] transition hover:bg-indigo-100"
          >
            View Decision Support Summary
          </Link>
          <Link
            to="/assessment"
            className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
          >
            Edit Patient Profile
          </Link>
        </div>
      </div>

      {/* Exactly Three Separate Tabs */}
      <section className="rounded-2xl border border-slate-200/80 bg-[#f6f8fc]/70 p-5">
        <div role="tablist" aria-label="Explainable AI methods" className="flex flex-wrap gap-2 border-b border-slate-200/80 pb-4">
          {XAI_TABS.map((tab) => {
            const Icon = tab.icon;
            const selected = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={selected}
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition ${
                  selected
                    ? 'bg-[#4f46e5] text-white shadow-sm'
                    : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-100'
                }`}
              >
                <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                {tab.label}
              </button>
            );
          })}
        </div>

        <div className="mt-4 flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4">
            {(activeTab === 'shap' || activeTab === 'ig') && (
              <div>
                <label htmlFor="xai-task" className="block text-xs font-medium text-slate-700">
                  Model Output to Explain
                </label>
                <select
                  id="xai-task"
                  value={riskTask}
                  onChange={(e) => setRiskTask(e.target.value)}
                  className="mt-1 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-sm"
                >
                  <option value="mortality">In-Hospital Mortality (24h)</option>
                  <option value="readmission_30d">30-Day Readmission</option>
                </select>
              </div>
            )}

            {activeTab === 'shap' && (
              <div>
                <label htmlFor="shap-k" className="block text-xs font-medium text-slate-700">
                  Top Clinical Factors
                </label>
                <input
                  id="shap-k"
                  type="number"
                  min={1}
                  max={30}
                  value={topKFeatures}
                  onChange={(e) => setTopKFeatures(Number(e.target.value || 10))}
                  className="mt-1 w-24 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-sm"
                />
              </div>
            )}

            {activeTab === 'ig' && (
              <div>
                <label htmlFor="ig-steps" className="block text-xs font-medium text-slate-700">
                  Integration Steps (2–32)
                </label>
                <input
                  id="ig-steps"
                  type="number"
                  min={2}
                  max={32}
                  value={igSteps}
                  onChange={(e) => setIgSteps(Number(e.target.value || 8))}
                  className="mt-1 w-24 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-sm"
                />
              </div>
            )}

            {activeTab === 'gnn' && (
              <>
                <div>
                  <label htmlFor="gnn-ing" className="block text-xs font-medium text-slate-700">
                    Medication Candidate
                  </label>
                  <select
                    id="gnn-ing"
                    value={targetIngredientId}
                    onChange={(e) => setTargetIngredientId(Number(e.target.value))}
                    className="mt-1 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-sm"
                  >
                    {candidateOptions.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.rank ? `Rank #${opt.rank} — ` : `#${opt.id} `}
                        {opt.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label htmlFor="gnn-epochs" className="block text-xs font-medium text-slate-700">
                    Search Iterations (5–100)
                  </label>
                  <input
                    id="gnn-epochs"
                    type="number"
                    min={5}
                    max={100}
                    value={gnnEpochs}
                    onChange={(e) => setGnnEpochs(Number(e.target.value || 25))}
                    className="mt-1 w-24 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-sm"
                  />
                </div>
              </>
            )}
          </div>

          <button
            type="button"
            disabled={loading}
            onClick={runExplanation}
            className="rounded-xl bg-[#4f46e5] px-4 py-2 text-sm font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700 disabled:opacity-60"
          >
            {loading
              ? 'Generating Explanation...'
              : activeTab === 'shap'
                ? 'Generate TreeSHAP Explanation'
                : activeTab === 'ig'
                  ? 'Generate Clinical Note Attribution'
                  : 'Generate Medication Ranking Explanation'}
          </button>
        </div>
      </section>

      <ErrorAlert message={error} />

      {activeTab === 'shap' && <ShapChart data={activeShapData} />}
      {activeTab === 'ig' && (
        <IntegratedGradientsView
          data={activeIgData}
          originalNoteText={patientDraft?.clinical_note_text || ''}
        />
      )}
      {activeTab === 'gnn' && <GnnExplainerView data={activeGnnData} />}
    </div>
  );
}
