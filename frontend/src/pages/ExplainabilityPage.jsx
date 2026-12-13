import { useState } from 'react';
import { Brain, Layers, Network, Sparkles } from 'lucide-react';
import { formatApiError } from '../api/client';
import { xaiService } from '../api/services';
import { ErrorAlert, MissingInfoAlert } from '../components/DisclaimerBanner';
import {
  GnnExplainerView,
  IntegratedGradientsView,
  ShapChart,
} from '../components/XaiVisualizers';
import { useClinicalSession } from '../context/ClinicalSessionContext';
import { SYNTHETIC_INGREDIENT_OPTIONS } from '../utils/clinicalDefaults';

export function ExplainabilityPage() {
  const { getSanitizedPayload, lastXaiResult, setLastXaiResult } = useClinicalSession();

  const [activeTab, setActiveTab] = useState('shap');
  const [riskTask, setRiskTask] = useState('mortality');
  const [topKFeatures, setTopKFeatures] = useState(10);
  const [igSteps, setIgSteps] = useState(8);
  const [targetIngredientId, setTargetIngredientId] = useState(1);
  const [gnnEpochs, setGnnEpochs] = useState(25);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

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
        setLastXaiResult((prev) => ({ ...prev, shap: res }));
      } else if (activeTab === 'ig') {
        const res = await xaiService.explainIntegratedGradients({
          task: riskTask,
          n_steps: Number(igSteps),
          top_k_tokens: 15,
          patient,
        });
        setLastXaiResult((prev) => ({ ...prev, ig: res }));
      } else if (activeTab === 'gnn') {
        const res = await xaiService.explainGnn({
          target_ingredient_id: Number(targetIngredientId),
          epochs: Number(gnnEpochs),
          top_k_edges: 8,
          rule_source_mode: 'auto',
          patient,
        });
        setLastXaiResult((prev) => ({ ...prev, gnn: res }));
      } else {
        const res = await xaiService.explainUnified({
          risk_task: 'both',
          top_k_medications: 5,
          shap_top_k: Number(topKFeatures),
          ig_n_steps: Number(igSteps),
          gnn_epochs: Number(gnnEpochs),
          rule_source_mode: 'auto',
          patient,
        });
        setLastXaiResult((prev) => ({ ...prev, unified: res }));
      }
    } catch (err) {
      setError(formatApiError(err, 'Explainability computation failed.'));
    } finally {
      setLoading(false);
    }
  };

  const tabs = [
    { id: 'shap', label: 'SHAP (LightGBM)', icon: Brain },
    { id: 'ig', label: 'Integrated Gradients (ClinicalBERT)', icon: Sparkles },
    { id: 'gnn', label: 'GNNExplainer (GraphSAGE)', icon: Network },
    { id: 'unified', label: 'Unified Separated XAI', icon: Layers },
  ];

  const unifiedData = lastXaiResult?.unified;

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200/80 bg-white px-6 py-5 shadow-sm">
        <h2 className="text-xl font-bold tracking-tight text-slate-900">
          Module 3: Explainable AI (XAI) Inspection
        </h2>
        <p className="mt-0.5 text-sm text-slate-600">
          Post-hoc attribution views kept strictly separated between risk prediction (Branch A) and
          medication ranking (Branch B). Explanations never alter predictions or override safety
          rules.
        </p>
      </div>

      {/* Tab Navigation & Controls */}
      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap gap-2 border-b border-slate-100 pb-4">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition ${
                  activeTab === tab.id
                    ? 'bg-[#4f46e5] text-white shadow-sm'
                    : 'border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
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
                  Risk Endpoint
                </label>
                <select
                  id="xai-task"
                  value={riskTask}
                  onChange={(e) => setRiskTask(e.target.value)}
                  className="mt-1 rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                >
                  <option value="mortality">24h Mortality</option>
                  <option value="readmission_30d">30-Day Readmission</option>
                </select>
              </div>
            )}

            {activeTab === 'shap' && (
              <div>
                <label htmlFor="shap-k" className="block text-xs font-medium text-slate-700">
                  Top Features
                </label>
                <input
                  id="shap-k"
                  type="number"
                  min={1}
                  max={30}
                  value={topKFeatures}
                  onChange={(e) => setTopKFeatures(Number(e.target.value || 10))}
                  className="mt-1 w-24 rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                />
              </div>
            )}

            {activeTab === 'ig' && (
              <div>
                <label htmlFor="ig-steps" className="block text-xs font-medium text-slate-700">
                  Integration Steps (2-32)
                </label>
                <input
                  id="ig-steps"
                  type="number"
                  min={2}
                  max={32}
                  value={igSteps}
                  onChange={(e) => setIgSteps(Number(e.target.value || 8))}
                  className="mt-1 w-24 rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                />
              </div>
            )}

            {activeTab === 'gnn' && (
              <>
                <div>
                  <label htmlFor="gnn-ing" className="block text-xs font-medium text-slate-700">
                    Target Candidate Ingredient
                  </label>
                  <select
                    id="gnn-ing"
                    value={targetIngredientId}
                    onChange={(e) => setTargetIngredientId(Number(e.target.value))}
                    className="mt-1 rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                  >
                    {SYNTHETIC_INGREDIENT_OPTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        #{opt.id} {opt.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label htmlFor="gnn-epochs" className="block text-xs font-medium text-slate-700">
                    Epochs (5-100)
                  </label>
                  <input
                    id="gnn-epochs"
                    type="number"
                    min={5}
                    max={100}
                    value={gnnEpochs}
                    onChange={(e) => setGnnEpochs(Number(e.target.value || 25))}
                    className="mt-1 w-24 rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                  />
                </div>
              </>
            )}

            {activeTab === 'unified' && (
              <p className="text-xs text-slate-600">
                Runs Branch A (TreeSHAP + Integrated Gradients for both endpoints) and Branch B
                (GNNExplainer for the top ranked candidate) separately.
              </p>
            )}
          </div>

          <button
            type="button"
            disabled={loading}
            onClick={runExplanation}
            className="rounded-xl bg-[#4f46e5] px-4 py-2 text-sm font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700 disabled:opacity-60"
          >
            {loading ? 'Computing Attributions...' : 'Generate Explanation'}
          </button>
        </div>
      </section>

      <ErrorAlert message={error} />

      {activeTab === 'shap' && <ShapChart data={lastXaiResult?.shap} />}
      {activeTab === 'ig' && <IntegratedGradientsView data={lastXaiResult?.ig} />}
      {activeTab === 'gnn' && <GnnExplainerView data={lastXaiResult?.gnn} />}
      {activeTab === 'unified' && unifiedData && (
        <div className="space-y-6">
          <MissingInfoAlert warnings={unifiedData.missing_information_warnings || []} />

          <div className="space-y-4">
            <h3 className="text-base font-bold text-slate-900">
              Section A &mdash; Risk Prediction Explanations
            </h3>
            {Object.entries(unifiedData.risk_prediction_explanations || {}).map(([ep, bundle]) => (
              <div key={ep} className="space-y-4">
                <ShapChart data={bundle.structured_shap} />
                <IntegratedGradientsView data={bundle.clinical_note_integrated_gradients} />
              </div>
            ))}
          </div>

          <div className="space-y-4">
            <h3 className="text-base font-bold text-slate-900">
              Section B &mdash; Medication Ranking Explanations
            </h3>
            {unifiedData.medication_ranking_explanations?.model_evidence ? (
              <GnnExplainerView data={unifiedData.medication_ranking_explanations} />
            ) : (
              <p className="rounded-xl border border-slate-200 bg-white p-4 text-sm text-slate-500">
                No medication candidate explanation available for the current graph context.
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
