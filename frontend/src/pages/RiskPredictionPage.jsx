import { useState } from 'react';
import { Link } from 'react-router-dom';
import { HeartPulse, Play } from 'lucide-react';
import { formatApiError } from '../api/client';
import { riskService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { RiskResultsView } from '../components/RiskResultsView';
import { useClinicalSession } from '../context/ClinicalSessionContext';

export function RiskPredictionPage() {
  const { getSanitizedPayload, lastRiskResult, recordRiskResult } = useClinicalSession();

  const [task, setTask] = useState('both');
  const [includeNote, setIncludeNote] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handlePredict = async (overrideMode = null) => {
    setError('');
    setLoading(true);
    try {
      const patient = getSanitizedPayload();
      let res;
      if (overrideMode === 'mortality_endpoint') {
        res = await riskService.predictMortality(patient);
      } else if (overrideMode === 'readmission_endpoint') {
        res = await riskService.predictReadmission(patient);
      } else {
        res = await riskService.predict({
          task,
          include_clinical_note: includeNote,
          patient,
        });
      }
      recordRiskResult(res);
    } catch (err) {
      setError(formatApiError(err, 'Risk prediction request failed.'));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-200/80 bg-white px-6 py-5 shadow-sm">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            Branch A: Multimodal Clinical Risk Prediction
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Independent LightGBM + Bio_ClinicalBERT + Late-Fusion MLP predictions with
            validation-calibrated probabilities.
          </p>
        </div>
        <Link
          to="/assessment"
          className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
        >
          Edit Patient Inputs
        </Link>
      </div>

      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4">
            <div>
              <label htmlFor="risk-task" className="block text-xs font-medium text-slate-700">
                Prediction Endpoint(s)
              </label>
              <select
                id="risk-task"
                value={task}
                onChange={(e) => setTask(e.target.value)}
                className="mt-1 rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
              >
                <option value="both">Both (Mortality + 30-Day Readmission)</option>
                <option value="mortality">24h In-Hospital Mortality Only</option>
                <option value="readmission_30d">30-Day Readmission Only</option>
              </select>
            </div>

            <label className="mt-4 inline-flex items-center gap-2 text-sm text-slate-700">
              <input
                type="checkbox"
                checked={includeNote}
                onChange={(e) => setIncludeNote(e.target.checked)}
              />
              Include Pre-Index Clinical Note
            </label>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={loading}
              onClick={() => handlePredict(null)}
              className="inline-flex items-center gap-2 rounded-xl bg-[#4f46e5] px-4 py-2 text-sm font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700 disabled:opacity-60"
            >
              <Play className="h-4 w-4" aria-hidden="true" />
              {loading ? 'Predicting...' : 'Run Risk Prediction'}
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={() => handlePredict('mortality_endpoint')}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
            >
              <HeartPulse className="h-3.5 w-3.5 text-rose-700" />
              Mortality Endpoint
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={() => handlePredict('readmission_endpoint')}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
            >
              Readmission Endpoint
            </button>
          </div>
        </div>
      </section>

      <ErrorAlert message={error} />

      {lastRiskResult ? (
        <RiskResultsView predictions={lastRiskResult.predictions} />
      ) : (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-500">
          Click <strong>Run Risk Prediction</strong> to score the active patient snapshot via{' '}
          <code className="font-mono">/api/v1/risk/predict</code>.
        </div>
      )}
    </div>
  );
}
