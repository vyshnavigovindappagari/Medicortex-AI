import { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { HeartPulse, Play } from 'lucide-react';
import { formatApiError } from '../api/client';
import { riskService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { RiskResultsView } from '../components/RiskResultsView';
import { useClinicalSession } from '../context/ClinicalSessionContext';

export function RiskPredictionPage() {
  const {
    activePatientContext,
    currentAssessmentId,
    getSanitizedPayload,
    lastRiskResult,
    recordRiskResult,
  } = useClinicalSession();

  const [task, setTask] = useState('both');
  const [includeNote, setIncludeNote] = useState(true);
  const [loading, setLoading] = useState(false);
  const submitGuardRef = useRef(false);
  const [error, setError] = useState('');

  const handlePredict = async (overrideMode = null) => {
    if (submitGuardRef.current || loading) return;
    submitGuardRef.current = true;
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
      submitGuardRef.current = false;
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-wider text-indigo-600">
            Clinical Intelligence / Risk Prediction
          </p>
          <h2 className="mt-0.5 text-xl font-bold tracking-tight text-slate-900">
            Clinical Risk Prediction
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Evaluate calibrated in-hospital mortality and 30-day hospital readmission risk using
            patient history, clinical measurements, and progress notes.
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
            Edit Patient Inputs
          </Link>
        </div>
      </div>

      <section className="rounded-2xl border border-slate-200/80 bg-[#f6f8fc]/70 p-5">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4">
            <div>
              <label htmlFor="risk-task" className="block text-xs font-medium text-slate-700">
                Outcome to Assess
              </label>
              <select
                id="risk-task"
                value={task}
                onChange={(e) => setTask(e.target.value)}
                className="mt-1 rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
              >
                <option value="both">Both (Mortality + 30-Day Readmission)</option>
                <option value="mortality">In-Hospital Mortality (24h Window)</option>
                <option value="readmission_30d">30-Day Readmission</option>
              </select>
            </div>

            <label className="mt-4 inline-flex items-center gap-2 text-sm text-slate-700">
              <input
                type="checkbox"
                checked={includeNote}
                onChange={(e) => setIncludeNote(e.target.checked)}
              />
              Include Clinical Note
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
              {loading ? 'Assessing Risk...' : 'Run Risk Prediction'}
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={() => handlePredict('mortality_endpoint')}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
            >
              <HeartPulse className="h-3.5 w-3.5 text-rose-700" />
              Mortality Only
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={() => handlePredict('readmission_endpoint')}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
            >
              Readmission Only
            </button>
          </div>
        </div>
      </section>

      <ErrorAlert message={error} />

      {lastRiskResult ? (
        <RiskResultsView predictions={lastRiskResult.predictions} />
      ) : (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-[#f6f8fc]/50 p-8 text-center text-sm text-slate-500">
          Select an outcome above and click <strong>Run Risk Prediction</strong> to evaluate the
          active patient profile.
        </div>
      )}
    </div>
  );
}
