import { useEffect, useState } from 'react';
import { History, RefreshCw } from 'lucide-react';
import { formatApiError } from '../api/client';
import { predictionHistoryService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { StatusBadge } from '../components/StatusBadge';
import { formatPct } from '../utils/clinicalDefaults';
import { formatLocalDateTime, formatUtcTimestamp } from '../utils/dateUtils';

const REQUEST_TYPE_LABELS = {
  risk_prediction: 'Risk Prediction',
  medication_recommendation: 'Medication Decision Support',
  safety_screening: 'Safety Screening',
  unified_cdss: 'Unified CDSS',
  // Legacy test/record aliases preserved cleanly
  risk_mortality: 'Mortality Risk',
  risk_readmission: 'Readmission Risk',
  risk_both: 'Combined Risk',
  medication_recommend: 'Medication Decision Support',
  decision_support: 'Decision Support',
};

function resolveEndpointProbability(rec, targetEndpoint) {
  if (
    rec.endpoints_summary &&
    rec.endpoints_summary[targetEndpoint] !== undefined &&
    rec.endpoints_summary[targetEndpoint] !== null
  ) {
    return rec.endpoints_summary[targetEndpoint];
  }
  if (rec.endpoint === targetEndpoint) {
    return rec.calibrated_probability;
  }
  return null;
}

export function PredictionHistoryPage() {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [records, setRecords] = useState([]);
  const [total, setTotal] = useState(0);

  const fetchHistory = async () => {
    setError('');
    try {
      const res = await predictionHistoryService.listHistory(50);
      setRecords(res.items || []);
      setTotal(res.total ?? 0);
    } catch (err) {
      setError(formatApiError(err, 'Failed to fetch assessment history.'));
    } finally {
      setLoading(false);
    }
  };

  const handleRefresh = () => {
    setLoading(true);
    void fetchHistory();
  };

  useEffect(() => {
    let cancelled = false;
    Promise.resolve().then(() => {
      if (!cancelled) {
        void fetchHistory();
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">Assessment History</h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Chronological anonymized log distinguishing record creation time, prediction time,
            and clinical assessment landmark. No raw clinical notes or patient identifiers are
            stored.
          </p>
        </div>
        <button
          type="button"
          onClick={handleRefresh}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Refresh ({total})
        </button>
      </div>

      <ErrorAlert message={error} />

      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
        <h3 className="mb-4 flex items-center gap-2.5 border-b border-slate-100 pb-3.5 text-base font-semibold text-slate-900">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-50 text-[#4f46e5]">
            <History className="h-4 w-4" aria-hidden="true" />
          </span>
          Recorded Assessments ({total})
        </h3>

        {loading ? (
          <p className="text-sm text-slate-500">Loading assessment history...</p>
        ) : records.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-200 bg-[#f6f8fc]/70 p-6 text-center text-sm text-slate-600">
            No assessments recorded yet. Run a risk prediction, medication decision support
            screen, or unified decision support assessment to populate anonymized history entries.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-[#f6f8fc] font-semibold uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2.5">Assessment ID</th>
                  <th className="px-3 py-2.5">Record &amp; Prediction Timestamps</th>
                  <th className="px-3 py-2.5">Assessment Landmark</th>
                  <th className="px-3 py-2.5">Workflow</th>
                  <th className="px-3 py-2.5">Mortality</th>
                  <th className="px-3 py-2.5">30-Day Readmission</th>
                  <th className="px-3 py-2.5">Eligible / Flagged / Unresolved</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {records.map((rec) => {
                  const mortProb = resolveEndpointProbability(rec, 'mortality');
                  const readmProb = resolveEndpointProbability(rec, 'readmission_30d');
                  const predTs = rec.prediction_created_at_utc || rec.recorded_at_utc;
                  return (
                    <tr key={rec.record_id} className="hover:bg-slate-50">
                      <td className="px-3 py-2.5 font-mono font-semibold text-slate-900">
                        <p>{rec.record_id}</p>
                        <span className="text-[10px] font-normal text-slate-400">
                          v{rec.model_version}
                        </span>
                      </td>
                      <td className="px-3 py-2.5 text-slate-700">
                        <p className="font-medium">
                          Recorded: {formatLocalDateTime(rec.recorded_at_utc)}
                        </p>
                        <p className="font-mono text-[10px] text-slate-500">
                          Predicted: {formatUtcTimestamp(predTs) || 'Timestamp unavailable'}
                        </p>
                      </td>
                      <td className="px-3 py-2.5 text-slate-600">
                        {rec.assessment_index_time_utc
                          ? formatUtcTimestamp(rec.assessment_index_time_utc) || 'Invalid timestamp'
                          : 'Not specified'}
                      </td>
                      <td className="px-3 py-2.5">
                        <StatusBadge status="primary">
                          {REQUEST_TYPE_LABELS[rec.request_type] || rec.request_type}
                        </StatusBadge>
                      </td>
                      <td className="tabular-nums px-3 py-2.5 font-mono font-semibold text-slate-800">
                        {mortProb !== null && mortProb !== undefined ? formatPct(mortProb) : '—'}
                      </td>
                      <td className="tabular-nums px-3 py-2.5 font-mono font-semibold text-slate-800">
                        {readmProb !== null && readmProb !== undefined ? formatPct(readmProb) : '—'}
                      </td>
                      <td className="tabular-nums px-3 py-2.5 font-mono text-slate-700">
                        {rec.eligible_candidate_count !== null &&
                        rec.eligible_candidate_count !== undefined
                          ? `${rec.eligible_candidate_count} / ${rec.flagged_candidate_count ?? 0} / ${rec.unresolved_candidate_count ?? 0}`
                          : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
