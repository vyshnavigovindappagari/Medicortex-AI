import { useEffect, useState } from 'react';
import { History, RefreshCw } from 'lucide-react';
import { formatApiError } from '../api/client';
import { predictionHistoryService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { StatusBadge } from '../components/StatusBadge';
import { formatPct } from '../utils/clinicalDefaults';

export function PredictionHistoryPage() {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [records, setRecords] = useState([]);
  const [total, setTotal] = useState(0);

  const loadHistory = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await predictionHistoryService.listHistory(50);
      setRecords(res.items || []);
      setTotal(res.total ?? 0);
    } catch (err) {
      setError(formatApiError(err, 'Failed to fetch anonymized prediction audit history.'));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadHistory();
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-200/80 bg-white px-6 py-5 shadow-sm">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            Prediction &amp; CDSS Audit History
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Anonymized inference ledger storing model provenance, calibrated outputs, and safety
            counts without raw notes or patient identifiers.
          </p>
        </div>
        <button
          type="button"
          onClick={loadHistory}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Refresh ({total})
        </button>
      </div>

      <ErrorAlert message={error} />

      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
        <h3 className="mb-4 flex items-center gap-2.5 border-b border-slate-100 pb-3.5 text-base font-semibold text-slate-900">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-50 text-[#4f46e5]">
            <History className="h-4 w-4" aria-hidden="true" />
          </span>
          Recorded Inference Runs ({total})
        </h3>

        {loading ? (
          <p className="text-sm text-slate-500">Loading prediction history...</p>
        ) : records.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-200 bg-[#f6f8fc]/70 p-6 text-center text-sm text-slate-600">
            No prediction runs recorded yet in this runtime ledger. Run a risk prediction or Unified
            CDSS assessment to populate anonymized entries.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-[#f6f8fc] font-semibold uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2">Record ID</th>
                  <th className="px-3 py-2">Timestamp (UTC)</th>
                  <th className="px-3 py-2">Workflow</th>
                  <th className="px-3 py-2">Endpoint</th>
                  <th className="px-3 py-2">Calibrated Prob</th>
                  <th className="px-3 py-2">Model / Schema</th>
                  <th className="px-3 py-2">Safety Eligible / Flagged</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {records.map((rec) => (
                  <tr key={rec.record_id} className="hover:bg-slate-50">
                    <td className="px-3 py-2 font-mono font-semibold text-slate-900">
                      {rec.record_id}
                    </td>
                    <td className="px-3 py-2 font-mono text-slate-600">{rec.recorded_at_utc}</td>
                    <td className="px-3 py-2">
                      <StatusBadge status="neutral">{rec.request_type}</StatusBadge>
                    </td>
                    <td className="px-3 py-2 font-medium text-slate-800">{rec.endpoint}</td>
                    <td className="px-3 py-2 font-mono">
                      {rec.calibrated_probability !== null && rec.calibrated_probability !== undefined
                        ? formatPct(rec.calibrated_probability)
                        : '—'}
                    </td>
                    <td className="px-3 py-2 font-mono text-[11px] text-slate-500">
                      v{rec.model_version} /{' '}
                      {rec.feature_schema_hash ? rec.feature_schema_hash.slice(0, 10) : 'n/a'}
                    </td>
                    <td className="px-3 py-2 font-mono">
                      {rec.eligible_candidate_count ?? '—'} / {rec.flagged_candidate_count ?? '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
