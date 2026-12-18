import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { formatPct, getRiskTier } from '../utils/clinicalDefaults';
import { MissingInfoAlert } from './DisclaimerBanner';
import { StatusBadge } from './StatusBadge';

export function RiskResultsView({ predictions }) {
  if (!predictions || Object.keys(predictions).length === 0) {
    return null;
  }

  const entries = Object.entries(predictions);

  const chartData = entries.map(([key, item]) => ({
    endpoint: key === 'mortality' ? 'In-Hospital Mortality' : '30-Day Readmission',
    'Structured Data': Number(((item.p_gbm ?? 0) * 100).toFixed(1)),
    'Clinical Note':
      item.p_text !== null && item.p_text !== undefined
        ? Number((item.p_text * 100).toFixed(1))
        : 0,
    Uncalibrated: Number(((item.late_fusion_raw_prob ?? 0) * 100).toFixed(1)),
    'Calibrated Risk': Number(((item.calibrated_probability ?? 0) * 100).toFixed(1)),
  }));

  const combinedWarnings = Array.from(
    new Set(entries.flatMap(([, item]) => item.missing_information_warnings || []))
  );

  return (
    <div className="space-y-6">
      <div className="grid gap-4 md:grid-cols-2">
        {entries.map(([key, item]) => {
          const tier = getRiskTier(item.calibrated_probability);
          return (
            <div key={key} className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3.5">
                <div>
                  <h3 className="text-base font-semibold text-slate-900">
                    {key === 'mortality'
                      ? 'In-Hospital Mortality Risk (24h Window)'
                      : '30-Day Hospital Readmission Risk'}
                  </h3>
                  <p className="text-xs text-slate-500">
                    Calibrated estimate ({item.calibration_status?.replaceAll('_', ' ') || 'calibrated'})
                  </p>
                </div>
                <span
                  className={`rounded-full border px-2.5 py-1 text-xs font-semibold ${tier.badgeClass}`}
                >
                  {tier.label}
                </span>
              </div>

              <div className="mt-4 flex items-baseline justify-between">
                <div>
                  <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                    Calibrated Risk Estimate
                  </p>
                  <p className="tabular-nums mt-1 text-3xl font-bold text-[#4f46e5]">
                    {formatPct(item.calibrated_probability)}
                  </p>
                </div>
                <StatusBadge status={item.is_synthetic ? 'primary' : 'ok'}>
                  {item.is_synthetic ? 'Synthetic Prototype Model' : item.data_source}
                </StatusBadge>
              </div>

              <dl className="mt-4 grid grid-cols-3 gap-2 rounded-xl bg-[#f6f8fc] p-3.5 text-xs">
                <div>
                  <dt className="text-slate-500">Structured Risk</dt>
                  <dd className="mt-0.5 font-mono font-semibold text-slate-900">
                    {formatPct(item.p_gbm)}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Note Signal</dt>
                  <dd className="mt-0.5 font-mono font-semibold text-slate-900">
                    {item.p_text !== null && item.p_text !== undefined
                      ? formatPct(item.p_text)
                      : 'Unavailable'}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Combined Raw</dt>
                  <dd className="mt-0.5 font-mono font-semibold text-slate-900">
                    {formatPct(item.late_fusion_raw_prob)}
                  </dd>
                </div>
              </dl>

              {item.missing_note_fallback_used && (
                <p className="mt-3 text-xs text-amber-800">
                  Clinical note was unavailable or excluded for this assessment; estimate reflects
                  structured vitals, labs, and history.
                </p>
              )}

              <div className="mt-3 rounded-xl border border-indigo-100 bg-indigo-50/50 p-3.5 text-xs text-slate-700">
                <p className="font-semibold text-[#172554]">
                  Multimodal Fusion &amp; Calibration Summary
                </p>
                <p className="mt-1 leading-relaxed text-slate-700">
                  {item.late_fusion_explanation?.summary ||
                    `Structured risk signal (${formatPct(item.p_gbm)}) and clinical note signal (${
                      item.p_text !== null && item.p_text !== undefined
                        ? formatPct(item.p_text)
                        : 'Unavailable — zero-vector fallback'
                    }) produced an uncalibrated fusion score of ${formatPct(
                      item.late_fusion_raw_prob
                    )}, adjusted via ${item.calibration_method} calibration to ${formatPct(
                      item.calibrated_probability
                    )}.`}
                </p>
                <p className="mt-1 text-[11px] text-slate-500">
                  {item.late_fusion_explanation?.calibration_distinction_note ||
                    'Raw fusion output and calibrated risk probability are distinct metrics.'}
                </p>
              </div>

              {(item.model_version || item.confidence_level || item.uncertainty_note) && (
                <div className="mt-3 space-y-2 rounded-xl border border-slate-200/80 bg-[#f6f8fc]/70 p-3.5 text-xs text-slate-700">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-slate-800">
                      Prediction Confidence:{' '}
                      <span className="uppercase">{item.confidence_level || 'moderate'}</span>
                    </span>
                    <span className="text-slate-500">Calibration: {item.calibration_method}</span>
                  </div>
                  {item.uncertainty_note && <p className="text-slate-600">{item.uncertainty_note}</p>}
                  {Array.isArray(item.model_limitations) && item.model_limitations.length > 0 && (
                    <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-slate-600">
                      {item.model_limitations.map((lim, idx) => (
                        <li key={idx}>{lim}</li>
                      ))}
                    </ul>
                  )}
                  {(item.model_version || item.feature_schema_hash) && (
                    <details className="pt-1 text-[11px] text-slate-500">
                      <summary className="cursor-pointer font-medium text-slate-700">
                        Technical Provenance Details
                      </summary>
                      <div className="mt-1 space-y-0.5 font-mono">
                        {item.model_version && (
                          <p>
                            Model v{item.model_version} &bull; Preprocessing{' '}
                            {item.preprocessing_version || 'N/A'}
                          </p>
                        )}
                        {item.feature_schema_hash && (
                          <p>Schema SHA-256: {item.feature_schema_hash.slice(0, 16)}...</p>
                        )}
                      </div>
                    </details>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
        <h3 className="text-base font-semibold text-slate-900">
          Risk Contribution &amp; Calibration Comparison (%)
        </h3>
        <p className="text-xs text-slate-500">
          Compares structured measurement risk, clinical note signal, uncalibrated combined score,
          and final calibrated risk estimate.
        </p>
        <div className="mt-4 h-64 w-full">
          <ResponsiveContainer width="100%" height="100%" minWidth={240}>
            <BarChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="endpoint" tick={{ fontSize: 12, fill: '#334155' }} />
              <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 12, fill: '#334155' }} />
              <Tooltip formatter={(val) => `${val}%`} />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              <Bar dataKey="Structured Data" fill="#64748b" radius={[6, 6, 0, 0]} />
              <Bar dataKey="Clinical Note" fill="#0d9488" radius={[6, 6, 0, 0]} />
              <Bar dataKey="Uncalibrated" fill="#4f46e5" radius={[6, 6, 0, 0]} />
              <Bar dataKey="Calibrated Risk" fill="#172554" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <MissingInfoAlert warnings={combinedWarnings} />
    </div>
  );
}
