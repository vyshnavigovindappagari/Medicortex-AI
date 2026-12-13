import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ShieldCheck } from 'lucide-react';
import { formatPct } from '../utils/clinicalDefaults';
import { StatusBadge } from './StatusBadge';

export function ShapChart({ data }) {
  if (!data) return null;
  const features = data.top_contributing_features || [];
  const chartData = features.map((f) => ({
    name: f.feature_name,
    shap: Number(Number(f.shap_value).toFixed(4)),
    stdValue: Number(Number(f.standardized_feature_value).toFixed(3)),
    direction: f.direction,
  }));

  return (
    <div className="space-y-4 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3.5">
        <div>
          <h4 className="text-base font-semibold text-slate-900">
            LightGBM TreeSHAP ({data.endpoint})
          </h4>
          <p className="text-xs text-slate-500">
            Explainer: {data.explainer} &bull; Base Value: {Number(data.shap_base_value).toFixed(3)}{' '}
            &bull; Predicted p_GBM: {formatPct(data.predicted_p_gbm)}
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1 rounded bg-rose-50 px-2 py-0.5 text-rose-800">
            + Increases Risk
          </span>
          <span className="inline-flex items-center gap-1 rounded bg-teal-50 px-2 py-0.5 text-teal-800">
            - Decreases Risk
          </span>
        </div>
      </div>

      {chartData.length === 0 ? (
        <p className="text-sm text-slate-500">No SHAP attributions returned.</p>
      ) : (
        <>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%" minWidth={240}>
              <BarChart
                data={chartData}
                layout="vertical"
                margin={{ top: 5, right: 20, left: 60, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11, fill: '#334155' }} />
                <YAxis
                  dataKey="name"
                  type="category"
                  width={150}
                  tick={{ fontSize: 11, fill: '#0f172a' }}
                />
                <Tooltip />
                <ReferenceLine x={0} stroke="#475569" />
                <Bar dataKey="shap" name="SHAP Value" radius={[0, 3, 3, 0]}>
                  {chartData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.shap >= 0 ? '#e11d48' : '#0d9488'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 text-slate-500">
                <tr>
                  <th className="py-1.5 pr-3">Feature</th>
                  <th className="py-1.5 pr-3">Std Value</th>
                  <th className="py-1.5 pr-3">SHAP Contribution</th>
                  <th className="py-1.5">Direction</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {features.map((f, idx) => (
                  <tr key={`${f.feature_name}-${idx}`}>
                    <td className="py-1.5 pr-3 font-mono text-slate-900">{f.feature_name}</td>
                    <td className="py-1.5 pr-3 font-mono text-slate-600">
                      {Number(f.standardized_feature_value).toFixed(3)}
                    </td>
                    <td
                      className={`py-1.5 pr-3 font-mono font-semibold ${
                        f.shap_value >= 0 ? 'text-rose-700' : 'text-teal-700'
                      }`}
                    >
                      {f.shap_value >= 0 ? '+' : ''}
                      {Number(f.shap_value).toFixed(4)}
                    </td>
                    <td className="py-1.5">
                      <StatusBadge
                        status={f.direction === 'increases_risk' ? 'flagged' : 'eligible'}
                      >
                        {f.direction === 'increases_risk' ? 'Increases Risk' : 'Decreases Risk'}
                      </StatusBadge>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

export function IntegratedGradientsView({ data }) {
  if (!data) return null;
  const tokens = data.top_attributed_tokens || [];
  const chartData = tokens.map((t, idx) => ({
    token: `${t.token || `[tok-${idx}]`}`,
    attribution: Number(Number(t.attribution).toFixed(4)),
  }));

  return (
    <div className="space-y-4 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3.5">
        <div>
          <h4 className="text-base font-semibold text-slate-900">
            Bio_ClinicalBERT Integrated Gradients ({data.endpoint})
          </h4>
          <p className="text-xs text-slate-500">
            Status: {data.status} &bull; Text Probability:{' '}
            {data.predicted_p_text !== null && data.predicted_p_text !== undefined
              ? formatPct(data.predicted_p_text)
              : 'N/A'}{' '}
            &bull; Convergence Delta:{' '}
            {data.convergence_delta !== null && data.convergence_delta !== undefined
              ? Number(data.convergence_delta).toFixed(5)
              : 'N/A'}
          </p>
        </div>
        <StatusBadge status="ok">Raw Note Omitted (PHI Safe)</StatusBadge>
      </div>

      <p className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-700">
        {data.phi_protection ||
          'Raw clinical note text is omitted; only top aggregated token attributions are displayed.'}
      </p>

      {tokens.length === 0 ? (
        <p className="text-sm text-slate-500">
          No eligible pre-index clinical note tokens were attributed for this endpoint.
        </p>
      ) : (
        <>
          <div className="flex flex-wrap gap-2">
            {tokens.map((tok, idx) => {
              const positive = Number(tok.attribution) >= 0;
              return (
                <span
                  key={`${tok.token}-${idx}`}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium ${
                    positive
                      ? 'border-rose-200 bg-rose-50 text-rose-900'
                      : 'border-teal-200 bg-teal-50 text-teal-900'
                  }`}
                >
                  <span className="font-mono font-semibold">{tok.token}</span>
                  <span className="font-mono text-[11px]">
                    {positive ? '+' : ''}
                    {Number(tok.attribution).toFixed(4)}
                  </span>
                </span>
              );
            })}
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%" minWidth={240}>
              <BarChart
                data={chartData}
                layout="vertical"
                margin={{ top: 5, right: 20, left: 40, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11, fill: '#334155' }} />
                <YAxis
                  dataKey="token"
                  type="category"
                  width={110}
                  tick={{ fontSize: 11, fill: '#0f172a' }}
                />
                <Tooltip />
                <ReferenceLine x={0} stroke="#475569" />
                <Bar dataKey="attribution" name="Attribution" radius={[0, 3, 3, 0]}>
                  {chartData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.attribution >= 0 ? '#e11d48' : '#0d9488'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </>
      )}
    </div>
  );
}

export function GnnExplainerView({ data }) {
  if (!data || !data.model_evidence) return null;
  const ev = data.model_evidence;
  const safety = data.safety_rules || {};
  const edges = ev.top_graph_relationships || [];
  const edgeChartData = edges.map((e, idx) => ({
    label: `${e.source} -> ${e.target}`,
    importance: Number(Number(e.importance).toFixed(4)),
    key: idx,
  }));

  return (
    <div className="space-y-4 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3.5">
        <div>
          <h4 className="text-base font-semibold text-slate-900">
            GraphSAGE + BPR GNNExplainer &mdash;{' '}
            {ev.target_ingredient_name || `Ingredient #${ev.target_ingredient_id}`}
          </h4>
          <p className="text-xs text-slate-500">
            BPR Score: {Number(ev.original_bpr_score).toFixed(4)} &bull; Score After XAI:{' '}
            {Number(ev.score_after_xai).toFixed(4)} &bull; Invariance Diff:{' '}
            {Number(ev.prediction_invariance_diff).toFixed(6)}
          </p>
        </div>
        <StatusBadge status={safety.is_eligible ? 'eligible' : 'flagged'}>
          Safety: {safety.final_eligibility_decision}
        </StatusBadge>
      </div>

      {/* Preserved Safety Decision Box */}
      <div className="rounded-lg border border-blue-200 bg-blue-50/70 p-3.5 text-xs text-slate-800">
        <div className="flex items-center gap-1.5 font-semibold text-blue-950">
          <ShieldCheck className="h-4 w-4 text-blue-700" aria-hidden="true" />
          Deterministic Safety Separation (overridden_by_xai:{' '}
          {String(Boolean(safety.overridden_by_xai))})
        </div>
        <p className="mt-1">
          DDI: <strong>{safety.ddi_status}</strong> &bull; Contraindication:{' '}
          <strong>{safety.contraindication_status}</strong> &bull; Severity:{' '}
          <strong>{safety.severity || 'none'}</strong>
          {safety.rule_identifiers?.length > 0
            ? ` • Rules: ${safety.rule_identifiers.join(', ')}`
            : ''}
        </p>
      </div>

      {edgeChartData.length > 0 && (
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%" minWidth={240}>
            <BarChart
              data={edgeChartData}
              layout="vertical"
              margin={{ top: 5, right: 20, left: 60, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis type="number" domain={[0, 1]} tick={{ fontSize: 11, fill: '#334155' }} />
              <YAxis
                dataKey="label"
                type="category"
                width={175}
                tick={{ fontSize: 11, fill: '#0f172a' }}
              />
              <Tooltip />
              <Bar dataKey="importance" name="Edge Importance" fill="#1d4ed8" radius={[0, 3, 3, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {ev.patient_feature_importances?.length > 0 && (
        <div>
          <h5 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Graph Node Feature Importances
          </h5>
          <div className="mt-2 flex flex-wrap gap-2">
            {ev.patient_feature_importances.map((pf, idx) => (
              <span
                key={`${pf.feature_name}-${idx}`}
                className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-xs text-slate-800"
              >
                {pf.feature_name}: {Number(pf.importance).toFixed(4)}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
