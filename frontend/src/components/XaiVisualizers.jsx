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
import { AlertCircle, ShieldCheck } from 'lucide-react';
import { formatPct } from '../utils/clinicalDefaults';
import { describeFeatureTerm } from '../utils/featureLabels';
import { StatusBadge } from './StatusBadge';

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function HighlightedClinicalNote({ noteText, tokens }) {
  if (!noteText || !noteText.trim()) {
    return (
      <div className="rounded-xl border border-dashed border-amber-300 bg-amber-50/60 p-4 text-xs text-amber-950">
        No clinical note text is currently entered for this patient session. Add a pre-index
        clinical note in Clinical Assessment to inspect token-level highlights.
      </div>
    );
  }

  const cleanTokens = (tokens || []).filter(
    (t) => t?.token && t.token.trim().length >= 2 && !t.token.startsWith('[')
  );

  if (cleanTokens.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs text-slate-800">
        <p className="mb-1.5 font-semibold text-slate-900">
          Original Clinical Note (No Token Attributions Highlighted)
        </p>
        <p className="whitespace-pre-wrap leading-relaxed text-slate-700">{noteText}</p>
      </div>
    );
  }

  // Map lowercase token text -> highest-magnitude attribution entry
  const tokenMap = new Map();
  for (const t of cleanTokens) {
    const key = String(t.token).trim().toLowerCase();
    const existing = tokenMap.get(key);
    if (!existing || Math.abs(Number(t.attribution)) > Math.abs(Number(existing.attribution))) {
      tokenMap.set(key, t);
    }
  }

  const patternKeys = Array.from(tokenMap.keys()).sort((a, b) => b.length - a.length);
  const regex = new RegExp(`\\b(${patternKeys.map(escapeRegExp).join('|')})\\b`, 'gi');
  const parts = [];
  let lastIndex = 0;
  let match;

  while ((match = regex.exec(noteText)) !== null) {
    if (match.index > lastIndex) {
      parts.push({ text: noteText.slice(lastIndex, match.index), attr: null });
    }
    const matchedStr = match[0];
    parts.push({
      text: matchedStr,
      attr: tokenMap.get(matchedStr.toLowerCase()) || null,
    });
    lastIndex = match.index + matchedStr.length;
  }
  if (lastIndex < noteText.length) {
    parts.push({ text: noteText.slice(lastIndex), attr: null });
  }

  return (
    <div className="rounded-xl border border-slate-200 bg-[#f6f8fc]/70 p-4 text-xs">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <p className="font-semibold text-slate-900">
          Original Clinical Note with Attributed Token Highlights
        </p>
        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          <span className="inline-flex items-center gap-1 rounded-md border border-rose-200 bg-rose-100/80 px-2 py-0.5 font-medium text-rose-900">
            + Increases Risk Signal
          </span>
          <span className="inline-flex items-center gap-1 rounded-md border border-teal-200 bg-teal-100/80 px-2 py-0.5 font-medium text-teal-900">
            - Decreases Risk Signal
          </span>
        </div>
      </div>
      <p className="whitespace-pre-wrap rounded-lg border border-slate-200/80 bg-white p-3.5 leading-relaxed text-slate-800">
        {parts.map((part, idx) => {
          if (!part.attr) {
            return <span key={idx}>{part.text}</span>;
          }
          const val = Number(part.attr.attribution);
          const pos = val >= 0;
          return (
            <mark
              key={idx}
              title={`Token attribution: ${pos ? '+' : ''}${val.toFixed(4)}`}
              className={`rounded px-1 py-0.5 font-semibold ${
                pos
                  ? 'border border-rose-300 bg-rose-100 text-rose-950'
                  : 'border border-teal-300 bg-teal-100 text-teal-950'
              }`}
            >
              {part.text}
            </mark>
          );
        })}
      </p>
    </div>
  );
}

function SubgraphSvgVisualization({ targetName, edges }) {
  if (!edges || edges.length === 0) return null;

  const uniqueSources = Array.from(new Set(edges.map((e) => String(e.source))));
  const topNodes = uniqueSources.slice(0, 8);
  const svgHeight = Math.max(220, topNodes.length * 44 + 40);
  const midX = 280;
  const targetX = 530;
  const targetY = svgHeight / 2;
  const maxImp = Math.max(...edges.map((e) => Math.abs(Number(e.importance || 0))), 0.001);

  return (
    <div className="rounded-xl border border-slate-200/80 bg-[#f6f8fc]/70 p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <h5 className="text-xs font-semibold uppercase tracking-wide text-slate-700">
          Patient–Diagnosis–Medication Subgraph Visualization
        </h5>
        <span className="text-[11px] text-slate-500">
          Edge thickness reflects GNNExplainer association importance (not causation)
        </span>
      </div>
      <div className="overflow-x-auto">
        <svg
          viewBox={`0 0 680 ${svgHeight}`}
          role="img"
          aria-label={`Graph explanation subgraph for ${targetName}`}
          className="h-auto w-full min-w-[500px] rounded-lg border border-slate-200 bg-white"
        >
          {/* Patient Root Node */}
          <line
            x1={105}
            y1={svgHeight / 2}
            x2={midX - 65}
            y2={svgHeight / 2}
            stroke="#94a3b8"
            strokeDasharray="4 3"
            strokeWidth={1.5}
          />
          <rect
            x={20}
            y={svgHeight / 2 - 20}
            width={90}
            height={40}
            rx={10}
            fill="#172554"
          />
          <text
            x={65}
            y={svgHeight / 2 + 4}
            textAnchor="middle"
            fill="#ffffff"
            fontSize="11"
            fontWeight="700"
          >
            Patient
          </text>

          {/* Intermediate Diagnosis / Historical Nodes + Edges */}
          {topNodes.map((src, idx) => {
            const nodeY = ((idx + 1) / (topNodes.length + 1)) * svgHeight;
            const matchingEdge = edges.find((e) => String(e.source) === src);
            const imp = Number(matchingEdge?.importance || 0);
            const strokeW = 1.5 + (Math.abs(imp) / maxImp) * 3.5;
            const labelText = src.length > 22 ? `${src.slice(0, 20)}...` : src;

            return (
              <g key={src}>
                <line
                  x1={110}
                  y1={svgHeight / 2}
                  x2={midX - 70}
                  y2={nodeY}
                  stroke="#cbd5e1"
                  strokeWidth={1.5}
                />
                <line
                  x1={midX + 70}
                  y1={nodeY}
                  x2={targetX - 70}
                  y2={targetY}
                  stroke="#4f46e5"
                  strokeOpacity={0.75}
                  strokeWidth={strokeW}
                />
                <rect
                  x={midX - 70}
                  y={nodeY - 15}
                  width={140}
                  height={30}
                  rx={8}
                  fill="#eef2ff"
                  stroke="#a5b4fc"
                />
                <text
                  x={midX}
                  y={nodeY + 4}
                  textAnchor="middle"
                  fill="#1e1b4b"
                  fontSize="10"
                  fontWeight="600"
                >
                  {labelText}
                </text>
                <text
                  x={(midX + 70 + targetX - 70) / 2}
                  y={(nodeY + targetY) / 2 - 4}
                  textAnchor="middle"
                  fill="#4338ca"
                  fontSize="9"
                  fontWeight="700"
                >
                  {imp.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* Target Medication Node */}
          <rect
            x={targetX - 70}
            y={targetY - 22}
            width={140}
            height={44}
            rx={10}
            fill="#0d9488"
          />
          <text
            x={targetX}
            y={targetY + 4}
            textAnchor="middle"
            fill="#ffffff"
            fontSize="11"
            fontWeight="700"
          >
            {targetName.length > 20 ? `${targetName.slice(0, 18)}...` : targetName}
          </text>
        </svg>
      </div>
    </div>
  );
}

export function ShapChart({ data }) {
  if (!data) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-300 bg-[#f6f8fc]/50 p-6 text-center text-xs text-slate-500">
        No TreeSHAP explanation generated yet for this outcome. Run{' '}
        <strong>Generate TreeSHAP Explanation</strong> above to inspect structured feature
        contributions.
      </div>
    );
  }

  const features = data.top_contributing_features || [];
  const totalAbsShap =
    features.reduce((acc, f) => acc + Math.abs(Number(f.shap_value || 0)), 0) || 1;
  const chartData = features.map((f) => {
    const term = describeFeatureTerm(f.feature_name);
    return {
      name: f.feature_name,
      displayName: term.label,
      description: term.description,
      shap: Number(Number(f.shap_value).toFixed(4)),
      relPct: Number(((Math.abs(Number(f.shap_value || 0)) / totalAbsShap) * 100).toFixed(1)),
      stdValue: Number(Number(f.standardized_feature_value).toFixed(3)),
      direction: f.direction,
    };
  });

  const outcomeLabel =
    data.endpoint === 'mortality'
      ? 'In-Hospital Mortality (24h Model Output)'
      : '30-Day Hospital Readmission (Model Output)';

  return (
    <div className="space-y-4 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3.5">
        <div>
          <h4 className="text-base font-semibold text-slate-900">
            TreeSHAP Structured Contributions &mdash; {outcomeLabel}
          </h4>
          <p className="text-xs text-slate-500">
            Explaining Model Output: <strong>{outcomeLabel}</strong> &bull; Structured Risk Score:{' '}
            <strong>{formatPct(data.predicted_p_gbm)}</strong> &bull; Baseline Log-Odds:{' '}
            {data.shap_base_value !== null && data.shap_base_value !== undefined
              ? Number(data.shap_base_value).toFixed(3)
              : 'N/A'}
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-0.5 font-medium text-rose-800">
            + Increases Risk
          </span>
          <span className="inline-flex items-center gap-1 rounded-full bg-teal-50 px-2.5 py-0.5 font-medium text-teal-800">
            - Decreases Risk
          </span>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200/80 bg-[#f6f8fc] p-4 text-xs text-slate-700">
        <p className="font-semibold text-slate-900">Model Output Narrative (Non-Causal)</p>
        {data.narrative?.available === false ? (
          <p className="mt-1 text-amber-900">{data.narrative.summary}</p>
        ) : (
          <>
            <p className="mt-1 leading-relaxed text-slate-700">
              {data.narrative?.summary ||
                (chartData.length > 0
                  ? `Structured risk model estimated ${formatPct(data.predicted_p_gbm)} for ${outcomeLabel} based on ${chartData.length} leading pre-index feature(s).`
                  : 'Explanation unavailable: no structured feature attributions were returned.')}
            </p>
            <p className="mt-1.5 text-[11px] text-slate-500">
              {data.narrative?.evidence_vs_causation_note ||
                'Statistical TreeSHAP attribution reflects model behavior and must not be interpreted as clinical causation.'}
            </p>
          </>
        )}
      </div>

      {chartData.length === 0 ? (
        <div className="flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900">
          <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>TreeSHAP attribution values are unavailable for this patient profile.</span>
        </div>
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
                  dataKey="displayName"
                  type="category"
                  width={210}
                  tick={{ fontSize: 11, fill: '#0f172a' }}
                />
                <Tooltip />
                <ReferenceLine x={0} stroke="#475569" />
                <Bar dataKey="shap" name="SHAP Contribution" radius={[0, 3, 3, 0]}>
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
                  <th className="py-1.5 pr-3">Clinical Factor</th>
                  <th className="py-1.5 pr-3">Normalized Value</th>
                  <th className="py-1.5 pr-3">SHAP Contribution &amp; Share</th>
                  <th className="py-1.5">Direction &amp; Limitation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {features.map((f, idx) => {
                  const term = describeFeatureTerm(f.feature_name);
                  const relPct = (
                    (Math.abs(Number(f.shap_value || 0)) / totalAbsShap) *
                    100
                  ).toFixed(1);
                  return (
                    <tr key={`${f.feature_name}-${idx}`}>
                      <td className="py-2 pr-3">
                        <p className="font-semibold text-slate-900">{term.label}</p>
                        <p className="text-[11px] text-slate-500">{term.description}</p>
                        <span className="font-mono text-[10px] text-slate-400">
                          {f.feature_name}
                        </span>
                      </td>
                      <td className="py-2 pr-3 font-mono text-slate-600">
                        {Number(f.standardized_feature_value).toFixed(3)}
                      </td>
                      <td
                        className={`py-2 pr-3 font-mono font-semibold ${
                          f.shap_value >= 0 ? 'text-rose-700' : 'text-teal-700'
                        }`}
                      >
                        {f.shap_value >= 0 ? '+' : ''}
                        {Number(f.shap_value).toFixed(4)}{' '}
                        <span className="font-normal text-slate-500">({relPct}%)</span>
                      </td>
                      <td className="py-2">
                        <StatusBadge
                          status={f.direction === 'increases_risk' ? 'flagged' : 'eligible'}
                        >
                          {f.direction === 'increases_risk' ? 'Increases Risk' : 'Decreases Risk'}
                        </StatusBadge>
                        <p className="mt-0.5 text-[10px] text-slate-500">
                          Model attribution only; not independent causation.
                        </p>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}

      <details className="rounded-lg border border-slate-200/80 bg-[#f6f8fc] px-3 py-2 text-[11px] text-slate-500">
        <summary className="cursor-pointer font-medium text-slate-700">
          Technical Attribution Details
        </summary>
        <p className="mt-1 font-mono">
          Explainer: {data.explainer} &bull; Baseline Value:{' '}
          {Number(data.shap_base_value).toFixed(3)}
        </p>
      </details>
    </div>
  );
}

export function IntegratedGradientsView({ data, originalNoteText = '' }) {
  if (!data) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-300 bg-[#f6f8fc]/50 p-6 text-center text-xs text-slate-500">
        No Integrated Gradients explanation generated yet for this outcome. Click{' '}
        <strong>Generate Clinical Note Attribution</strong> above to highlight influential words in
        the clinical note.
      </div>
    );
  }

  const tokens = data.top_attributed_tokens || [];
  const chartData = tokens.map((t, idx) => ({
    token: `${t.token || `[tok-${idx}]`}`,
    attribution: Number(Number(t.attribution).toFixed(4)),
  }));

  const outcomeLabel =
    data.endpoint === 'mortality'
      ? 'In-Hospital Mortality (24h Model Output)'
      : '30-Day Hospital Readmission (Model Output)';

  const isUnavailable =
    data.status !== 'attributed' || data.narrative?.available === false || tokens.length === 0;

  return (
    <div className="space-y-4 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3.5">
        <div>
          <h4 className="text-base font-semibold text-slate-900">
            Integrated Gradients &mdash; {outcomeLabel}
          </h4>
          <p className="text-xs text-slate-500">
            Status: {data.status} &bull; Text Branch Signal:{' '}
            {data.predicted_p_text !== null && data.predicted_p_text !== undefined
              ? formatPct(data.predicted_p_text)
              : 'Unavailable'}
          </p>
        </div>
        <StatusBadge status={isUnavailable ? 'warn' : 'ok'}>
          {isUnavailable ? 'Explanation Limited / Unavailable' : 'Token Attributions Ready'}
        </StatusBadge>
      </div>

      <p className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-700">
        {data.phi_protection ||
          'Server-side logs omit raw clinical note text; highlights map returned attributions onto your active session note.'}
      </p>

      {/* Original Clinical Note with Highlighted Tokens */}
      <HighlightedClinicalNote noteText={originalNoteText} tokens={tokens} />

      <div
        className={`rounded-xl border p-4 text-xs ${
          isUnavailable
            ? 'border-amber-200 bg-amber-50/70 text-amber-950'
            : 'border-slate-200/80 bg-[#f6f8fc] text-slate-700'
        }`}
      >
        <p className="font-semibold text-slate-900">Clinical Text Influence Explanation</p>
        <p className="mt-1 leading-relaxed">
          {data.narrative?.summary ||
            (tokens.length > 0
              ? `Identified ${tokens.length} influential clinical note token(s) shaping the text risk signal (${formatPct(data.predicted_p_text)}) for ${outcomeLabel}. Token attribution reflects statistical sensitivity rather than clinical causation.`
              : `Explanation unavailable: no eligible pre-index clinical note attributions were generated (status=${data.status || 'unavailable'}).`)}
        </p>
        <p className="mt-1.5 text-[11px] text-slate-500">
          {data.narrative?.evidence_vs_causation_note ||
            'Token attribution indicates text influence on model output, not causal clinical confirmation.'}
        </p>
      </div>

      {tokens.length > 0 && (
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
                <Bar dataKey="attribution" name="Token Attribution" radius={[0, 3, 3, 0]}>
                  {chartData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.attribution >= 0 ? '#e11d48' : '#0d9488'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </>
      )}

      <details className="rounded-lg border border-slate-200/80 bg-[#f6f8fc] px-3 py-2 text-[11px] text-slate-500">
        <summary className="cursor-pointer font-medium text-slate-700">
          Technical Attribution Details
        </summary>
        <p className="mt-1 font-mono">
          Explainer: {data.explainer || 'LayerIntegratedGradients'} &bull; Convergence Delta:{' '}
          {data.convergence_delta !== null && data.convergence_delta !== undefined
            ? Number(data.convergence_delta).toFixed(5)
            : 'N/A'}
        </p>
      </details>
    </div>
  );
}

export function GnnExplainerView({ data }) {
  if (!data || !data.model_evidence) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-300 bg-[#f6f8fc]/50 p-6 text-center text-xs text-slate-500">
        No GNNExplainer medication ranking subgraph generated yet. Select a medication candidate
        above and click <strong>Generate Medication Ranking Explanation</strong>.
      </div>
    );
  }

  const ev = data.model_evidence;
  const safety = data.safety_rules || {};
  const edges = ev.top_graph_relationships || [];
  const targetName =
    ev.target_ingredient_name || `Ingredient #${ev.target_ingredient_id}`;
  const edgeChartData = edges.map((e, idx) => ({
    label: `${e.source} -> ${e.target}`,
    importance: Number(Number(e.importance).toFixed(4)),
    key: idx,
  }));

  return (
    <div className="space-y-4 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3.5">
        <div>
          <h4 className="text-base font-semibold text-slate-900">
            GNNExplainer Subgraph &mdash; {targetName}
          </h4>
          <p className="text-xs text-slate-500">
            Ranking Score: <strong>{Number(ev.original_bpr_score).toFixed(3)}</strong>
          </p>
        </div>
        <StatusBadge status={safety.is_eligible ? 'eligible' : 'flagged'}>
          Safety: {safety.final_eligibility_decision}
        </StatusBadge>
      </div>

      {/* Preserved Safety Decision Box */}
      <div className="rounded-xl border border-indigo-200 bg-indigo-50/70 p-3.5 text-xs text-slate-800">
        <div className="flex items-center gap-1.5 font-semibold text-[#172554]">
          <ShieldCheck className="h-4 w-4 text-[#4f46e5]" aria-hidden="true" />
          Safety Screening Independent (Insights cannot override safety verdicts)
        </div>
        <p className="mt-1">
          Drug Interactions: <strong>{safety.ddi_status}</strong> &bull; Contraindication:{' '}
          <strong>{safety.contraindication_status}</strong> &bull; Severity:{' '}
          <strong>{safety.severity || 'none'}</strong>
          {safety.rule_identifiers?.length > 0
            ? ` • Safety Rules: ${safety.rule_identifiers.join(', ')}`
            : ''}
        </p>
      </div>

      <div
        className={`rounded-xl border p-4 text-xs ${
          data.narrative?.available === false || edges.length === 0
            ? 'border-amber-200 bg-amber-50/70 text-amber-950'
            : 'border-slate-200/80 bg-[#f6f8fc] text-slate-700'
        }`}
      >
        <p className="font-semibold text-slate-900">Medication Graph Ranking Explanation</p>
        <p className="mt-1 leading-relaxed">
          {data.narrative?.summary ||
            (edges.length > 0
              ? `Candidate '${targetName}' received a ranking score of ${Number(ev.original_bpr_score).toFixed(3)} driven by ${edges.length} heterogeneous patient-diagnosis-medication connection(s), while independent deterministic safety status remains '${safety.final_eligibility_decision}'.`
              : 'Explanation unavailable: no matched patient-diagnosis-medication connections were returned for this candidate.')}
        </p>
      </div>

      {/* Real SVG Subgraph Visualization */}
      {edges.length > 0 ? (
        <SubgraphSvgVisualization targetName={targetName} edges={edges} />
      ) : (
        <div className="rounded-xl border border-amber-200 bg-amber-50/60 p-4 text-xs text-amber-950">
          Graph visualization unavailable: no matched pre-index diagnoses or active medication graph
          connections linked this patient profile to {targetName}. Ranking reflects baseline
          demographic/prior embeddings only.
        </div>
      )}

      {edgeChartData.length > 0 && (
        <div className="h-60 w-full">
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
              <Bar
                dataKey="importance"
                name="Edge Importance"
                fill="#4f46e5"
                radius={[0, 3, 3, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {ev.patient_feature_importances?.length > 0 && (
        <div>
          <h5 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Important Patient Graph Attributes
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

      <details className="rounded-lg border border-slate-200/80 bg-[#f6f8fc] px-3 py-2 text-[11px] text-slate-500">
        <summary className="cursor-pointer font-medium text-slate-700">
          Technical Explanation Verification
        </summary>
        <p className="mt-1 font-mono">
          Original Score: {Number(ev.original_bpr_score).toFixed(4)} &bull; Score After Insights:{' '}
          {Number(ev.score_after_xai).toFixed(4)} &bull; Invariance Diff:{' '}
          {Number(ev.prediction_invariance_diff).toFixed(6)} &bull; overridden_by_xai:{' '}
          {String(Boolean(safety.overridden_by_xai))}
        </p>
      </details>
    </div>
  );
}

export function UnifiedNarrativeSummaryCard({ summary }) {
  if (!summary || !summary.executive_summary) return null;
  return (
    <div className="space-y-4 rounded-2xl border border-indigo-200/80 bg-white p-6 shadow-xs">
      <div className="border-b border-slate-100 pb-3">
        <h4 className="text-base font-bold text-[#172554]">Key Explainability Findings</h4>
        <p className="mt-1 text-xs leading-relaxed text-slate-700">{summary.executive_summary}</p>
      </div>

      {summary.prediction_explanations_summary &&
        Object.keys(summary.prediction_explanations_summary).length > 0 && (
          <div className="space-y-2">
            <h5 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Risk Prediction Factors (Non-Causal)
            </h5>
            <div className="grid gap-3 md:grid-cols-2">
              {Object.entries(summary.prediction_explanations_summary).map(([ep, text]) => (
                <div
                  key={ep}
                  className="rounded-xl border border-slate-200/80 bg-[#f6f8fc] p-3 text-xs text-slate-700"
                >
                  <p className="font-semibold text-slate-900">
                    {ep === 'mortality' ? 'In-Hospital Mortality' : '30-Day Readmission'}
                  </p>
                  <p className="mt-1 leading-relaxed">{text}</p>
                </div>
              ))}
            </div>
          </div>
        )}

      {summary.medication_ranking_summary && (
        <div className="rounded-xl border border-indigo-100 bg-indigo-50/40 p-3.5 text-xs text-slate-700">
          <h5 className="font-semibold text-[#172554]">Medication Ranking Rationale</h5>
          <p className="mt-1 leading-relaxed">{summary.medication_ranking_summary}</p>
        </div>
      )}

      {Array.isArray(summary.limitations_and_uncertainty) &&
        summary.limitations_and_uncertainty.length > 0 && (
          <div className="text-[11px] text-slate-500">
            <p className="font-semibold text-slate-700">Limitations &amp; Uncertainty Notes</p>
            <ul className="mt-1 list-disc space-y-0.5 pl-4">
              {summary.limitations_and_uncertainty.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </div>
        )}
    </div>
  );
}
