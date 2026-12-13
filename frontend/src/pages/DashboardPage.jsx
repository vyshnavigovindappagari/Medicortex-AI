import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  BarChart3,
  Cpu,
  Database,
  HeartPulse,
  Pill,
  RefreshCw,
  ShieldCheck,
  Users,
} from 'lucide-react';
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
import { formatApiError } from '../api/client';
import {
  decisionSupportService,
  ehrSummaryService,
  healthService,
  predictionHistoryService,
} from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { StatusBadge } from '../components/StatusBadge';
import { useClinicalSession } from '../context/ClinicalSessionContext';
import { formatPct } from '../utils/clinicalDefaults';

export function DashboardPage() {
  const { sessionAssessments, lastRiskResult, lastMedResult, lastUnifiedResult } =
    useClinicalSession();

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [health, setHealth] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);
  const [patientTotal, setPatientTotal] = useState(null);
  const [safetyCounts, setSafetyCounts] = useState(null);
  const [serverHistory, setServerHistory] = useState([]);

  const loadDashboard = async () => {
    setLoading(true);
    setError('');
    try {
      const [healthRes, modelRes, patientsRes, safetyRes] = await Promise.all([
        healthService.checkHealth(),
        decisionSupportService.getModelsStatus(),
        ehrSummaryService.getPatientsSummary(1, 0),
        ehrSummaryService.getSafetySummary(),
      ]);
      setHealth(healthRes);
      setModelStatus(modelRes);
      setPatientTotal(patientsRes?.total ?? 0);
      setSafetyCounts({
        ingredients: safetyRes?.ingredients?.total ?? 0,
        ddiRules: safetyRes?.ddiRules?.total ?? 0,
        contraindications: safetyRes?.contraindications?.total ?? 0,
      });

      const historyRes = await predictionHistoryService.listHistory(8).catch(() => null);
      if (historyRes?.items) {
        setServerHistory(historyRes.items);
      }
    } catch (err) {
      setError(formatApiError(err, 'Unable to load dashboard status from FastAPI backend.'));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDashboard();
  }, []);

  const latestMortality =
    lastUnifiedResult?.risk_assessment?.mortality?.calibrated_probability ??
    lastRiskResult?.predictions?.mortality?.calibrated_probability ??
    null;

  const latestReadmission =
    lastUnifiedResult?.risk_assessment?.readmission_30d?.calibrated_probability ??
    lastRiskResult?.predictions?.readmission_30d?.calibrated_probability ??
    null;

  const latestMedCounts = lastUnifiedResult?.medication_candidates || lastMedResult;

  // Build authentic chart data strictly from active session assessments or persisted server history
  const chartData = useMemo(() => {
    if (sessionAssessments.length > 0) {
      return [...sessionAssessments]
        .slice(0, 6)
        .reverse()
        .map((row, idx) => ({
          label: `#${idx + 1} ${row.type?.split(' ')[0] || 'Run'}`,
          mortality:
            row.mortalityProb !== null && row.mortalityProb !== undefined
              ? Number((row.mortalityProb * 100).toFixed(1))
              : 0,
          readmission:
            row.readmissionProb !== null && row.readmissionProb !== undefined
              ? Number((row.readmissionProb * 100).toFixed(1))
              : 0,
        }));
    }

    if (serverHistory.length > 0) {
      return [...serverHistory]
        .slice(0, 6)
        .reverse()
        .map((item) => ({
          label: item.patient_ref || `#${item.prediction_id}`,
          mortality:
            item.mortality_prob !== null && item.mortality_prob !== undefined
              ? Number((item.mortality_prob * 100).toFixed(1))
              : 0,
          readmission:
            item.readmission_prob !== null && item.readmission_prob !== undefined
              ? Number((item.readmission_prob * 100).toFixed(1))
              : 0,
        }));
    }

    return [];
  }, [sessionAssessments, serverHistory]);

  return (
    <div className="space-y-6">
      {/* Header Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-200/80 bg-white px-6 py-5 shadow-sm">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            Clinical Decision Support Overview
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Live backend readiness, PostgreSQL schema telemetry, and current-session assessment
            metrics.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <Link
            to="/assessment"
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#4f46e5] px-4 py-2 text-xs font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700"
          >
            Start Patient Assessment <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
          <Link
            to="/decision-support"
            className="inline-flex items-center gap-1.5 rounded-xl border border-teal-200 bg-teal-50/70 px-3.5 py-2 text-xs font-semibold text-teal-800 transition hover:bg-teal-100"
          >
            Open Unified CDSS
          </Link>
          <button
            type="button"
            onClick={loadDashboard}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
            Refresh Status
          </button>
        </div>
      </div>

      <ErrorAlert message={error} />

      {/* Summary KPI Cards — strictly backed by real backend telemetry & session assessments */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm transition hover:shadow-md">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Assessed Patients
            </span>
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-50 text-[#4f46e5]">
              <Users className="h-4 w-4" aria-hidden="true" />
            </span>
          </div>
          <p className="tabular-nums mt-3 text-3xl font-bold text-slate-900">
            {loading ? '...' : sessionAssessments.length}
          </p>
          <p className="mt-1.5 text-xs text-slate-500">
            Session evaluations &bull; {patientTotal ?? '—'} stored DB patient records
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm transition hover:shadow-md">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Latest Mortality Risk
            </span>
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-rose-50 text-rose-700">
              <HeartPulse className="h-4 w-4" aria-hidden="true" />
            </span>
          </div>
          <p className="tabular-nums mt-3 text-3xl font-bold text-slate-900">
            {formatPct(latestMortality)}
          </p>
          <p className="mt-1.5 text-xs text-slate-500">
            {latestMortality === null
              ? 'Run a risk assessment to view calibrated probability'
              : 'Calibrated 24h admission landmark (synthetic model)'}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm transition hover:shadow-md">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Latest 30-Day Readmission
            </span>
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-amber-50 text-amber-700">
              <Activity className="h-4 w-4" aria-hidden="true" />
            </span>
          </div>
          <p className="tabular-nums mt-3 text-3xl font-bold text-slate-900">
            {formatPct(latestReadmission)}
          </p>
          <p className="mt-1.5 text-xs text-slate-500">
            {latestReadmission === null
              ? 'Run a risk assessment to view calibrated probability'
              : 'Calibrated discharge landmark (synthetic model)'}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm transition hover:shadow-md">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Latest Candidate Screening
            </span>
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-teal-50 text-teal-700">
              <Pill className="h-4 w-4" aria-hidden="true" />
            </span>
          </div>
          {latestMedCounts ? (
            <div className="mt-3 flex flex-wrap gap-1.5">
              <StatusBadge status="eligible">
                {latestMedCounts.eligible_candidates?.length ?? 0} Eligible
              </StatusBadge>
              <StatusBadge status="flagged">
                {latestMedCounts.flagged_candidates?.length ?? 0} Flagged
              </StatusBadge>
              <StatusBadge status="unresolved">
                {latestMedCounts.unresolved_candidates?.length ?? 0} Unresolved
              </StatusBadge>
            </div>
          ) : (
            <p className="mt-3 text-sm font-semibold text-slate-700">No candidates screened yet</p>
          )}
          <p className="mt-2 text-xs text-slate-500">
            DB safety counts: {safetyCounts?.ddiRules ?? '—'} DDI /{' '}
            {safetyCounts?.contraindications ?? '—'} contraindication rules
          </p>
        </div>
      </div>

      {/* Model Readiness & Database Health */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <div className="flex items-center justify-between border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2.5">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-50 text-[#4f46e5]">
                <Cpu className="h-4 w-4" aria-hidden="true" />
              </span>
              <h3 className="text-base font-semibold text-slate-900">ML Model Readiness</h3>
            </div>
            <StatusBadge status={modelStatus ? 'primary' : 'neutral'}>
              {modelStatus?.is_synthetic ? 'Synthetic Checkpoints' : 'Status Pending'}
            </StatusBadge>
          </div>

          {loading ? (
            <p className="py-6 text-sm text-slate-500">
              Inspecting Branch A and Branch B checkpoints...
            </p>
          ) : modelStatus ? (
            <div className="mt-4 space-y-3 text-sm">
              {['mortality', 'readmission_30d'].map((ep) => {
                const info = modelStatus.branch_a?.[ep] || {};
                return (
                  <div
                    key={ep}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-100 bg-[#f6f8fc] px-4 py-3"
                  >
                    <div>
                      <p className="font-semibold text-slate-900">
                        Branch A &mdash;{' '}
                        {ep === 'mortality' ? '24h Mortality' : '30-Day Readmission'}
                      </p>
                      <p className="mt-0.5 text-xs text-slate-500">
                        Features: {info.feature_count ?? 'On-demand load'} &bull; Bio_ClinicalBERT:{' '}
                        {info.genuine_bio_clinicalbert === null
                          ? 'Checkpoint ready'
                          : info.genuine_bio_clinicalbert
                            ? 'Verified'
                            : 'Fallback'}
                      </p>
                    </div>
                    <StatusBadge status={info.checkpoints_present ? 'eligible' : 'flagged'}>
                      {info.checkpoints_present ? 'Checkpoints Ready' : 'Missing'}
                    </StatusBadge>
                  </div>
                );
              })}

              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-100 bg-[#f6f8fc] px-4 py-3">
                <div>
                  <p className="font-semibold text-slate-900">Branch B &mdash; GraphSAGE + BPR</p>
                  <p className="mt-0.5 text-xs text-slate-500">
                    Inductive Graph Ranking + Deterministic SafetyScreener
                  </p>
                </div>
                <StatusBadge
                  status={modelStatus.branch_b?.checkpoint_present ? 'eligible' : 'flagged'}
                >
                  {modelStatus.branch_b?.checkpoint_present ? 'Checkpoint Ready' : 'Missing'}
                </StatusBadge>
              </div>
            </div>
          ) : (
            <p className="py-6 text-sm text-slate-500">Model status unavailable.</p>
          )}
        </section>

        <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <div className="flex items-center justify-between border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2.5">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
                <Database className="h-4 w-4" aria-hidden="true" />
              </span>
              <h3 className="text-base font-semibold text-slate-900">
                PostgreSQL &amp; Safety Governance
              </h3>
            </div>
            <StatusBadge status={health?.status === 'ok' ? 'ok' : 'flagged'}>
              {health?.status === 'ok' ? 'Database Healthy' : 'Check Health'}
            </StatusBadge>
          </div>

          <div className="mt-4 space-y-3 text-sm">
            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-xl border border-slate-100 bg-[#f6f8fc] p-3.5">
                <p className="text-xs font-medium text-slate-500">EHR Schema</p>
                <p className="mt-1 flex items-center gap-1.5 font-semibold text-slate-900">
                  <span
                    className={`h-2 w-2 rounded-full ${health?.database?.schemas?.ehr ? 'bg-teal-500' : 'bg-rose-500'}`}
                  />
                  {health?.database?.schemas?.ehr ? 'Connected' : 'Unavailable'}
                </p>
              </div>
              <div className="rounded-xl border border-slate-100 bg-[#f6f8fc] p-3.5">
                <p className="text-xs font-medium text-slate-500">Safety Schema</p>
                <p className="mt-1 flex items-center gap-1.5 font-semibold text-slate-900">
                  <span
                    className={`h-2 w-2 rounded-full ${health?.database?.schemas?.safety ? 'bg-teal-500' : 'bg-rose-500'}`}
                  />
                  {health?.database?.schemas?.safety ? 'Connected' : 'Unavailable'}
                </p>
              </div>
            </div>

            <div className="rounded-xl border border-teal-200/70 bg-teal-50/60 p-3.5 text-xs text-slate-700">
              <div className="flex items-center gap-1.5 font-semibold text-teal-900">
                <ShieldCheck className="h-4 w-4 text-teal-700" aria-hidden="true" />
                Active Safety Reference Rules
              </div>
              <p className="mt-1 leading-relaxed text-slate-600">
                PostgreSQL safety vocabulary: {safetyCounts?.ingredients ?? 0} drug ingredients,{' '}
                {safetyCounts?.ddiRules ?? 0} DDI rules, {safetyCounts?.contraindications ?? 0}{' '}
                contraindication rules (falls back explicitly to synthetic reference fixtures when DB
                rules are empty).
              </p>
            </div>

            <div className="flex flex-wrap gap-2 pt-1">
              <Link
                to="/history"
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-100"
              >
                View Prediction History
              </Link>
              <Link
                to="/models"
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-100"
              >
                Inspect Model Provenance
              </Link>
            </div>
          </div>
        </section>
      </div>

      {/* Real-Backend Risk Comparison Visualization */}
      {chartData.length > 0 && (
        <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2.5">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-50 text-[#4f46e5]">
                <BarChart3 className="h-4 w-4" aria-hidden="true" />
              </span>
              <div>
                <h3 className="text-base font-semibold text-slate-900">
                  Calibrated Risk Comparison (%)
                </h3>
                <p className="text-xs text-slate-500">
                  Actual backend outputs from recent synthetic assessments (no synthetic fabrication)
                </p>
              </div>
            </div>
            <StatusBadge status="neutral">Calibrated Outputs</StatusBadge>
          </div>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%" minWidth={240}>
              <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 12, fill: '#475569' }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 12, fill: '#475569' }} />
                <Tooltip formatter={(value) => `${value}%`} />
                <Legend />
                <Bar dataKey="mortality" name="Mortality (%)" fill="#4f46e5" radius={[6, 6, 0, 0]} />
                <Bar
                  dataKey="readmission"
                  name="30-Day Readmission (%)"
                  fill="#0d9488"
                  radius={[6, 6, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      {/* Recent Session Assessment Activity */}
      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Recent Session Assessment Activity
            </h3>
            <p className="text-xs text-slate-500">
              De-identified summary of evaluations executed during this session (no clinical notes
              or PHI stored).
            </p>
          </div>
          {serverHistory.length > 0 && (
            <Link
              to="/history"
              className="text-xs font-semibold text-[#4f46e5] hover:text-indigo-700 hover:underline"
            >
              View {serverHistory.length} persisted audit logs &rarr;
            </Link>
          )}
        </div>

        {sessionAssessments.length === 0 ? (
          <div className="mt-4 rounded-xl border border-dashed border-slate-200 bg-[#f6f8fc]/70 p-6 text-center text-sm text-slate-500">
            No risk predictions or medication assessments have been executed in this browser session
            yet. Use <strong>Patient Assessment</strong> or <strong>Unified CDSS</strong> to run an
            evaluation.
          </div>
        ) : (
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-[#f6f8fc] text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2.5 font-semibold">Time (UTC)</th>
                  <th className="px-3 py-2.5 font-semibold">Workflow</th>
                  <th className="px-3 py-2.5 font-semibold">Mortality</th>
                  <th className="px-3 py-2.5 font-semibold">Readmission</th>
                  <th className="px-3 py-2.5 font-semibold">Candidate Breakdown</th>
                  <th className="px-3 py-2.5 font-semibold">Context</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {sessionAssessments.map((row) => (
                  <tr key={row.id} className="transition hover:bg-slate-50/70">
                    <td className="tabular-nums px-3 py-3 font-mono text-xs text-slate-600">
                      {new Date(row.timestamp).toISOString().replace('T', ' ').slice(0, 19)}
                    </td>
                    <td className="px-3 py-3 font-semibold text-slate-900">{row.type}</td>
                    <td className="tabular-nums px-3 py-3 font-mono text-xs text-slate-800">
                      {formatPct(row.mortalityProb)}
                    </td>
                    <td className="tabular-nums px-3 py-3 font-mono text-xs text-slate-800">
                      {formatPct(row.readmissionProb)}
                    </td>
                    <td className="px-3 py-3 text-xs text-slate-600">
                      {row.eligibleCount !== null
                        ? `${row.eligibleCount} eligible / ${row.flaggedCount} flagged / ${row.unresolvedCount} unresolved`
                        : '—'}
                    </td>
                    <td className="px-3 py-3">
                      <StatusBadge status="primary">
                        {row.isSynthetic ? 'Synthetic' : 'Real'}
                      </StatusBadge>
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
