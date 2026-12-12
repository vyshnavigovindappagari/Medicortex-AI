import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  Cpu,
  Database,
  HeartPulse,
  Pill,
  RefreshCw,
  ShieldCheck,
  Users,
} from 'lucide-react';
import { formatApiError } from '../api/client';
import { decisionSupportService, ehrSummaryService, healthService } from '../api/services';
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

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Clinical Decision Support Overview</h2>
          <p className="text-sm text-slate-600">
            Live backend readiness, PostgreSQL schema telemetry, and current-session assessment
            metrics.
          </p>
        </div>
        <button
          type="button"
          onClick={loadDashboard}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
        >
          <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Refresh Status
        </button>
      </div>

      <ErrorAlert message={error} />

      {/* Summary KPI Cards - strictly backed by real backend telemetry & session assessments */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Assessed Patients
            </span>
            <Users className="h-4 w-4 text-blue-700" aria-hidden="true" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {loading ? '...' : sessionAssessments.length}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Session evaluations &bull; {patientTotal ?? '—'} stored DB patient records
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Latest Mortality Risk
            </span>
            <HeartPulse className="h-4 w-4 text-rose-700" aria-hidden="true" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">{formatPct(latestMortality)}</p>
          <p className="mt-1 text-xs text-slate-500">
            {latestMortality === null
              ? 'Run a risk assessment to view calibrated probability'
              : 'Calibrated 24h admission landmark (synthetic model)'}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Latest 30-Day Readmission
            </span>
            <Activity className="h-4 w-4 text-amber-700" aria-hidden="true" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">{formatPct(latestReadmission)}</p>
          <p className="mt-1 text-xs text-slate-500">
            {latestReadmission === null
              ? 'Run a risk assessment to view calibrated probability'
              : 'Calibrated discharge landmark (synthetic model)'}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Latest Candidate Screening
            </span>
            <Pill className="h-4 w-4 text-teal-700" aria-hidden="true" />
          </div>
          {latestMedCounts ? (
            <div className="mt-2 flex flex-wrap gap-1.5">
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
            <p className="mt-2 text-sm font-medium text-slate-700">No candidates screened yet</p>
          )}
          <p className="mt-2 text-xs text-slate-500">
            DB safety counts: {safetyCounts?.ddiRules ?? '—'} DDI /{' '}
            {safetyCounts?.contraindications ?? '—'} contraindication rules
          </p>
        </div>
      </div>

      {/* Model Readiness & Database Health */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <div className="flex items-center gap-2">
              <Cpu className="h-5 w-5 text-blue-700" aria-hidden="true" />
              <h3 className="text-base font-semibold text-slate-900">ML Model Readiness</h3>
            </div>
            <StatusBadge status={modelStatus ? 'ok' : 'neutral'}>
              {modelStatus?.is_synthetic ? 'Synthetic Checkpoints' : 'Status Pending'}
            </StatusBadge>
          </div>

          {loading ? (
            <p className="py-6 text-sm text-slate-500">Inspecting Branch A and Branch B checkpoints...</p>
          ) : modelStatus ? (
            <div className="mt-4 space-y-3 text-sm">
              {['mortality', 'readmission_30d'].map((ep) => {
                const info = modelStatus.branch_a?.[ep] || {};
                return (
                  <div
                    key={ep}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-100 bg-slate-50 px-3.5 py-2.5"
                  >
                    <div>
                      <p className="font-semibold text-slate-900">
                        Branch A &mdash; {ep === 'mortality' ? '24h Mortality' : '30-Day Readmission'}
                      </p>
                      <p className="text-xs text-slate-500">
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

              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-100 bg-slate-50 px-3.5 py-2.5">
                <div>
                  <p className="font-semibold text-slate-900">Branch B &mdash; GraphSAGE + BPR</p>
                  <p className="text-xs text-slate-500">
                    Inductive Graph Ranking + Deterministic SafetyScreener
                  </p>
                </div>
                <StatusBadge status={modelStatus.branch_b?.checkpoint_present ? 'eligible' : 'flagged'}>
                  {modelStatus.branch_b?.checkpoint_present ? 'Checkpoint Ready' : 'Missing'}
                </StatusBadge>
              </div>
            </div>
          ) : (
            <p className="py-6 text-sm text-slate-500">Model status unavailable.</p>
          )}
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <div className="flex items-center gap-2">
              <Database className="h-5 w-5 text-teal-700" aria-hidden="true" />
              <h3 className="text-base font-semibold text-slate-900">PostgreSQL &amp; Safety Governance</h3>
            </div>
            <StatusBadge status={health?.status === 'ok' ? 'ok' : 'flagged'}>
              {health?.status === 'ok' ? 'Database Healthy' : 'Check Health'}
            </StatusBadge>
          </div>

          <div className="mt-4 space-y-3 text-sm">
            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
                <p className="text-xs text-slate-500">EHR Schema</p>
                <p className="mt-0.5 font-semibold text-slate-900">
                  {health?.database?.schemas?.ehr ? 'Connected' : 'Unavailable'}
                </p>
              </div>
              <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
                <p className="text-xs text-slate-500">Safety Schema</p>
                <p className="mt-0.5 font-semibold text-slate-900">
                  {health?.database?.schemas?.safety ? 'Connected' : 'Unavailable'}
                </p>
              </div>
            </div>

            <div className="rounded-lg border border-slate-100 bg-slate-50 p-3 text-xs text-slate-600">
              <div className="flex items-center gap-1.5 font-semibold text-slate-800">
                <ShieldCheck className="h-4 w-4 text-teal-700" aria-hidden="true" />
                Active Safety Reference Rules
              </div>
              <p className="mt-1">
                PostgreSQL safety vocabulary: {safetyCounts?.ingredients ?? 0} drug ingredients,{' '}
                {safetyCounts?.ddiRules ?? 0} DDI rules, {safetyCounts?.contraindications ?? 0}{' '}
                contraindication rules (falls back explicitly to synthetic reference fixtures when DB
                rules are empty).
              </p>
            </div>

            <div className="flex flex-wrap gap-2 pt-1">
              <Link
                to="/assessment"
                className="inline-flex items-center gap-1.5 rounded-lg bg-blue-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-800"
              >
                Start Patient Assessment <ArrowRight className="h-3.5 w-3.5" />
              </Link>
              <Link
                to="/decision-support"
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                Open Unified CDSS
              </Link>
            </div>
          </div>
        </section>
      </div>

      {/* Recent Session Assessment Activity */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="text-base font-semibold text-slate-900">Recent Session Assessment Activity</h3>
        <p className="text-xs text-slate-500">
          De-identified summary of evaluations executed during this session (no clinical notes or PHI
          stored).
        </p>

        {sessionAssessments.length === 0 ? (
          <div className="mt-4 rounded-lg border border-dashed border-slate-200 p-6 text-center text-sm text-slate-500">
            No risk predictions or medication assessments have been executed in this browser session
            yet. Use <strong>Patient Assessment</strong> or <strong>Unified CDSS</strong> to run an
            evaluation.
          </div>
        ) : (
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
                <tr>
                  <th className="py-2 pr-4">Time (UTC)</th>
                  <th className="py-2 pr-4">Workflow</th>
                  <th className="py-2 pr-4">Mortality</th>
                  <th className="py-2 pr-4">Readmission</th>
                  <th className="py-2 pr-4">Candidate Breakdown</th>
                  <th className="py-2">Context</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {sessionAssessments.map((row) => (
                  <tr key={row.id}>
                    <td className="py-2.5 pr-4 font-mono text-xs text-slate-600">
                      {new Date(row.timestamp).toISOString().replace('T', ' ').slice(0, 19)}
                    </td>
                    <td className="py-2.5 pr-4 font-medium text-slate-900">{row.type}</td>
                    <td className="py-2.5 pr-4 font-mono text-xs">{formatPct(row.mortalityProb)}</td>
                    <td className="py-2.5 pr-4 font-mono text-xs">
                      {formatPct(row.readmissionProb)}
                    </td>
                    <td className="py-2.5 pr-4 text-xs text-slate-600">
                      {row.eligibleCount !== null
                        ? `${row.eligibleCount} eligible / ${row.flaggedCount} flagged / ${row.unresolvedCount} unresolved`
                        : '—'}
                    </td>
                    <td className="py-2.5">
                      <StatusBadge status="neutral">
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
