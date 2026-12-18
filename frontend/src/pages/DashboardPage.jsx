import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  BarChart3,
  Clock,
  Cpu,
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
import { formatLocalDateTime, formatUtcTimestamp, toTimestampMs } from '../utils/dateUtils';

function resolveHistoryEndpointProb(record, endpoint) {
  if (!record) return null;
  if (
    record.endpoints_summary &&
    record.endpoints_summary[endpoint] !== undefined &&
    record.endpoints_summary[endpoint] !== null
  ) {
    return record.endpoints_summary[endpoint];
  }
  if (record.endpoint === endpoint) {
    return record.calibrated_probability;
  }
  return null;
}

function pickLatestMetric(candidates) {
  const valid = candidates.filter(Boolean);
  if (valid.length === 0) return null;
  valid.sort((a, b) => {
    if (b.ts !== a.ts) return b.ts - a.ts;
    if (a.source === b.source) return 0;
    return a.source === 'session' ? -1 : 1;
  });
  return valid[0];
}

export function DashboardPage() {
  const {
    sessionAssessments,
    assessmentVersion,
    lastRiskResult,
    lastMedResult,
    lastUnifiedResult,
  } = useClinicalSession();

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [healthState, setHealthState] = useState({ status: 'loading', data: null, error: null });
  const [modelState, setModelState] = useState({ status: 'loading', data: null, error: null });
  const [patientsState, setPatientsState] = useState({
    status: 'loading',
    total: null,
    error: null,
  });
  const [safetyState, setSafetyState] = useState({ status: 'loading', data: null, error: null });
  const [historyState, setHistoryState] = useState({
    status: 'loading',
    items: [],
    total: null,
    error: null,
  });

  const fetchAllTelemetry = useCallback(async () => {
    const [healthRes, modelRes, patientsRes, safetyRes, historyRes] = await Promise.allSettled([
      healthService.checkHealth(),
      decisionSupportService.getModelsStatus(),
      ehrSummaryService.getPatientsSummary(1, 0),
      ehrSummaryService.getSafetyStatus(),
      predictionHistoryService.listHistory(50),
    ]);

    const errors = [];

    if (healthRes.status === 'fulfilled' && healthRes.value && typeof healthRes.value === 'object') {
      setHealthState({ status: 'ok', data: healthRes.value, error: null });
    } else {
      const msg =
        healthRes.status === 'rejected'
          ? formatApiError(healthRes.reason, 'Health check failed.')
          : 'Health status unavailable.';
      errors.push(msg);
      setHealthState({ status: 'error', data: null, error: msg });
    }

    if (modelRes.status === 'fulfilled' && modelRes.value && modelRes.value.branch_a) {
      setModelState({ status: 'ok', data: modelRes.value, error: null });
    } else if (modelRes.status === 'rejected') {
      const msg = formatApiError(modelRes.reason, 'Model status endpoint failed.');
      errors.push(msg);
      setModelState({ status: 'error', data: null, error: msg });
    } else {
      setModelState({ status: 'error', data: null, error: 'Model readiness payload incomplete.' });
    }

    if (
      patientsRes.status === 'fulfilled' &&
      patientsRes.value &&
      typeof patientsRes.value.total === 'number'
    ) {
      setPatientsState({ status: 'ok', total: patientsRes.value.total, error: null });
    } else if (patientsRes.status === 'rejected') {
      const msg = formatApiError(patientsRes.reason, 'Patient registry unavailable.');
      errors.push(msg);
      setPatientsState({ status: 'error', total: null, error: msg });
    } else {
      setPatientsState({ status: 'ok', total: 0, error: null });
    }

    // Resolve active safety rule status cleanly, falling back to /safety/* count summary only when
    // /safety/status returns an empty stub (preserving legacy mock compatibility).
    if (safetyRes.status === 'fulfilled' && safetyRes.value?.active_rule_source) {
      setSafetyState({ status: 'ok', data: safetyRes.value, error: null });
    } else if (safetyRes.status === 'fulfilled') {
      try {
        const legacy = await ehrSummaryService.getSafetySummary();
        const ing = legacy?.ingredients?.total;
        const ddi = legacy?.ddiRules?.total;
        const contra = legacy?.contraindications?.total;
        if (typeof ing === 'number' || typeof ddi === 'number' || typeof contra === 'number') {
          setSafetyState({
            status: 'ok',
            data: {
              active_rule_source: 'postgresql_safety_orm',
              is_synthetic_rules: false,
              available: true,
              db_connected: true,
              db_ingredient_count: ing ?? 0,
              db_ddi_rule_count: ddi ?? 0,
              db_contraindication_rule_count: contra ?? 0,
              active_ingredient_count: ing ?? 0,
              active_ddi_rule_count: ddi ?? 0,
              active_contraindication_rule_count: contra ?? 0,
              db_error: null,
            },
            error: null,
          });
        } else {
          setSafetyState({
            status: 'error',
            data: null,
            error: 'Safety rule status unavailable.',
          });
        }
      } catch (legacyErr) {
        const msg = formatApiError(legacyErr, 'Safety rules endpoint unavailable.');
        errors.push(msg);
        setSafetyState({ status: 'error', data: null, error: msg });
      }
    } else {
      const msg = formatApiError(safetyRes.reason, 'Safety rules status failed.');
      errors.push(msg);
      setSafetyState({ status: 'error', data: null, error: msg });
    }

    if (historyRes.status === 'fulfilled' && Array.isArray(historyRes.value?.items)) {
      setHistoryState({
        status: 'ok',
        items: historyRes.value.items,
        total: historyRes.value.total ?? historyRes.value.items.length,
        error: null,
      });
    } else if (historyRes.status === 'fulfilled') {
      setHistoryState({ status: 'ok', items: [], total: 0, error: null });
    } else {
      const msg = formatApiError(historyRes.reason, 'Assessment history endpoint unavailable.');
      errors.push(msg);
      setHistoryState({ status: 'error', items: [], total: null, error: msg });
    }

    const coreAllFailed =
      healthRes.status === 'rejected' &&
      modelRes.status === 'rejected' &&
      patientsRes.status === 'rejected';
    setError(coreAllFailed && errors.length > 0 ? errors[0] : '');
    setLoading(false);
  }, []);

  const handleManualRefresh = () => {
    setLoading(true);
    setError('');
    void fetchAllTelemetry();
  };

  useEffect(() => {
    let cancelled = false;
    Promise.resolve().then(() => {
      if (!cancelled) {
        void fetchAllTelemetry();
      }
    });
    return () => {
      cancelled = true;
    };
  }, [fetchAllTelemetry, assessmentVersion]);

  const serverHistory = historyState.items;

  const latestMortality = useMemo(() => {
    const sessRow = sessionAssessments.find(
      (r) => r.mortalityProb !== null && r.mortalityProb !== undefined
    );
    const histRow = serverHistory.find((r) => resolveHistoryEndpointProb(r, 'mortality') !== null);
    const histProb = resolveHistoryEndpointProb(histRow, 'mortality');
    return pickLatestMetric([
      lastUnifiedResult?.risk_assessment?.mortality?.calibrated_probability !== undefined &&
      lastUnifiedResult?.risk_assessment?.mortality?.calibrated_probability !== null
        ? {
            value: lastUnifiedResult.risk_assessment.mortality.calibrated_probability,
            ts: toTimestampMs(lastUnifiedResult.generated_at_utc),
            source: 'session',
          }
        : null,
      lastRiskResult?.predictions?.mortality?.calibrated_probability !== undefined &&
      lastRiskResult?.predictions?.mortality?.calibrated_probability !== null
        ? {
            value: lastRiskResult.predictions.mortality.calibrated_probability,
            ts: toTimestampMs(lastRiskResult.generated_at_utc),
            source: 'session',
          }
        : null,
      sessRow
        ? {
            value: sessRow.mortalityProb,
            ts: toTimestampMs(sessRow.timestamp),
            source: 'session',
          }
        : null,
      histRow && histProb !== null
        ? {
            value: histProb,
            ts: toTimestampMs(histRow.prediction_created_at_utc || histRow.recorded_at_utc),
            source: 'history',
          }
        : null,
    ]);
  }, [lastUnifiedResult, lastRiskResult, sessionAssessments, serverHistory]);

  const latestReadmission = useMemo(() => {
    const sessRow = sessionAssessments.find(
      (r) => r.readmissionProb !== null && r.readmissionProb !== undefined
    );
    const histRow = serverHistory.find(
      (r) => resolveHistoryEndpointProb(r, 'readmission_30d') !== null
    );
    const histProb = resolveHistoryEndpointProb(histRow, 'readmission_30d');
    return pickLatestMetric([
      lastUnifiedResult?.risk_assessment?.readmission_30d?.calibrated_probability !== undefined &&
      lastUnifiedResult?.risk_assessment?.readmission_30d?.calibrated_probability !== null
        ? {
            value: lastUnifiedResult.risk_assessment.readmission_30d.calibrated_probability,
            ts: toTimestampMs(lastUnifiedResult.generated_at_utc),
            source: 'session',
          }
        : null,
      lastRiskResult?.predictions?.readmission_30d?.calibrated_probability !== undefined &&
      lastRiskResult?.predictions?.readmission_30d?.calibrated_probability !== null
        ? {
            value: lastRiskResult.predictions.readmission_30d.calibrated_probability,
            ts: toTimestampMs(lastRiskResult.generated_at_utc),
            source: 'session',
          }
        : null,
      sessRow
        ? {
            value: sessRow.readmissionProb,
            ts: toTimestampMs(sessRow.timestamp),
            source: 'session',
          }
        : null,
      histRow && histProb !== null
        ? {
            value: histProb,
            ts: toTimestampMs(histRow.prediction_created_at_utc || histRow.recorded_at_utc),
            source: 'history',
          }
        : null,
    ]);
  }, [lastUnifiedResult, lastRiskResult, sessionAssessments, serverHistory]);

  const latestMedSummary = useMemo(() => {
    const sessRow = sessionAssessments.find(
      (r) => r.eligibleCount !== null && r.eligibleCount !== undefined
    );
    const histRow = serverHistory.find(
      (r) => r.eligible_candidate_count !== null && r.eligible_candidate_count !== undefined
    );
    return pickLatestMetric([
      lastUnifiedResult?.medication_candidates
        ? {
            eligible: lastUnifiedResult.medication_candidates.eligible_candidates?.length ?? 0,
            flagged: lastUnifiedResult.medication_candidates.flagged_candidates?.length ?? 0,
            unresolved: lastUnifiedResult.medication_candidates.unresolved_candidates?.length ?? 0,
            ts: toTimestampMs(lastUnifiedResult.generated_at_utc),
            source: 'session',
          }
        : null,
      lastMedResult
        ? {
            eligible: lastMedResult.eligible_candidates?.length ?? 0,
            flagged: lastMedResult.flagged_candidates?.length ?? 0,
            unresolved: lastMedResult.unresolved_candidates?.length ?? 0,
            ts: toTimestampMs(lastMedResult.generated_at_utc || lastMedResult.screened_at_utc),
            source: 'session',
          }
        : null,
      sessRow
        ? {
            eligible: sessRow.eligibleCount,
            flagged: sessRow.flaggedCount ?? 0,
            unresolved: sessRow.unresolvedCount ?? 0,
            ts: toTimestampMs(sessRow.timestamp),
            source: 'session',
          }
        : null,
      histRow
        ? {
            eligible: histRow.eligible_candidate_count,
            flagged: histRow.flagged_candidate_count ?? 0,
            unresolved: histRow.unresolved_candidate_count ?? null,
            ts: toTimestampMs(histRow.prediction_created_at_utc || histRow.recorded_at_utc),
            source: 'history',
          }
        : null,
    ]);
  }, [lastUnifiedResult, lastMedResult, sessionAssessments, serverHistory]);

  const latestTimestampMs = useMemo(() => {
    const times = [
      toTimestampMs(lastRiskResult?.generated_at_utc),
      toTimestampMs(lastMedResult?.generated_at_utc || lastMedResult?.screened_at_utc),
      toTimestampMs(lastUnifiedResult?.generated_at_utc),
      ...sessionAssessments.map((s) => toTimestampMs(s.timestamp)),
      ...serverHistory.map((h) => toTimestampMs(h.prediction_created_at_utc || h.recorded_at_utc)),
    ].filter((t) => t > 0);
    return times.length > 0 ? Math.max(...times) : 0;
  }, [lastRiskResult, lastMedResult, lastUnifiedResult, sessionAssessments, serverHistory]);

  const totalCompletedAssessments = useMemo(() => {
    if (historyState.status === 'error' && sessionAssessments.length === 0) {
      return null;
    }
    const serverTotal = typeof historyState.total === 'number' ? historyState.total : 0;
    return Math.max(serverTotal, sessionAssessments.length);
  }, [historyState.status, historyState.total, sessionAssessments.length]);

  const unifiedActivityRows = useMemo(() => {
    if (sessionAssessments.length > 0) {
      return sessionAssessments.map((row) => ({
        id: row.id,
        timestamp: row.timestamp,
        type: row.type,
        mortalityProb: row.mortalityProb,
        readmissionProb: row.readmissionProb,
        eligibleCount: row.eligibleCount,
        flaggedCount: row.flaggedCount,
        unresolvedCount: row.unresolvedCount,
        isSynthetic: row.isSynthetic,
      }));
    }
    return serverHistory.slice(0, 12).map((item) => ({
      id: item.record_id,
      timestamp: item.prediction_created_at_utc || item.recorded_at_utc,
      type: item.request_type,
      mortalityProb: resolveHistoryEndpointProb(item, 'mortality'),
      readmissionProb: resolveHistoryEndpointProb(item, 'readmission_30d'),
      eligibleCount: item.eligible_candidate_count,
      flaggedCount: item.flagged_candidate_count,
      unresolvedCount: item.unresolved_candidate_count,
      isSynthetic: item.is_synthetic,
    }));
  }, [sessionAssessments, serverHistory]);

  const chartData = useMemo(() => {
    if (unifiedActivityRows.length === 0) return [];
    return [...unifiedActivityRows]
      .slice(0, 6)
      .reverse()
      .map((row, idx) => ({
        label: `#${idx + 1} ${String(row.type || 'Run').split('_')[0].split(' ')[0]}`,
        mortality:
          row.mortalityProb !== null && row.mortalityProb !== undefined
            ? Number((row.mortalityProb * 100).toFixed(1))
            : 0,
        readmission:
          row.readmissionProb !== null && row.readmissionProb !== undefined
            ? Number((row.readmissionProb * 100).toFixed(1))
            : 0,
      }));
  }, [unifiedActivityRows]);

  const health = healthState.data;
  const modelStatus = modelState.data;
  const safety = safetyState.data;

  const modelReadinessBadge = useMemo(() => {
    if (loading && modelState.status === 'loading') {
      return { status: 'neutral', label: 'Checking...' };
    }
    if (modelState.status === 'error' || !modelStatus) {
      return { status: 'flagged', label: 'Unavailable' };
    }
    return {
      status: modelStatus.is_synthetic ? 'primary' : 'ok',
      label: modelStatus.is_synthetic ? 'Synthetic Data Models' : 'Study Data Models',
    };
  }, [loading, modelState.status, modelStatus]);

  return (
    <div className="space-y-6">
      {/* Header Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            Clinical Decision Support Overview
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Monitor registered synthetic patients, completed assessments, model readiness, and safety
            rule availability.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <Link
            to="/assessment"
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#4f46e5] px-4 py-2 text-xs font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700"
          >
            New Clinical Assessment <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
          <Link
            to="/decision-support"
            className="inline-flex items-center gap-1.5 rounded-xl border border-teal-200 bg-teal-50/70 px-3.5 py-2 text-xs font-semibold text-teal-800 transition hover:bg-teal-100"
          >
            Open Decision Support
          </Link>
          <button
            type="button"
            onClick={handleManualRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
            Refresh Status
          </button>
        </div>
      </div>

      <ErrorAlert message={error} />

      {/* Summary KPI Cards */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs transition hover:shadow-md">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Completed Assessments
            </span>
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-50 text-[#4f46e5]">
              <Users className="h-4 w-4" aria-hidden="true" />
            </span>
          </div>
          <p className="tabular-nums mt-3 text-3xl font-bold text-slate-900">
            {loading && historyState.status === 'loading'
              ? '...'
              : totalCompletedAssessments !== null
                ? totalCompletedAssessments
                : 'Unavailable'}
          </p>
          <p className="mt-1.5 text-xs text-slate-500">
            {patientsState.status === 'error'
              ? 'Patient registry unavailable'
              : `${patientsState.total ?? (loading ? '...' : 0)} stored patient records`}{' '}
            &bull; {sessionAssessments.length} session run(s)
          </p>
          <p className="mt-1 flex items-center gap-1 text-[11px] text-slate-500">
            <Clock className="h-3 w-3 text-slate-400" aria-hidden="true" />
            {latestTimestampMs
              ? `Latest: ${formatLocalDateTime(latestTimestampMs)} (${formatUtcTimestamp(latestTimestampMs)})`
              : 'Latest: None recorded'}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs transition hover:shadow-md">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Latest Mortality Risk
            </span>
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-rose-50 text-rose-700">
              <HeartPulse className="h-4 w-4" aria-hidden="true" />
            </span>
          </div>
          <p className="tabular-nums mt-3 text-3xl font-bold text-slate-900">
            {latestMortality ? formatPct(latestMortality.value) : 'N/A'}
          </p>
          <p className="mt-1.5 text-xs text-slate-500">
            {latestMortality === null
              ? 'No mortality assessment recorded yet'
              : `24-hour window (${latestMortality.source === 'history' ? 'saved history' : 'active session'})`}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs transition hover:shadow-md">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Latest 30-Day Readmission
            </span>
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-amber-50 text-amber-700">
              <Activity className="h-4 w-4" aria-hidden="true" />
            </span>
          </div>
          <p className="tabular-nums mt-3 text-3xl font-bold text-slate-900">
            {latestReadmission ? formatPct(latestReadmission.value) : 'N/A'}
          </p>
          <p className="mt-1.5 text-xs text-slate-500">
            {latestReadmission === null
              ? 'No readmission assessment recorded yet'
              : `30-day window (${latestReadmission.source === 'history' ? 'saved history' : 'active session'})`}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs transition hover:shadow-md">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Medication Screening
            </span>
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-teal-50 text-teal-700">
              <Pill className="h-4 w-4" aria-hidden="true" />
            </span>
          </div>
          {latestMedSummary ? (
            <div className="mt-3 flex flex-wrap gap-1.5">
              <StatusBadge status="eligible">{latestMedSummary.eligible} Eligible</StatusBadge>
              <StatusBadge status="flagged">{latestMedSummary.flagged} Flagged</StatusBadge>
              <StatusBadge status="unresolved">
                {latestMedSummary.unresolved !== null ? `${latestMedSummary.unresolved} Unresolved` : '— Unresolved'}
              </StatusBadge>
            </div>
          ) : (
            <p className="mt-3 text-sm font-semibold text-slate-700">No candidates screened yet</p>
          )}
          <p className="mt-2 text-xs text-slate-500">
            {safetyState.status === 'error' || !safety
              ? 'Safety rules: Unavailable'
              : `Safety rules (${safety.is_synthetic_rules ? 'synthetic' : 'database'}): ${safety.active_ddi_rule_count} DDI / ${safety.active_contraindication_rule_count} contraindication`}
          </p>
        </div>
      </div>

      {/* Assessment Readiness & System Governance */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div className="flex items-center justify-between border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2.5">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-50 text-[#4f46e5]">
                <Cpu className="h-4 w-4" aria-hidden="true" />
              </span>
              <h3 className="text-base font-semibold text-slate-900">Assessment Model Readiness</h3>
            </div>
            <StatusBadge status={modelReadinessBadge.status}>
              {modelReadinessBadge.label}
            </StatusBadge>
          </div>

          {loading && modelState.status === 'loading' ? (
            <p className="py-6 text-sm text-slate-500">Checking assessment model readiness...</p>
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
                        {ep === 'mortality'
                          ? 'Branch A: In-Hospital Mortality Risk Model'
                          : 'Branch A: 30-Day Readmission Risk Model'}
                      </p>
                      <p className="mt-0.5 text-xs text-slate-500">
                        LightGBM + Bio_ClinicalBERT + Late-Fusion MLP &bull;{' '}
                        {info.loaded_in_memory ? 'Loaded in memory' : 'Ready on disk (lazy load)'}
                      </p>
                    </div>
                    <StatusBadge status={info.checkpoints_present ? 'eligible' : 'flagged'}>
                      {info.checkpoints_present ? 'Ready' : 'Missing Checkpoints'}
                    </StatusBadge>
                  </div>
                );
              })}

              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-100 bg-[#f6f8fc] px-4 py-3">
                <div>
                  <p className="font-semibold text-slate-900">
                    Branch B: Medication Candidate &amp; Safety Engine
                  </p>
                  <p className="mt-0.5 text-xs text-slate-500">
                    GraphSAGE + BPR candidate ranking &bull;{' '}
                    {modelStatus.branch_b?.loaded_in_memory
                      ? 'Loaded in memory'
                      : 'Ready on disk (lazy load)'}
                  </p>
                </div>
                <StatusBadge
                  status={modelStatus.branch_b?.checkpoint_present ? 'eligible' : 'flagged'}
                >
                  {modelStatus.branch_b?.checkpoint_present ? 'Ready' : 'Missing Checkpoint'}
                </StatusBadge>
              </div>
            </div>
          ) : (
            <p className="py-6 text-sm text-rose-700">
              Model status unavailable{modelState.error ? `: ${modelState.error}` : '.'}
            </p>
          )}
        </section>

        <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div className="flex items-center justify-between border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2.5">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
                <ShieldCheck className="h-4 w-4" aria-hidden="true" />
              </span>
              <h3 className="text-base font-semibold text-slate-900">
                System &amp; Safety Rules Status
              </h3>
            </div>
            <StatusBadge
              status={
                healthState.status === 'loading'
                  ? 'neutral'
                  : healthState.status === 'error'
                    ? 'flagged'
                    : health?.status === 'ok'
                      ? 'ok'
                      : 'flagged_caution'
              }
            >
              {healthState.status === 'loading'
                ? 'Checking...'
                : healthState.status === 'error'
                  ? 'Health Unavailable'
                  : health?.status === 'ok'
                    ? 'System Healthy'
                    : 'Database Degraded'}
            </StatusBadge>
          </div>

          <div className="mt-4 space-y-3 text-sm">
            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-xl border border-slate-100 bg-[#f6f8fc] p-3.5">
                <p className="text-xs font-medium text-slate-500">Patient Records Store</p>
                <p className="mt-1 flex items-center gap-1.5 font-semibold text-slate-900">
                  <span
                    className={`h-2 w-2 rounded-full ${
                      healthState.status === 'loading'
                        ? 'bg-slate-400'
                        : healthState.status === 'error'
                          ? 'bg-rose-500'
                          : health?.database?.connected && health?.database?.schemas?.ehr
                            ? 'bg-teal-500'
                            : 'bg-rose-500'
                    }`}
                  />
                  {healthState.status === 'loading'
                    ? 'Checking...'
                    : healthState.status === 'error'
                      ? 'Unavailable'
                      : health?.database?.connected && health?.database?.schemas?.ehr
                        ? 'Connected'
                        : 'Disconnected'}
                </p>
              </div>
              <div className="rounded-xl border border-slate-100 bg-[#f6f8fc] p-3.5">
                <p className="text-xs font-medium text-slate-500">Medication Safety Rules</p>
                <p className="mt-1 flex items-center gap-1.5 font-semibold text-slate-900">
                  <span
                    className={`h-2 w-2 rounded-full ${
                      safetyState.status === 'loading'
                        ? 'bg-slate-400'
                        : safetyState.status === 'error' || !safety?.available
                          ? 'bg-rose-500'
                          : safety?.is_synthetic_rules
                            ? 'bg-amber-500'
                            : 'bg-teal-500'
                    }`}
                  />
                  {safetyState.status === 'loading'
                    ? 'Checking...'
                    : safetyState.status === 'error' || !safety
                      ? 'Unavailable'
                      : !safety.available
                        ? 'Unavailable'
                        : safety.is_synthetic_rules
                          ? 'Active (Synthetic Fixtures)'
                          : 'Connected (Database)'}
                </p>
              </div>
            </div>

            <div className="rounded-xl border border-teal-200/70 bg-teal-50/60 p-3.5 text-xs text-slate-700">
              <div className="flex items-center gap-1.5 font-semibold text-teal-900">
                <ShieldCheck className="h-4 w-4 text-teal-700" aria-hidden="true" />
                Active Safety Reference Rules
              </div>
              {safetyState.status === 'error' || !safety ? (
                <p className="mt-1 leading-relaxed text-rose-800">
                  Unable to retrieve active safety rule status
                  {safetyState.error ? ` (${safetyState.error})` : '.'}
                </p>
              ) : (
                <p className="mt-1 leading-relaxed text-slate-600">
                  Source: <strong>{safety.active_rule_source}</strong> &bull;{' '}
                  {safety.active_ingredient_count} drug ingredients, {safety.active_ddi_rule_count}{' '}
                  DDI rules, and {safety.active_contraindication_rule_count} contraindication rules
                  active.{' '}
                  {safety.db_connected
                    ? `PostgreSQL safety schema tables contain ${safety.db_ddi_rule_count ?? 0} DDI / ${safety.db_contraindication_rule_count ?? 0} contraindication rows.`
                    : 'PostgreSQL safety tables unreachable; using active fallback status where available.'}
                </p>
              )}
            </div>

            <div className="flex flex-wrap gap-2 pt-1">
              <Link
                to="/history"
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-100"
              >
                View Assessment History
              </Link>
              <Link
                to="/models"
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-100"
              >
                Model Information &amp; Architecture
              </Link>
            </div>
          </div>
        </section>
      </div>

      {/* Real-Backend Risk Comparison Visualization */}
      {chartData.length > 0 && (
        <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2.5">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-50 text-[#4f46e5]">
                <BarChart3 className="h-4 w-4" aria-hidden="true" />
              </span>
              <div>
                <h3 className="text-base font-semibold text-slate-900">
                  Recent Risk Overview (%)
                </h3>
                <p className="text-xs text-slate-500">
                  Calibrated mortality and 30-day readmission estimates from recent assessments
                </p>
              </div>
            </div>
            <StatusBadge status="neutral">Calibrated Risk</StatusBadge>
          </div>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%" minWidth={240}>
              <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 12, fill: '#475569' }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 12, fill: '#475569' }} />
                <Tooltip formatter={(value) => `${value}%`} />
                <Legend />
                <Bar dataKey="mortality" name="Mortality Risk (%)" fill="#4f46e5" radius={[6, 6, 0, 0]} />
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

      {/* Recent Assessment Activity */}
      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-base font-semibold text-slate-900">Recent Assessment Activity</h3>
            <p className="text-xs text-slate-500">
              De-identified summary of assessments executed during this session and saved backend
              history (no clinical notes or patient identifiers retained).
            </p>
          </div>
          {serverHistory.length > 0 && (
            <Link
              to="/history"
              className="text-xs font-semibold text-[#4f46e5] hover:text-indigo-700 hover:underline"
            >
              View {historyState.total ?? serverHistory.length} saved entries &rarr;
            </Link>
          )}
        </div>

        {unifiedActivityRows.length === 0 ? (
          <div className="mt-4 rounded-xl border border-dashed border-slate-200 bg-[#f6f8fc]/70 p-6 text-center text-sm text-slate-500">
            No risk predictions or medication assessments have been executed yet. Use{' '}
            <strong>Clinical Assessment</strong> or <strong>Decision Support</strong> to evaluate a
            patient.
          </div>
        ) : (
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-[#f6f8fc] text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2.5 font-semibold">Time (UTC)</th>
                  <th className="px-3 py-2.5 font-semibold">Assessment</th>
                  <th className="px-3 py-2.5 font-semibold">Mortality Risk</th>
                  <th className="px-3 py-2.5 font-semibold">30-Day Readmission</th>
                  <th className="px-3 py-2.5 font-semibold">Medication Decision Support</th>
                  <th className="px-3 py-2.5 font-semibold">Data Basis</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {unifiedActivityRows.map((row) => (
                  <tr key={row.id} className="transition hover:bg-slate-50/70">
                    <td className="tabular-nums px-3 py-3 text-xs text-slate-600">
                      <p className="font-medium text-slate-800">
                        {formatLocalDateTime(row.timestamp)}
                      </p>
                      <p className="font-mono text-[10px] text-slate-400">
                        {formatUtcTimestamp(row.timestamp) || '—'}
                      </p>
                    </td>
                    <td className="px-3 py-3 font-semibold text-slate-900">{row.type}</td>
                    <td className="tabular-nums px-3 py-3 font-mono text-xs text-slate-800">
                      {formatPct(row.mortalityProb)}
                    </td>
                    <td className="tabular-nums px-3 py-3 font-mono text-xs text-slate-800">
                      {formatPct(row.readmissionProb)}
                    </td>
                    <td className="px-3 py-3 text-xs text-slate-600">
                      {row.eligibleCount !== null && row.eligibleCount !== undefined
                        ? `${row.eligibleCount} eligible / ${row.flaggedCount ?? 0} flagged / ${row.unresolvedCount ?? 0} unresolved`
                        : '—'}
                    </td>
                    <td className="px-3 py-3">
                      <StatusBadge status="primary">
                        {row.isSynthetic ? 'Synthetic' : 'Study Data'}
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
