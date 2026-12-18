import { useEffect, useState } from 'react';
import { Cpu, Network, RefreshCw, ShieldCheck } from 'lucide-react';
import { formatApiError } from '../api/client';
import { decisionSupportService, modelsMetadataService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { StatusBadge } from '../components/StatusBadge';

export function ModelInfoPage() {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [meta, setMeta] = useState(null);
  const [statusInfo, setStatusInfo] = useState(null);

  const loadMetadata = async () => {
    setLoading(true);
    setError('');
    try {
      const [data, runtimeStatus] = await Promise.all([
        modelsMetadataService.getMetadata(),
        decisionSupportService.getModelsStatus().catch(() => null),
      ]);
      setMeta(data);
      setStatusInfo(runtimeStatus);
    } catch (err) {
      setError(formatApiError(err, 'Failed to fetch model provenance metadata.'));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadMetadata();
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            Model Information &amp; Technical Provenance
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Centralized model architecture, algorithm versions, feature schema verification,
            calibration status, training provenance, and research limitations.
          </p>
        </div>
        <button
          type="button"
          onClick={loadMetadata}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Refresh Metadata
        </button>
      </div>

      <ErrorAlert message={error} />

      {loading ? (
        <p className="text-sm text-slate-500">Loading model metadata...</p>
      ) : meta ? (
        <div className="space-y-6">
          {/* Architecture & Dataset Provenance Overview */}
          <section className="rounded-2xl border border-indigo-200/80 bg-indigo-50/50 p-5 text-xs text-slate-700">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 font-semibold text-[#172554]">
                <ShieldCheck className="h-4 w-4 text-[#4f46e5]" aria-hidden="true" />
                Multimodal Dual-Branch Architecture &amp; Training Data Provenance
              </div>
              <StatusBadge status={meta.is_synthetic ? 'flagged_caution' : 'ok'}>
                {meta.is_synthetic ? 'Synthetic Development Cohort' : 'Clinical Cohort'}
              </StatusBadge>
            </div>
            <p className="mt-2 leading-relaxed">
              <strong>Branch A (Clinical Risk):</strong> Patient-grouped out-of-fold LightGBM +
              fine-tuned Bio_ClinicalBERT embeddings combined via Late-Fusion MLP with probability
              calibration and TreeSHAP / Captum Integrated Gradients XAI.
            </p>
            <p className="mt-1 leading-relaxed">
              <strong>Branch B (Medication Support):</strong> Inductive heterogeneous GraphSAGE +
              Bayesian Personalized Ranking (BPR) with HeteroGNNExplainer and an independent
              deterministic SafetyScreener for DDI, contraindication, allergy, organ-function, and
              dose/route checks.
            </p>
          </section>

          <div className="grid gap-4 md:grid-cols-2">
            {Object.entries(meta.branch_a || {}).map(([ep, info]) => {
              const liveEp = statusInfo?.branch_a?.[ep];
              return (
                <section
                  key={ep}
                  className="space-y-3 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs"
                >
                  <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                    <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
                      <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-indigo-50 text-[#4f46e5]">
                        <Cpu className="h-4 w-4" aria-hidden="true" />
                      </span>
                      Branch A &middot; {ep === 'mortality' ? 'mortality (24h)' : ep}
                    </h3>
                    <div className="flex items-center gap-1.5">
                      {liveEp && (
                        <StatusBadge status={liveEp.checkpoints_present ? 'eligible' : 'flagged'}>
                          {liveEp.checkpoints_present ? 'Loaded' : 'Missing'}
                        </StatusBadge>
                      )}
                      <StatusBadge status="ok">Version {info.model_version}</StatusBadge>
                    </div>
                  </div>
                  <dl className="grid grid-cols-2 gap-2.5 text-xs text-slate-700">
                    <div className="rounded-lg bg-[#f6f8fc] p-2.5">
                      <dt className="text-slate-500">Preprocessing Version</dt>
                      <dd className="mt-0.5 font-mono font-semibold">
                        {info.preprocessing_version}
                      </dd>
                    </div>
                    <div className="rounded-lg bg-[#f6f8fc] p-2.5">
                      <dt className="text-slate-500">Feature Count</dt>
                      <dd className="mt-0.5 font-mono font-semibold">{info.feature_count}</dd>
                    </div>
                    <div className="col-span-2 rounded-lg bg-[#f6f8fc] p-2.5">
                      <dt className="text-slate-500">Feature Schema SHA-256</dt>
                      <dd className="mt-0.5 break-all font-mono text-[11px]">
                        {info.feature_schema_hash}
                      </dd>
                    </div>
                    <div className="rounded-lg bg-[#f6f8fc] p-2.5">
                      <dt className="text-slate-500">Calibration Method</dt>
                      <dd className="mt-0.5 font-semibold">
                        {info.calibration_method} ({info.calibration_status})
                      </dd>
                    </div>
                    <div className="rounded-lg bg-[#f6f8fc] p-2.5">
                      <dt className="text-slate-500">Bio_ClinicalBERT Weights</dt>
                      <dd className="mt-0.5 font-mono text-[11px]">
                        {info.clinical_bert_genuine ? 'Genuine Pretrained Weights' : 'Fallback'}
                      </dd>
                    </div>
                  </dl>
                  {Array.isArray(info.limitations) && info.limitations.length > 0 && (
                    <div>
                      <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                        Documented Model Limitations
                      </p>
                      <ul className="mt-1 list-disc space-y-1 pl-4 text-[11px] text-slate-600">
                        {info.limitations.map((item, idx) => (
                          <li key={idx}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </section>
              );
            })}
          </div>

          <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
              <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
                <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
                  <Network className="h-4 w-4" aria-hidden="true" />
                </span>
                Branch B &middot; Medication GraphSAGE + BPR
              </h3>
              <div className="flex items-center gap-1.5">
                {statusInfo?.branch_b && (
                  <StatusBadge
                    status={statusInfo.branch_b.checkpoint_present ? 'eligible' : 'flagged'}
                  >
                    {statusInfo.branch_b.checkpoint_present ? 'Loaded' : 'Missing'}
                  </StatusBadge>
                )}
                <StatusBadge status="primary">v{meta.branch_b?.branch_b_version}</StatusBadge>
              </div>
            </div>
            <p className="mt-3 text-xs text-slate-600">
              Version <span className="font-mono">{meta.branch_b?.branch_b_version}</span> &middot;{' '}
              {meta.branch_b?.num_medications} normalized medication nodes &middot;{' '}
              {meta.branch_b?.num_diagnoses} diagnosis nodes &middot; Task{' '}
              <span className="font-mono">{meta.branch_b?.task_name}</span>
            </p>
            <p className="mt-2 text-xs text-slate-600">{meta.branch_b?.safety_rule_separation}</p>
            {meta.clinical_disclaimer && (
              <div className="mt-4 rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-950">
                <p className="font-semibold">Research &amp; Dataset Provenance Disclaimer</p>
                <p className="mt-1">{meta.clinical_disclaimer}</p>
              </div>
            )}
          </section>
        </div>
      ) : null}
    </div>
  );
}
