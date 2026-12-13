import { useEffect, useState } from 'react';
import { Cpu, RefreshCw } from 'lucide-react';
import { formatApiError } from '../api/client';
import { modelsMetadataService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { StatusBadge } from '../components/StatusBadge';

export function ModelInfoPage() {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [meta, setMeta] = useState(null);

  const loadMetadata = async () => {
    setLoading(true);
    setError('');
    try {
      const data = await modelsMetadataService.getMetadata();
      setMeta(data);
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
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-200/80 bg-white px-6 py-5 shadow-sm">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            Model Provenance, Feature Schemas &amp; Calibration Metadata
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Traceable runtime artifact versions, schema SHA-256 verification, and documented
            synthetic-training limitations.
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
          <div className="grid gap-4 md:grid-cols-2">
            {Object.entries(meta.branch_a || {}).map(([ep, info]) => (
              <section
                key={ep}
                className="space-y-3 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm"
              >
                <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                  <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
                    <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-indigo-50 text-[#4f46e5]">
                      <Cpu className="h-4 w-4" aria-hidden="true" />
                    </span>
                    Branch A · {ep}
                  </h3>
                  <StatusBadge status="ok">Version {info.model_version}</StatusBadge>
                </div>
                <dl className="grid grid-cols-2 gap-2 text-xs text-slate-700">
                  <div>
                    <dt className="text-slate-500">Preprocessing</dt>
                    <dd className="font-mono font-semibold">{info.preprocessing_version}</dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Feature Count</dt>
                    <dd className="font-mono font-semibold">{info.feature_count}</dd>
                  </div>
                  <div className="col-span-2">
                    <dt className="text-slate-500">Schema SHA-256</dt>
                    <dd className="break-all font-mono text-[11px]">{info.feature_schema_hash}</dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Calibration</dt>
                    <dd className="font-semibold">
                      {info.calibration_method} ({info.calibration_status})
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Bio_ClinicalBERT</dt>
                    <dd className="font-mono text-[11px]">
                      {info.clinical_bert_genuine ? 'Genuine Pretrained Weights' : 'Fallback'}
                    </dd>
                  </div>
                </dl>
                {Array.isArray(info.limitations) && info.limitations.length > 0 && (
                  <ul className="list-disc space-y-1 pl-4 pt-2 text-[11px] text-slate-600">
                    {info.limitations.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                )}
              </section>
            ))}
          </div>

          <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
            <h3 className="text-base font-semibold text-slate-900">
              Branch B · Medication GraphSAGE + BPR
            </h3>
            <p className="mt-1 text-xs text-slate-600">
              Version <span className="font-mono">{meta.branch_b?.branch_b_version}</span> ·{' '}
              {meta.branch_b?.num_medications} normalized medication nodes ·{' '}
              {meta.branch_b?.num_diagnoses} diagnosis nodes · Task{' '}
              <span className="font-mono">{meta.branch_b?.task_name}</span>
            </p>
            <p className="mt-2 text-xs text-slate-600">{meta.branch_b?.safety_rule_separation}</p>
            {meta.clinical_disclaimer && (
              <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-950">
                <p className="font-semibold">Research Disclaimer</p>
                <p className="mt-1">{meta.clinical_disclaimer}</p>
              </div>
            )}
          </section>
        </div>
      ) : null}
    </div>
  );
}
