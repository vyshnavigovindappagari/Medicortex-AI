import { useEffect, useState } from 'react';
import { BookOpen, Search, ShieldAlert } from 'lucide-react';
import { formatApiError } from '../api/client';
import { ragService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { StatusBadge } from '../components/StatusBadge';

export function RagAssistantPage() {
  const [sourcesInfo, setSourcesInfo] = useState(null);
  const [question, setQuestion] = useState(
    'How does MediCortex AI prevent temporal leakage and patient split overlap?'
  );
  const [category, setCategory] = useState('');
  const [loading, setLoading] = useState(false);
  const [sourcesLoading, setSourcesLoading] = useState(true);
  const [error, setError] = useState('');
  const [response, setResponse] = useState(null);

  useEffect(() => {
    ragService
      .listSources()
      .then((res) => setSourcesInfo(res))
      .catch((err) => setError(formatApiError(err, 'Failed to load RAG source manifest.')))
      .finally(() => setSourcesLoading(false));
  }, []);

  const handleQuery = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const res = await ragService.query({
        question,
        top_k: 4,
        category: category || null,
      });
      setResponse(res);
    } catch (err) {
      setError(formatApiError(err, 'RAG query failed.'));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200/80 bg-white px-6 py-5 shadow-sm">
        <h2 className="text-xl font-bold tracking-tight text-slate-900">
          Clinical Governance &amp; Safety RAG Assistant
        </h2>
        <p className="mt-0.5 text-sm text-slate-600">
          Offline citation-grounded retrieval over approved MediCortex AI documentation and
          explicitly marked synthetic drug reference fixtures. Zero external web calls or patient PHI.
        </p>
      </div>

      <ErrorAlert message={error} />

      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
        <form onSubmit={handleQuery} className="space-y-4">
          <div className="grid gap-4 md:grid-cols-4">
            <div className="md:col-span-3">
              <label htmlFor="rag-question" className="block text-xs font-medium text-slate-700">
                Documentation or Safety Reference Question
              </label>
              <input
                id="rag-question"
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask about leakage controls, MIMIC-IV mapping, or synthetic DDI rules..."
                className="mt-1 w-full rounded-lg border border-slate-300 px-3.5 py-2 text-sm"
                required
              />
            </div>
            <div>
              <label htmlFor="rag-category" className="block text-xs font-medium text-slate-700">
                Source Filter
              </label>
              <select
                id="rag-category"
                value={category}
                onChange={(e) => setCategory(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              >
                <option value="">All Approved Sources</option>
                <option value="leakage_governance">Leakage Governance</option>
                <option value="system_architecture">System Architecture</option>
                <option value="data_dictionary">Data Dictionary</option>
                <option value="synthetic_ddi_reference">Synthetic DDI Reference</option>
                <option value="synthetic_contraindication_reference">
                  Synthetic Contraindications
                </option>
              </select>
            </div>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl bg-[#4f46e5] px-4 py-2.5 text-sm font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700 disabled:opacity-60"
          >
            <Search className="h-4 w-4" aria-hidden="true" />
            {loading ? 'Retrieving...' : 'Search Grounded Knowledge'}
          </button>
        </form>
      </section>

      {response && (
        <section className="space-y-4 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <h3 className="text-base font-semibold text-slate-900">Grounded Answer</h3>
            <div className="flex flex-wrap gap-2">
              <StatusBadge status={response.grounded ? 'ok' : 'warn'}>
                {response.grounded ? 'Grounded' : 'Insufficient Evidence'}
              </StatusBadge>
              {response.blocked_prompt_injection && (
                <StatusBadge status="danger">Prompt Injection Blocked</StatusBadge>
              )}
              <StatusBadge status="neutral">
                Top Similarity: {response.top_similarity?.toFixed(3)}
              </StatusBadge>
            </div>
          </div>

          <div className="whitespace-pre-wrap rounded-lg bg-slate-50 p-4 text-xs leading-relaxed text-slate-800">
            {response.answer}
          </div>

          <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-950">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
            <span>{response.warning}</span>
          </div>

          {response.citations?.length > 0 && (
            <div className="space-y-2">
              <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Source Citations ({response.citations.length})
              </h4>
              {response.citations.map((c) => (
                <div key={c.chunk_id} className="rounded-lg border border-slate-200 p-3 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-slate-900">
                      {c.source_path} :: {c.section_title}
                    </span>
                    <span className="font-mono text-[11px] text-slate-500">
                      {c.chunk_id} · sim {c.similarity.toFixed(3)}
                      {c.is_synthetic_reference ? ' · SYNTHETIC FIXTURE' : ''}
                    </span>
                  </div>
                  <p className="mt-1.5 text-slate-600">{c.excerpt}</p>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
        <h3 className="flex items-center gap-2.5 text-base font-semibold text-slate-900">
          <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
            <BookOpen className="h-4 w-4" aria-hidden="true" />
          </span>
          Approved Knowledge Sources ({sourcesInfo?.total_sources ?? 0} files /{' '}
          {sourcesInfo?.total_chunks ?? 0} chunks)
        </h3>
        {sourcesLoading ? (
          <p className="mt-3 text-xs text-slate-500">Loading manifest...</p>
        ) : (
          <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {(sourcesInfo?.sources || []).map((src) => (
              <div
                key={src.source_path}
                className="rounded-xl border border-slate-200/80 bg-[#f6f8fc]/70 p-3.5 text-xs"
              >
                <p className="font-mono font-semibold text-slate-900">{src.source_path}</p>
                <p className="mt-1 text-slate-500">
                  {src.category} · {src.chunk_count} chunks
                  {src.is_synthetic_reference ? ' · Synthetic Fixture' : ''}
                </p>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
