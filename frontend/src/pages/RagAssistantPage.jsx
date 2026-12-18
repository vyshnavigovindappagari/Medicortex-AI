import { useEffect, useState } from 'react';
import { BookOpen, Search, ShieldAlert } from 'lucide-react';
import { formatApiError } from '../api/client';
import { ragService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { StatusBadge } from '../components/StatusBadge';

const READABLE_DOC_TITLES = {
  'docs/leakage_controls.md': 'Temporal Safety & Data Separation Guide',
  'docs/architecture.md': 'System Architecture & Safety Design',
  'docs/data_dictionary.md': 'Clinical Data Dictionary',
  'docs/mimic_iv_source_to_target_mapping.md': 'Clinical Data Mapping Specification',
  'docs/mimic_iv_governance_and_scale_spec.md': 'Data Governance & Scale Guidelines',
  'docs/deployment_and_recovery.md': 'Operations & Recovery Guide',
  'data/reference/drugbank_ddi_sample.csv': 'Synthetic Drug Interaction Reference',
  'data/reference/contraindications_sample.csv': 'Synthetic Contraindication Rules',
};

const CATEGORY_LABELS = {
  leakage_governance: 'Data Governance',
  system_architecture: 'System Reference',
  data_dictionary: 'Data Standards',
  synthetic_ddi_reference: 'Synthetic Drug Interactions',
  synthetic_contraindication_reference: 'Synthetic Contraindications',
};

function getReadableTitle(sourcePath) {
  if (!sourcePath) return 'Approved Reference Document';
  const normalized = sourcePath.replace(/\\/g, '/');
  if (READABLE_DOC_TITLES[normalized]) {
    return READABLE_DOC_TITLES[normalized];
  }
  const filename = normalized.split('/').pop() || normalized;
  return filename
    .replace(/\.[^.]+$/, '')
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

function cleanDisplayText(raw) {
  if (!raw) return '';
  return String(raw)
    .replace(/^\s{0,3}#{1,6}\s+/gm, '')
    .replace(/\*\*(.*?)\*\*/g, '$1')
    .replace(/__(.*?)__/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/^\s*[-*+]\s+/gm, '')
    .trim();
}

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
  const [expandedCitations, setExpandedCitations] = useState({});
  const [focusedChunkId, setFocusedChunkId] = useState(null);

  useEffect(() => {
    ragService
      .listSources()
      .then((res) => setSourcesInfo(res))
      .catch((err) => setError(formatApiError(err, 'Failed to load reference library.')))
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
      setError(formatApiError(err, 'Knowledge search failed.'));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-100 pb-5">
        <h2 className="text-xl font-bold tracking-tight text-slate-900">
          Clinical Knowledge Assistant
        </h2>
        <p className="mt-0.5 text-sm text-slate-600">
          Search system documentation, data safety policies, and synthetic medication safety
          references with verifiable citations. Project documents describe system behavior only and
          do not constitute validated medical guidance.
        </p>
      </div>

      <ErrorAlert message={error} />

      <section className="rounded-2xl border border-slate-200/80 bg-[#f6f8fc]/70 p-5">
        <form onSubmit={handleQuery} className="space-y-4">
          <div className="grid gap-4 md:grid-cols-4">
            <div className="md:col-span-3">
              <label htmlFor="rag-question" className="block text-xs font-medium text-slate-700">
                Ask a Question
              </label>
              <input
                id="rag-question"
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask about patient data separation, clinical definitions, or synthetic safety rules..."
                className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-sm focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
                required
              />
            </div>
            <div>
              <label htmlFor="rag-category" className="block text-xs font-medium text-slate-700">
                Topic Filter
              </label>
              <select
                id="rag-category"
                value={category}
                onChange={(e) => setCategory(e.target.value)}
                className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm"
              >
                <option value="">All Knowledge Sources</option>
                <option value="leakage_governance">Data Governance</option>
                <option value="system_architecture">System Reference</option>
                <option value="data_dictionary">Data Standards</option>
                <option value="synthetic_ddi_reference">Synthetic Drug Interactions</option>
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
            {loading ? 'Searching...' : 'Search Knowledge'}
          </button>
        </form>
      </section>

      {response && (
        <section className="space-y-5 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3.5">
            <h3 className="text-base font-semibold text-slate-900">Knowledge Assistant Response</h3>
            <div className="flex flex-wrap gap-2">
              <StatusBadge status={response.grounded ? 'ok' : 'warn'}>
                {response.grounded ? 'Supported by Citations' : 'Insufficient Evidence'}
              </StatusBadge>
              {response.blocked_prompt_injection && (
                <StatusBadge status="danger">Unsafe Input Blocked</StatusBadge>
              )}
            </div>
          </div>

          {/* 1. Direct Answer */}
          <div className="space-y-2">
            <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              1. Direct Answer
            </h4>
            <div className="space-y-2 rounded-xl bg-[#f6f8fc] p-4 text-sm leading-relaxed text-slate-800">
              {cleanDisplayText(response.answer)
                .split('\n')
                .filter((line) => line.trim().length > 0)
                .map((paragraph, pIdx) => (
                  <p key={pIdx}>{paragraph}</p>
                ))}
            </div>
          </div>

          {/* 2. Supporting Evidence & 3. Retrieved Sources */}
          {response.citations?.length > 0 && (
            <div className="space-y-3">
              <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                2. Supporting Evidence &amp; 3. Retrieved Sources ({response.citations.length})
              </h4>
              <div className="space-y-2.5">
                {response.citations.map((c) => {
                  const isOpen =
                    Boolean(expandedCitations[c.chunk_id]) || focusedChunkId === c.chunk_id;
                  return (
                    <div
                      key={c.chunk_id}
                      id={`citation-${c.chunk_id}`}
                      className={`rounded-xl border p-3.5 text-xs transition ${
                        focusedChunkId === c.chunk_id
                          ? 'border-[#4f46e5] bg-indigo-50/40'
                          : 'border-slate-200/80 bg-white'
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-slate-900">
                          {getReadableTitle(c.source_path)} &mdash; {cleanDisplayText(c.section_title)}
                        </span>
                        <div className="flex flex-wrap items-center gap-2">
                          <StatusBadge
                            status={c.is_synthetic_reference ? 'flagged_caution' : 'primary'}
                          >
                            {c.is_synthetic_reference
                              ? 'Synthetic Safety Reference'
                              : 'System Documentation'}
                          </StatusBadge>
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedCitations((prev) => ({
                                ...prev,
                                [c.chunk_id]: !isOpen,
                              }))
                            }
                            className="font-semibold text-[#4f46e5] hover:underline"
                          >
                            {isOpen ? 'Collapse Excerpt' : 'Expand Evidence'}
                          </button>
                        </div>
                      </div>
                      <p className="mt-1.5 leading-relaxed text-slate-600">
                        {isOpen
                          ? cleanDisplayText(c.excerpt)
                          : `${cleanDisplayText(c.excerpt).slice(0, 180)}${
                              cleanDisplayText(c.excerpt).length > 180 ? '...' : ''
                            }`}
                      </p>
                    </div>
                  );
                })}
              </div>

              {/* 4. Source References */}
              <div className="rounded-xl border border-slate-200/80 bg-[#f6f8fc]/70 p-3.5 text-xs">
                <h4 className="font-semibold uppercase tracking-wide text-slate-500">
                  4. Source References
                </h4>
                <ul className="mt-2 space-y-1">
                  {response.citations.map((c) => (
                    <li key={`ref-${c.chunk_id}`}>
                      <a
                        href={`#citation-${c.chunk_id}`}
                        onClick={() => {
                          setFocusedChunkId(c.chunk_id);
                          setExpandedCitations((prev) => ({ ...prev, [c.chunk_id]: true }));
                        }}
                        className="font-medium text-[#4f46e5] hover:underline"
                      >
                        {getReadableTitle(c.source_path)} &rsaquo;{' '}
                        {cleanDisplayText(c.section_title)}
                      </a>{' '}
                      <span className="text-slate-500">
                        ({c.is_synthetic_reference ? 'Synthetic Fixture' : 'Project Docs'})
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}

          {/* 5. Additional Technical Details */}
          <details className="rounded-xl border border-slate-200/80 bg-[#f6f8fc] p-3 text-xs text-slate-600">
            <summary className="cursor-pointer font-semibold text-slate-800">
              5. Additional Technical Details
            </summary>
            <div className="mt-2 space-y-1.5 font-mono text-[11px]">
              <p>
                Top Relevance Score: {response.top_similarity?.toFixed(3)} &bull; Citations:{' '}
                {response.citations?.length ?? 0}
              </p>
              {(response.citations || []).map((c) => (
                <p key={`adv-${c.chunk_id}`}>
                  {c.chunk_id} ({c.source_path}) &bull; similarity {c.similarity.toFixed(3)}
                </p>
              ))}
            </div>
          </details>

          {/* 6. Evidence Limitations */}
          <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-950">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
            <div>
              <p className="font-semibold">6. Evidence Limitations</p>
              <p className="mt-0.5 leading-relaxed">
                {response.warning} Offline extractive retrieval only indexes approved project
                documentation and explicitly marked synthetic drug safety fixtures — it never
                invents citations or substitutes for validated medical guidelines.
              </p>
            </div>
          </div>
        </section>
      )}

      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-xs">
        <h3 className="flex items-center gap-2.5 text-base font-semibold text-slate-900">
          <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
            <BookOpen className="h-4 w-4" aria-hidden="true" />
          </span>
          Available Knowledge Sources
        </h3>
        {sourcesLoading ? (
          <p className="mt-3 text-xs text-slate-500">Loading knowledge library...</p>
        ) : (
          <div className="mt-4 space-y-4">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {(sourcesInfo?.sources || []).map((src) => (
                <div
                  key={src.source_path}
                  className="rounded-xl border border-slate-200/80 bg-[#f6f8fc]/70 p-3.5 text-xs"
                >
                  <div className="flex items-start justify-between gap-2">
                    <p className="font-semibold text-slate-900">
                      {getReadableTitle(src.source_path)}
                    </p>
                  </div>
                  <div className="mt-2 flex flex-wrap items-center gap-1.5">
                    <span className="text-slate-600">
                      {CATEGORY_LABELS[src.category] || src.category}
                    </span>
                    <StatusBadge
                      status={src.is_synthetic_reference ? 'flagged_caution' : 'neutral'}
                    >
                      {src.is_synthetic_reference ? 'Synthetic Reference' : 'System Doc'}
                    </StatusBadge>
                  </div>
                </div>
              ))}
            </div>

            {sourcesInfo && (
              <details className="rounded-xl border border-slate-200/80 bg-[#f6f8fc] p-3 text-xs text-slate-600">
                <summary className="cursor-pointer font-semibold text-slate-800">
                  Advanced Details
                </summary>
                <div className="mt-2 space-y-1 font-mono text-[11px]">
                  <p>
                    Indexed Sources: {sourcesInfo.total_sources ?? 0} files &bull;{' '}
                    {sourcesInfo.total_chunks ?? 0} sections
                  </p>
                  {(sourcesInfo.sources || []).map((src) => (
                    <p key={`meta-${src.source_path}`}>
                      {src.source_path} ({src.chunk_count} sections)
                    </p>
                  ))}
                </div>
              </details>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
