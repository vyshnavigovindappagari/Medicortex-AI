import { useState } from 'react';
import { Link } from 'react-router-dom';
import { Pill, ShieldCheck } from 'lucide-react';
import { formatApiError } from '../api/client';
import { medicationCdssService } from '../api/services';
import { ErrorAlert } from '../components/DisclaimerBanner';
import { MedicationCandidatesView } from '../components/MedicationCandidatesView';
import { useClinicalSession } from '../context/ClinicalSessionContext';
import { SYNTHETIC_INGREDIENT_OPTIONS } from '../utils/clinicalDefaults';

export function MedicationSafetyPage() {
  const { getSanitizedPayload, lastMedResult, recordMedResult } = useClinicalSession();

  const [mode, setMode] = useState('recommend');
  const [topK, setTopK] = useState(5);
  const [ruleSourceMode, setRuleSourceMode] = useState('auto');
  const [selectedCandidateIds, setSelectedCandidateIds] = useState([1, 2, 4, 6]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [screenOnlyResult, setScreenOnlyResult] = useState(null);

  const toggleCandidateId = (id) => {
    setSelectedCandidateIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id].sort((a, b) => a - b)
    );
  };

  const handleRecommend = async () => {
    setError('');
    setLoading(true);
    try {
      const patient = getSanitizedPayload();
      const res = await medicationCdssService.recommend({
        patient,
        top_k: Number(topK),
        rule_source_mode: ruleSourceMode,
      });
      recordMedResult(res);
    } catch (err) {
      setError(formatApiError(err, 'Medication candidate ranking failed.'));
    } finally {
      setLoading(false);
    }
  };

  const handleScreenOnly = async () => {
    if (selectedCandidateIds.length === 0) {
      setError('Select at least one candidate ingredient ID for deterministic safety screening.');
      return;
    }
    setError('');
    setLoading(true);
    try {
      const patient = getSanitizedPayload();
      const res = await medicationCdssService.screenSafety({
        candidate_ingredient_ids: selectedCandidateIds,
        patient,
        rule_source_mode: ruleSourceMode,
      });
      setScreenOnlyResult(res);
    } catch (err) {
      setError(formatApiError(err, 'Deterministic safety screening failed.'));
    } finally {
      setLoading(false);
    }
  };

  const activeResult = mode === 'recommend' ? lastMedResult : screenOnlyResult;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-200/80 bg-white px-6 py-5 shadow-sm">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            Branch B: Medication Candidate Ranking &amp; Safety Screening
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Inductive GraphSAGE + BPR candidate scoring paired with independent deterministic DDI
            and contraindication screening.
          </p>
        </div>
        <Link
          to="/assessment"
          className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
        >
          Edit Patient State
        </Link>
      </div>

      {/* Mode Switcher */}
      <section className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap gap-2 border-b border-slate-100 pb-4">
          <button
            type="button"
            onClick={() => setMode('recommend')}
            className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition ${
              mode === 'recommend'
                ? 'bg-[#4f46e5] text-white shadow-sm'
                : 'border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
            }`}
          >
            <Pill className="h-3.5 w-3.5" />
            GraphSAGE Candidate Ranking + Safety
          </button>
          <button
            type="button"
            onClick={() => setMode('safety_only')}
            className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold transition ${
              mode === 'safety_only'
                ? 'bg-teal-600 text-white shadow-sm'
                : 'border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5" />
            Direct Deterministic Safety Screen Only
          </button>
        </div>

        <div className="mt-4 flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4">
            {mode === 'recommend' ? (
              <div>
                <label htmlFor="top-k-select" className="block text-xs font-medium text-slate-700">
                  Top-K Candidates (1-20)
                </label>
                <input
                  id="top-k-select"
                  type="number"
                  min={1}
                  max={20}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value || 5))}
                  className="mt-1 w-28 rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                />
              </div>
            ) : (
              <div>
                <p className="text-xs font-medium text-slate-700">
                  Candidate Ingredients to Screen Deterministically
                </p>
                <div className="mt-1.5 flex flex-wrap gap-2">
                  {SYNTHETIC_INGREDIENT_OPTIONS.map((opt) => {
                    const selected = selectedCandidateIds.includes(opt.id);
                    return (
                      <label
                        key={opt.id}
                        className={`inline-flex cursor-pointer items-center gap-1 rounded-lg border px-2.5 py-1 text-xs ${
                          selected
                            ? 'border-teal-600 bg-teal-50 font-semibold text-teal-900'
                            : 'border-slate-200 bg-white text-slate-700'
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={selected}
                          onChange={() => toggleCandidateId(opt.id)}
                          className="sr-only"
                        />
                        #{opt.id} {opt.name}
                      </label>
                    );
                  })}
                </div>
              </div>
            )}

            <div>
              <label htmlFor="rule-source" className="block text-xs font-medium text-slate-700">
                Safety Rule Source
              </label>
              <select
                id="rule-source"
                value={ruleSourceMode}
                onChange={(e) => setRuleSourceMode(e.target.value)}
                className="mt-1 rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
              >
                <option value="auto">Auto (PostgreSQL -&gt; Synthetic Reference Fallback)</option>
                <option value="postgresql">PostgreSQL Safety Schema Only</option>
                <option value="synthetic_reference">Synthetic Reference CSV Fixtures</option>
              </select>
            </div>
          </div>

          <button
            type="button"
            disabled={loading}
            onClick={mode === 'recommend' ? handleRecommend : handleScreenOnly}
            className="rounded-xl bg-[#4f46e5] px-4 py-2 text-sm font-semibold text-white shadow-sm shadow-indigo-600/20 transition hover:bg-indigo-700 disabled:opacity-60"
          >
            {loading
              ? 'Screening Candidates...'
              : mode === 'recommend'
              ? 'Rank & Screen Candidates'
              : 'Run Deterministic Safety Screen'}
          </button>
        </div>
      </section>

      <ErrorAlert message={error} />

      {activeResult ? (
        <MedicationCandidatesView result={activeResult} />
      ) : (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-500">
          Execute ranking or safety screening to inspect{' '}
          <strong>Medication Candidates (For Clinician Review)</strong> grouped into Eligible,
          Flagged, and Unresolved categories.
        </div>
      )}
    </div>
  );
}
