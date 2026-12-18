import { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, HelpCircle, ShieldAlert, X, XCircle } from 'lucide-react';
import { ErrorAlert } from './DisclaimerBanner';
import { StatusBadge } from './StatusBadge';

export function CandidateDecisionDialog({
  candidate,
  patientReference,
  onClose,
  onConfirmSubmit,
  submitting,
  errorMessage,
}) {
  const [selectedDecision, setSelectedDecision] = useState('More Information Required');
  const [justification, setJustification] = useState('');
  const [warningAck, setWarningAck] = useState(false);
  const [confirmStep, setConfirmStep] = useState(false);
  const [localError, setLocalError] = useState('');

  useEffect(() => {
    if (!candidate) return undefined;
    const safetyCat = candidate.safety_screening?.overall_category || 'unresolved';
    const insufficient = candidate.evidence_completeness_status === 'insufficient';
    if (safetyCat === 'eligible' && !insufficient) {
      setSelectedDecision('Approved');
    } else if (safetyCat === 'flagged') {
      setSelectedDecision('Rejected');
    } else {
      setSelectedDecision('More Information Required');
    }
    setJustification('');
    setWarningAck(false);
    setConfirmStep(false);
    setLocalError('');

    const handleKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', handleKey);
    return () => document.removeEventListener('keydown', handleKey);
  }, [candidate, onClose]);

  if (!candidate) return null;

  const safety = candidate.safety_screening || {};
  const isUnresolved = safety.overall_category === 'unresolved';
  const isInsufficient = candidate.evidence_completeness_status === 'insufficient';
  const isSevereFlagged = safety.final_eligibility_decision === 'flagged_excluded_severe';
  const isCautionFlagged = safety.overall_category === 'flagged' && !isSevereFlagged;

  const approvalBlockReasons = [];
  if (isInsufficient) {
    approvalBlockReasons.push(
      'Candidate lacks verified regulatory or clinical evidence (insufficient_evidence).'
    );
  }
  if (isUnresolved) {
    approvalBlockReasons.push(
      'Safety screening is unresolved due to missing clinical data or rule coverage.'
    );
  }
  if (isSevereFlagged) {
    approvalBlockReasons.push(
      'Candidate triggered a severe/contraindicated deterministic safety exclusion.'
    );
  }

  const approvalBlocked = approvalBlockReasons.length > 0;

  const handleContinueToConfirm = (e) => {
    e.preventDefault();
    setLocalError('');

    if (selectedDecision === 'Approved' && approvalBlocked) {
      setLocalError(approvalBlockReasons.join(' '));
      return;
    }
    if (
      (selectedDecision === 'Approved' || selectedDecision === 'Rejected') &&
      justification.trim().length < 10
    ) {
      setLocalError(
        `Please enter a meaningful clinical justification (at least 10 characters) to record '${selectedDecision}'.`
      );
      return;
    }
    if (selectedDecision === 'Approved' && isCautionFlagged && !warningAck) {
      setLocalError('You must acknowledge the flagged safety warning before approving.');
      return;
    }
    setConfirmStep(true);
  };

  const handleFinalConfirm = async () => {
    await onConfirmSubmit({
      decision_status: selectedDecision,
      clinical_justification: justification.trim(),
      warning_acknowledged: warningAck,
      expected_revision_number: candidate.current_decision?.revision_number ?? 0,
    });
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="decision-dialog-title"
        onClick={(e) => e.stopPropagation()}
        className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-2xl border border-slate-200 bg-white p-6 shadow-2xl"
      >
        <div className="flex items-start justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <h4 id="decision-dialog-title" className="text-lg font-bold text-[#172554]">
              Clinician Medication Review &mdash; {candidate.generic_name}
            </h4>
            <p className="mt-0.5 text-xs text-slate-500">
              Patient Reference: <span className="font-mono">{patientReference}</span> &bull;
              Current Revision: #{candidate.current_decision?.revision_number ?? 0}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close decision dialog"
            className="rounded-xl border border-slate-200 p-1.5 text-slate-500 hover:bg-slate-100"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="mt-4 space-y-4 text-xs">
          {/* Candidate Safety & Provenance Snapshot */}
          <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-[#f6f8fc] p-3">
            <StatusBadge status={safety.overall_category || 'unresolved'}>
              Safety: {safety.overall_category || 'unresolved'}
            </StatusBadge>
            <StatusBadge status={candidate.is_synthetic ? 'flagged_caution' : 'ok'}>
              {candidate.is_synthetic
                ? 'Synthetic Graph Vocab'
                : 'Verified Regulatory Evidence'}
            </StatusBadge>
            <span className="font-mono text-[11px] text-slate-600">
              {candidate.in_trained_model_vocab && candidate.model_score !== null
                ? `GraphSAGE Score: ${Number(candidate.model_score).toFixed(3)}`
                : 'Graph Ranking: Unavailable (Out-of-Vocab)'}
            </span>
          </div>

          {approvalBlocked && (
            <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 p-3 text-amber-950">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
              <div>
                <p className="font-semibold">Approval Policy Notice</p>
                <ul className="mt-1 list-disc space-y-0.5 pl-4">
                  {approvalBlockReasons.map((reason, idx) => (
                    <li key={idx}>{reason}</li>
                  ))}
                </ul>
              </div>
            </div>
          )}

          <ErrorAlert message={localError || errorMessage} />

          {!confirmStep ? (
            <form onSubmit={handleContinueToConfirm} className="space-y-4">
              <div>
                <p className="mb-2 font-semibold text-slate-800">Select Clinician Decision</p>
                <div className="grid gap-2 sm:grid-cols-3">
                  <button
                    type="button"
                    disabled={approvalBlocked}
                    onClick={() => setSelectedDecision('Approved')}
                    className={`flex items-center justify-center gap-1.5 rounded-xl border px-3 py-2.5 text-xs font-semibold transition ${
                      selectedDecision === 'Approved'
                        ? 'border-teal-600 bg-teal-50 text-teal-900 ring-2 ring-teal-500/20'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                    } disabled:cursor-not-allowed disabled:opacity-45`}
                  >
                    <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
                    Approve Candidate
                  </button>
                  <button
                    type="button"
                    onClick={() => setSelectedDecision('Rejected')}
                    className={`flex items-center justify-center gap-1.5 rounded-xl border px-3 py-2.5 text-xs font-semibold transition ${
                      selectedDecision === 'Rejected'
                        ? 'border-rose-600 bg-rose-50 text-rose-900 ring-2 ring-rose-500/20'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    <XCircle className="h-4 w-4" aria-hidden="true" />
                    Reject Candidate
                  </button>
                  <button
                    type="button"
                    onClick={() => setSelectedDecision('More Information Required')}
                    className={`flex items-center justify-center gap-1.5 rounded-xl border px-3 py-2.5 text-xs font-semibold transition ${
                      selectedDecision === 'More Information Required'
                        ? 'border-amber-600 bg-amber-50 text-amber-950 ring-2 ring-amber-500/20'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    <HelpCircle className="h-4 w-4" aria-hidden="true" />
                    Request More Info
                  </button>
                </div>
              </div>

              {selectedDecision === 'Approved' && isCautionFlagged && (
                <label className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50/70 p-3 text-rose-950">
                  <input
                    type="checkbox"
                    checked={warningAck}
                    onChange={(e) => setWarningAck(e.target.checked)}
                    className="mt-0.5"
                  />
                  <span>
                    <ShieldAlert className="mr-1 inline h-3.5 w-3.5" aria-hidden="true" />
                    I have reviewed the flagged interaction/contraindication warnings for{' '}
                    <strong>{candidate.generic_name}</strong> and explicitly acknowledge them.
                  </span>
                </label>
              )}

              <div>
                <label
                  htmlFor="decision-justification"
                  className="block font-semibold text-slate-800"
                >
                  Clinical Justification{' '}
                  {(selectedDecision === 'Approved' || selectedDecision === 'Rejected') && (
                    <span className="text-rose-600">* (min 10 characters)</span>
                  )}
                </label>
                <textarea
                  id="decision-justification"
                  rows={3}
                  value={justification}
                  onChange={(e) => setJustification(e.target.value)}
                  placeholder="Document clinical rationale, safety review notes, or specific missing evidence required..."
                  className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs focus:border-[#4f46e5] focus:ring-2 focus:ring-[#4f46e5]/20 focus:outline-none"
                />
              </div>

              <div className="rounded-xl border border-indigo-200 bg-indigo-50/50 p-3 text-[11px] font-medium text-[#172554]">
                Decision support only: recording an approval means approval for further clinical
                consideration and never issues a prescription or medication order.
              </div>

              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={onClose}
                  className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="rounded-xl bg-[#4f46e5] px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                >
                  Review &amp; Confirm Decision
                </button>
              </div>
            </form>
          ) : (
            <div className="space-y-4">
              <div className="rounded-xl border border-indigo-200 bg-indigo-50/70 p-4">
                <p className="font-bold text-[#172554]">Confirm Immutable Decision Submission</p>
                <p className="mt-1 text-slate-700">
                  You are recording an immutable audit entry (Revision #
                  {(candidate.current_decision?.revision_number ?? 0) + 1}) for{' '}
                  <strong>{candidate.generic_name}</strong>:
                </p>
                <ul className="mt-2 space-y-1 text-slate-800">
                  <li>
                    <strong>Decision:</strong> {selectedDecision}
                  </li>
                  <li>
                    <strong>Patient Reference:</strong> {patientReference}
                  </li>
                  <li>
                    <strong>Justification:</strong> {justification.trim() || '(none entered)'}
                  </li>
                </ul>
              </div>

              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  disabled={submitting}
                  onClick={() => setConfirmStep(false)}
                  className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  Back to Edit
                </button>
                <button
                  type="button"
                  disabled={submitting}
                  onClick={handleFinalConfirm}
                  className="rounded-xl bg-[#172554] px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-950 disabled:opacity-60"
                >
                  {submitting ? 'Submitting Decision...' : 'Confirm & Submit Decision'}
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
