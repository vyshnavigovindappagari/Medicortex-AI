import { AlertTriangle, Info, ShieldAlert } from 'lucide-react';

export function DisclaimerBanner({
  isSynthetic = true,
  isSyntheticRules = true,
  compact = false,
}) {
  return (
    <div
      className={`rounded-xl border border-amber-200 bg-amber-50/90 text-amber-950 ${
        compact ? 'px-3.5 py-2.5 text-xs' : 'p-4 text-sm'
      }`}
      role="status"
      aria-label="Clinical decision support notice"
    >
      <div className="flex flex-wrap items-start gap-3">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
        <div className="flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-2 font-semibold">
            <span>Clinical Decision Support Research Prototype</span>
            {isSynthetic && (
              <span className="rounded-full bg-amber-200/80 px-2 py-0.5 text-[11px] font-medium text-amber-950">
                Synthetic Development Data
              </span>
            )}
            {isSyntheticRules && (
              <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-white">
                Synthetic Safety Reference Fixtures
              </span>
            )}
          </div>
          <p className="text-amber-900">
            Not clinically validated or approved for patient care. Ranked medications are candidates
            for clinician review only and never autonomous prescriptions. Deterministic safety rules
            cannot be overridden by ML scores.
          </p>
        </div>
      </div>
    </div>
  );
}

export function MissingInfoAlert({ warnings = [] }) {
  if (!warnings || warnings.length === 0) return null;
  return (
    <div
      className="rounded-xl border border-sky-200 bg-sky-50 p-4 text-sm text-sky-950"
      role="region"
      aria-label="Missing clinical information warnings"
    >
      <div className="flex items-start gap-2.5">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-700" aria-hidden="true" />
        <div className="space-y-1">
          <p className="font-semibold text-sky-950">
            Missing Clinical Information Warnings ({warnings.length})
          </p>
          <ul className="list-disc space-y-1 pl-4 text-xs text-sky-900">
            {warnings.map((w, idx) => (
              <li key={`${idx}-${w.slice(0, 20)}`}>{w}</li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}

export function ErrorAlert({ message }) {
  if (!message) return null;
  return (
    <div
      className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900"
      role="alert"
    >
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
      <span>{message}</span>
    </div>
  );
}
