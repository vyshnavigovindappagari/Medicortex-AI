import { AlertTriangle, Info, ShieldAlert } from 'lucide-react';

export function DisclaimerBanner({
  isSynthetic = true,
  isSyntheticRules = true,
  compact = false,
}) {
  return (
    <div
      className={`rounded-2xl border border-amber-200/80 bg-gradient-to-r from-amber-50 to-orange-50/60 text-amber-950 shadow-xs ${
        compact ? 'px-4 py-2.5 text-xs' : 'p-4 text-sm'
      }`}
      role="status"
      aria-label="Clinical decision support notice"
    >
      <div className="flex flex-wrap items-start gap-3">
        <div className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-amber-100 text-amber-700">
          <ShieldAlert className="h-4 w-4" aria-hidden="true" />
        </div>
        <div className="flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-2 font-semibold">
            <span>Clinical Decision Support Research Prototype</span>
            {isSynthetic && (
              <span className="rounded-full border border-amber-300/70 bg-amber-100 px-2.5 py-0.5 text-[11px] font-semibold text-amber-950">
                Synthetic Development Data
              </span>
            )}
            {isSyntheticRules && (
              <span className="rounded-full bg-[#172554] px-2.5 py-0.5 text-[11px] font-semibold text-teal-200">
                Synthetic Safety Reference Fixtures
              </span>
            )}
          </div>
          <p className="text-amber-900/90 leading-relaxed">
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
      className="rounded-2xl border border-sky-200 bg-sky-50/90 p-4 text-sm text-sky-950 shadow-xs"
      role="region"
      aria-label="Missing clinical information warnings"
    >
      <div className="flex items-start gap-3">
        <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-sky-100 text-sky-700">
          <Info className="h-4 w-4" aria-hidden="true" />
        </div>
        <div className="space-y-1.5">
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
      className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900 shadow-xs"
      role="alert"
    >
      <div className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-rose-100 text-rose-700">
        <AlertTriangle className="h-4 w-4" aria-hidden="true" />
      </div>
      <span className="pt-0.5">{message}</span>
    </div>
  );
}
