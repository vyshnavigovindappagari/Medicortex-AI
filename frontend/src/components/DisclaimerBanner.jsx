import { AlertTriangle, Info, ShieldAlert } from 'lucide-react';

export function DisclaimerBanner({ isSynthetic = true, compact = false }) {
  return (
    <div
      className={`flex items-start gap-2.5 rounded-xl border border-amber-200/80 bg-amber-50/80 text-amber-950 ${
        compact ? 'px-3.5 py-2 text-xs' : 'p-3.5 text-sm'
      }`}
      role="status"
      aria-label="Clinical decision support notice"
    >
      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
      <p className="leading-relaxed text-amber-900">
        <strong className="font-semibold text-amber-950">Research Notice:</strong> Uses{' '}
        {isSynthetic ? 'synthetic development data' : 'clinical study data'} only and has not been
        clinically validated. All risk scores and medication candidates require qualified clinician
        review.
      </p>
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
            Missing Clinical Information ({warnings.length})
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
