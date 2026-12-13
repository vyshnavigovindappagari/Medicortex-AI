export function StatusBadge({ status, children }) {
  const styles = {
    ok: 'border-teal-200/80 bg-teal-50 text-teal-800',
    eligible: 'border-teal-200/80 bg-teal-50 text-teal-800',
    primary: 'border-indigo-200/80 bg-indigo-50 text-indigo-800',
    flagged_excluded_severe: 'border-rose-200/80 bg-rose-50 text-rose-800',
    flagged_caution: 'border-amber-200/80 bg-amber-50 text-amber-900',
    flagged: 'border-rose-200/80 bg-rose-50 text-rose-800',
    danger: 'border-rose-200/80 bg-rose-50 text-rose-800',
    warn: 'border-amber-200/80 bg-amber-50 text-amber-900',
    unresolved: 'border-slate-300 bg-slate-100 text-slate-800',
    not_found: 'border-sky-200 bg-sky-50 text-sky-900',
    neutral: 'border-slate-200 bg-slate-100 text-slate-700',
  };

  const cls = styles[status] || styles.neutral;
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${cls}`}
    >
      {children}
    </span>
  );
}
