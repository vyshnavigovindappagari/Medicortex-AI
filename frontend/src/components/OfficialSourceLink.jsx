import { AlertCircle, ExternalLink } from 'lucide-react';
import { validateOfficialSourceUrl } from '../utils/urlValidation';

export function OfficialSourceLink({
  url,
  sourceName = 'Official Regulatory Source',
  label = 'Open Official Source',
  unavailableText = 'Official Source Link Unavailable',
  scopeHint = '',
  className = '',
}) {
  const { valid, url: safeUrl, reason } = validateOfficialSourceUrl(url);

  if (!valid || !safeUrl) {
    return (
      <span
        role="status"
        aria-disabled="true"
        title={reason || unavailableText}
        className={`inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-100 px-2 py-1 text-[11px] font-medium text-slate-500 ${className}`}
      >
        <AlertCircle className="h-3 w-3 shrink-0" aria-hidden="true" />
        <span>{unavailableText}</span>
      </span>
    );
  }

  return (
    <span className={`inline-flex flex-wrap items-center gap-1.5 ${className}`}>
      <a
        href={safeUrl}
        target="_blank"
        rel="noopener noreferrer"
        aria-label={`${label}: ${sourceName}`}
        title={sourceName ? `${sourceName} (${safeUrl})` : safeUrl}
        onClick={(e) => e.stopPropagation()}
        className="inline-flex items-center gap-1 font-semibold text-[#4f46e5] underline-offset-2 hover:text-indigo-800 hover:underline focus:outline-none focus:ring-2 focus:ring-[#4f46e5]/30 rounded"
      >
        <span>{label}</span>
        <ExternalLink className="h-3 w-3 shrink-0" aria-hidden="true" />
      </a>
      {scopeHint && <span className="text-[10px] text-slate-500">({scopeHint})</span>}
    </span>
  );
}
