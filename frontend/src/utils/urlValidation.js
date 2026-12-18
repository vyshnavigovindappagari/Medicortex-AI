export const APPROVED_OFFICIAL_DOMAINS = new Set([
  'fda.gov',
  'www.fda.gov',
  'open.fda.gov',
  'accessdata.fda.gov',
  'www.accessdata.fda.gov',
  'cdsco.gov.in',
  'www.cdsco.gov.in',
]);

/**
 * Validate an external regulatory source URL strictly against HTTPS + approved official domains.
 * Rejects javascript:, data:, http:, relative URLs, embedded credentials, malformed URLs, and
 * unapproved hosts.
 */
export function validateOfficialSourceUrl(rawUrl) {
  if (typeof rawUrl !== 'string') {
    return { valid: false, url: null, reason: 'No source URL provided.' };
  }
  const trimmed = rawUrl.trim();
  if (!trimmed || /\s/.test(trimmed)) {
    return { valid: false, url: null, reason: 'Missing or whitespace-corrupted source URL.' };
  }

  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { valid: false, url: null, reason: 'Malformed external URL.' };
  }

  if (parsed.protocol !== 'https:') {
    return {
      valid: false,
      url: null,
      reason: `Unsupported URL protocol '${parsed.protocol}'; only HTTPS is allowed.`,
    };
  }
  if (parsed.username || parsed.password) {
    return { valid: false, url: null, reason: 'Embedded URL credentials are not permitted.' };
  }

  const host = (parsed.hostname || '').toLowerCase().replace(/\.+$/, '');
  if (!host || !APPROVED_OFFICIAL_DOMAINS.has(host)) {
    return {
      valid: false,
      url: null,
      reason: `External domain '${host || 'unknown'}' is not on the approved FDA/CDSCO allowlist.`,
    };
  }

  return { valid: true, url: trimmed, reason: null };
}
