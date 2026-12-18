export function parseValidDate(value) {
  if (value === null || value === undefined || value === '') return null;
  if (value instanceof Date) {
    return Number.isNaN(value.getTime()) ? null : value;
  }
  const ms = typeof value === 'number' ? value : Date.parse(String(value));
  if (Number.isNaN(ms) || ms <= 0) return null;
  const d = new Date(ms);
  return Number.isNaN(d.getTime()) ? null : d;
}

export function toTimestampMs(value) {
  const parsed = parseValidDate(value);
  return parsed ? parsed.getTime() : 0;
}

export function formatUtcTimestamp(value) {
  const parsed = parseValidDate(value);
  if (!parsed) return null;
  return `${parsed.toISOString().replace('T', ' ').slice(0, 19)} UTC`;
}

export function formatLocalDateTime(value) {
  const parsed = parseValidDate(value);
  if (!parsed) return 'Timestamp unavailable';
  try {
    return new Intl.DateTimeFormat(undefined, {
      year: 'numeric',
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      timeZoneName: 'short',
    }).format(parsed);
  } catch {
    return formatUtcTimestamp(parsed) || 'Timestamp unavailable';
  }
}
