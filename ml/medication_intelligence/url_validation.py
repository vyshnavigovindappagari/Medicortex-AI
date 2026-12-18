"""Strict HTTPS URL validation for official FDA and CDSCO regulatory sources."""

from __future__ import annotations

from urllib.parse import urlparse

APPROVED_OFFICIAL_DOMAINS: frozenset[str] = frozenset(
    {
        "fda.gov",
        "www.fda.gov",
        "open.fda.gov",
        "accessdata.fda.gov",
        "www.accessdata.fda.gov",
        "cdsco.gov.in",
        "www.cdsco.gov.in",
    }
)


def validate_official_source_url(raw_url: str | None) -> str | None:
    """Validate and return an HTTPS URL strictly within approved FDA/CDSCO domains.

    Rejects empty strings, relative paths, non-HTTPS schemes (`http:`, `javascript:`,
    `data:`), URLs with embedded userinfo credentials, malformed URLs, and domains not
    explicitly present in `APPROVED_OFFICIAL_DOMAINS`.
    """
    if not raw_url or not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None

    if parsed.scheme.lower() != "https":
        return None
    if parsed.username or parsed.password:
        return None
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or host not in APPROVED_OFFICIAL_DOMAINS:
        return None
    return cleaned


def is_valid_official_source_url(raw_url: str | None) -> bool:
    """Return True if `raw_url` is a valid HTTPS URL on an approved official domain."""
    return validate_official_source_url(raw_url) is not None
