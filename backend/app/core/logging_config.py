"""Centralized backend logging configuration and secret/PHI redaction filter."""

from __future__ import annotations

import logging
import re
from typing import Any

from .config import settings

_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_KV_SECRET_RE = re.compile(
    r"\b(password|passwd|pwd|jwt_secret_key|secret_key|secret|api_key|access_token|refresh_token|authorization)\b"
    r"(\s*[:=]\s*)(['\"]?)([^\s,'\";}\]]+)\3",
    re.IGNORECASE,
)
_DB_URI_RE = re.compile(
    r"(postgres(?:ql)?(?:\+[a-z0-9_]+)?://)([^:/@\s]+):([^@\s]+)@",
    re.IGNORECASE,
)
_PHI_NOTE_RE = re.compile(
    r"\b(clinical_note_text|raw_text|note_text)\b(\s*[:=]\s*)(['\"])(.*?)\3",
    re.IGNORECASE | re.DOTALL,
)


def scrub_sensitive_text(text: str, *, extra_secrets: tuple[str, ...] = ()) -> str:
    """Scrub credentials, JWT secrets, Bearer tokens, DB URIs, and raw note snippets."""
    scrubbed = text
    for secret in extra_secrets:
        if secret and len(secret) >= 4 and "CHANGE_ME" not in secret:
            scrubbed = scrubbed.replace(secret, "[REDACTED_SECRET]")

    scrubbed = _DB_URI_RE.sub(r"\1[REDACTED_USER]:[REDACTED_PASSWORD]@", scrubbed)
    scrubbed = _BEARER_RE.sub(r"\1[REDACTED_TOKEN]", scrubbed)
    scrubbed = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", scrubbed)
    scrubbed = _PHI_NOTE_RE.sub(r"\1\2'[REDACTED_NOTE_TEXT]'", scrubbed)
    return scrubbed


class SensitiveDataRedactionFilter(logging.Filter):
    """Logging filter that strips secrets, tokens, and note text from log records."""

    def __init__(self, extra_secrets: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._explicit_secrets = extra_secrets

    def _active_secrets(self) -> tuple[str, ...]:
        secrets: list[str] = list(self._explicit_secrets)
        for attr in ("JWT_SECRET_KEY", "POSTGRES_PASSWORD", "DATABASE_URL"):
            val = getattr(settings, attr, None)
            if isinstance(val, str) and len(val) >= 4 and "CHANGE_ME" not in val:
                secrets.append(val)
        return tuple(dict.fromkeys(secrets))

    def _scrub_arg(self, arg: Any, active: tuple[str, ...]) -> Any:
        if isinstance(arg, str):
            return scrub_sensitive_text(arg, extra_secrets=active)
        if isinstance(arg, dict):
            return {k: self._scrub_arg(v, active) for k, v in arg.items()}
        if isinstance(arg, list):
            return [self._scrub_arg(v, active) for v in arg]
        if isinstance(arg, tuple):
            return tuple(self._scrub_arg(v, active) for v in arg)
        return arg

    def filter(self, record: logging.LogRecord) -> bool:
        active = self._active_secrets()
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = f"{record.msg} {record.args!r}" if record.args else str(record.msg)

        record.msg = scrub_sensitive_text(rendered, extra_secrets=active)
        record.args = None
        if record.exc_text:
            record.exc_text = scrub_sensitive_text(record.exc_text, extra_secrets=active)
        return True


def configure_logging() -> SensitiveDataRedactionFilter:
    """Attach SensitiveDataRedactionFilter across root and uvicorn logger handlers."""
    redactor = SensitiveDataRedactionFilter()
    log_level = logging.DEBUG if settings.DEBUG else logging.INFO
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
    else:
        root_logger.setLevel(log_level)

    for logger_name in ("", "uvicorn", "uvicorn.error", "uvicorn.access", "fastapi"):
        target = logging.getLogger(logger_name)
        if not any(isinstance(f, SensitiveDataRedactionFilter) for f in target.filters):
            target.addFilter(redactor)
        for handler in target.handlers:
            if not any(isinstance(f, SensitiveDataRedactionFilter) for f in handler.filters):
                handler.addFilter(redactor)

    return redactor
