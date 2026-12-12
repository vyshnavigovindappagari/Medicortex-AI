"""Unit tests for Phase 12E logging secret redaction, container hardening, and backup verification."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.core.logging_config import SensitiveDataRedactionFilter, configure_logging, scrub_sensitive_text
from scripts.db_backup_restore import sha256_file, verify_backup_checksum


def test_logging_redaction_strips_secrets_tokens_uris_and_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SensitiveDataRedactionFilter never emits JWT secrets, DB passwords, tokens, or raw notes."""
    monkeypatch.setattr(settings, "JWT_SECRET_KEY", "SuperSecretJwtKey_123456")
    monkeypatch.setattr(settings, "POSTGRES_PASSWORD", "DbPass@Word99")
    monkeypatch.setattr(settings, "DATABASE_URL", "postgresql+psycopg://user:DbPass@Word99@localhost:5432/db")

    flt = SensitiveDataRedactionFilter()
    record = logging.LogRecord(
        name="medicortex.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Auth failed secret=%s Bearer %s uri=%s note=%s",
        args=(
            "SuperSecretJwtKey_123456",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.sig",
            "postgresql+psycopg://medicortex_user:DbPass@Word99@postgres:5432/medicortex_db",
            "clinical_note_text='Patient complains of acute dyspnea'",
        ),
        exc_info=None,
    )
    assert flt.filter(record) is True
    formatted = record.getMessage()

    assert "SuperSecretJwtKey_123456" not in formatted
    assert "DbPass@Word99" not in formatted
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in formatted
    assert "Patient complains of acute dyspnea" not in formatted
    assert "[REDACTED_SECRET]" in formatted or "[REDACTED]" in formatted
    assert "[REDACTED_TOKEN]" in formatted
    assert "[REDACTED_NOTE_TEXT]" in formatted

    configured = configure_logging()
    assert isinstance(configured, SensitiveDataRedactionFilter)
    assert any(isinstance(f, SensitiveDataRedactionFilter) for f in logging.getLogger("uvicorn.access").filters)

    raw_uri = scrub_sensitive_text("connect postgresql://alice:MySecretPass!@db:5432/medicortex")
    assert "MySecretPass!" not in raw_uri


def test_docker_and_compose_security_hardening() -> None:
    """Verify non-root container user, read-only mounts, security_opt, and nginx headers exist."""
    dockerfile = (PROJECT_ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in dockerfile
    assert "https://download.pytorch.org/whl/cpu" in dockerfile
    assert "HEALTHCHECK" in dockerfile

    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "no-new-privileges:true" in compose
    assert "./ml_artifacts:/app/ml_artifacts:ro" in compose
    assert "./data/reference:/app/data/reference:ro" in compose
    assert "./data/processed:/app/data/processed:ro" in compose
    assert "./data/processed_versions:/app/data/processed_versions:ro" in compose
    assert "${JWT_SECRET_KEY:?Set JWT_SECRET_KEY" in compose
    assert "${POSTGRES_PASSWORD:?Set POSTGRES_PASSWORD" in compose

    nginx = (PROJECT_ROOT / "frontend" / "nginx.conf").read_text(encoding="utf-8")
    assert 'X-Content-Type-Options "nosniff"' in nginx
    assert 'X-Frame-Options "SAMEORIGIN"' in nginx
    assert "proxy_pass http://backend:8000/api/;" in nginx

    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".env" in dockerignore


def test_backup_checksum_verification_detects_tampering(tmp_path: Path) -> None:
    """Verify backup metadata SHA-256 verification accepts valid dumps and rejects tampered ones."""
    dump = tmp_path / "test_backup.dump"
    dump.write_bytes(b"PGDMP-SYNTHETIC-ARCHIVE-DATA-v1")
    digest = sha256_file(dump)
    meta = tmp_path / "test_backup.meta.json"
    meta.write_text(json.dumps({"sha256": digest, "database": "medicortex_db"}), encoding="utf-8")

    ok = verify_backup_checksum(dump, meta)
    assert ok["verified"] is True
    assert ok["sha256"] == digest

    dump.write_bytes(b"PGDMP-TAMPERED-ARCHIVE-DATA-v1")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_backup_checksum(dump, meta)
