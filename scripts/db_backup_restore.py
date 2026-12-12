"""PostgreSQL backup and recovery utility with SHA-256 verification for MediCortex AI.

Supports both Docker Compose (`--mode compose`) and local PostgreSQL (`--mode local`)
without hardcoding or printing database credentials.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


def sha256_file(path: Path, chunk_bytes: int = 1_048_576) -> str:
    """Compute SHA-256 hex digest of a backup archive."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _load_env_map(project_root: Path) -> dict[str, str]:
    env_vals: dict[str, str] = {}
    env_file = project_root / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            env_vals[k.strip()] = v.strip().strip('"').strip("'")
    return env_vals


def _resolve_db_identity(
    project_root: Path,
    db_name: str | None,
    db_user: str | None,
) -> tuple[str, str, str, int, str]:
    env_vals = _load_env_map(project_root)
    eff_db = db_name or os.environ.get("POSTGRES_DB") or env_vals.get("POSTGRES_DB") or "medicortex_db"
    eff_user = (
        db_user
        or os.environ.get("POSTGRES_USER")
        or env_vals.get("POSTGRES_USER")
        or "medicortex_user"
    )
    eff_host = os.environ.get("POSTGRES_HOST") or env_vals.get("POSTGRES_HOST") or "localhost"
    eff_port = int(os.environ.get("POSTGRES_PORT") or env_vals.get("POSTGRES_PORT") or 5432)
    eff_pass = os.environ.get("POSTGRES_PASSWORD") or env_vals.get("POSTGRES_PASSWORD") or ""
    return eff_db, eff_user, eff_host, eff_port, eff_pass


def _find_pg_tool(tool_name: str) -> str:
    on_path = shutil.which(tool_name)
    if on_path:
        return on_path
    exe_suffix = ".exe" if os.name == "nt" else ""
    for candidate in sorted(
        Path("C:/Program Files/PostgreSQL").glob(f"*/bin/{tool_name}{exe_suffix}"),
        reverse=True,
    ):
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"PostgreSQL client tool not found on PATH or standard install dir: {tool_name}")


def create_backup(
    *,
    mode: str = "compose",
    project_name: str = "medicortex-ai",
    output_dir: Path,
    db_name: str | None = None,
    db_user: str | None = None,
    service: str = "postgres",
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Create a compressed pg_dump (-Fc) archive with SHA-256 companion metadata."""
    root = project_root or Path(__file__).resolve().parents[1]
    eff_db, eff_user, eff_host, eff_port, eff_pass = _resolve_db_identity(root, db_name, db_user)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label = project_name if mode == "compose" else eff_host
    dump_path = output_dir / f"{label}_{eff_db}_{stamp}.dump"
    tmp_path = output_dir / f".{dump_path.name}.tmp"

    sub_env = os.environ.copy()
    if mode == "compose":
        cmd = [
            "docker",
            "compose",
            "-p",
            project_name,
            "exec",
            "-T",
            service,
            "pg_dump",
            "-U",
            eff_user,
            "-d",
            eff_db,
            "-Fc",
            "--no-owner",
            "--no-privileges",
        ]
    elif mode == "local":
        pg_dump_bin = _find_pg_tool("pg_dump")
        if eff_pass:
            sub_env["PGPASSWORD"] = eff_pass
        cmd = [
            pg_dump_bin,
            "-h",
            eff_host,
            "-p",
            str(eff_port),
            "-U",
            eff_user,
            "-d",
            eff_db,
            "-Fc",
            "--no-owner",
            "--no-privileges",
        ]
    else:
        raise ValueError(f"Unsupported backup mode: {mode!r}")

    res = subprocess.run(cmd, cwd=root, env=sub_env, capture_output=True, check=False)
    if res.returncode != 0:
        err_msg = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"pg_dump failed (exit {res.returncode}): {err_msg}")

    try:
        tmp_path.write_bytes(res.stdout)
        os.replace(tmp_path, dump_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    digest = sha256_file(dump_path)
    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "project_name": project_name,
        "database": eff_db,
        "user": eff_user,
        "dump_file": dump_path.name,
        "size_bytes": int(dump_path.stat().st_size),
        "sha256": digest,
        "format": "pg_dump_custom",
    }
    meta_path = dump_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"dump_path": str(dump_path), "meta_path": str(meta_path), "meta": meta}


def verify_backup_checksum(dump_path: Path, meta_path: Path | None = None) -> dict[str, Any]:
    """Verify SHA-256 digest of dump_path against its companion .meta.json."""
    dump_path = Path(dump_path)
    if not dump_path.is_file():
        raise FileNotFoundError(f"Backup archive not found: {dump_path}")
    target_meta = meta_path or dump_path.with_suffix(".meta.json")
    if not target_meta.is_file():
        raise FileNotFoundError(f"Backup metadata checksum file not found: {target_meta}")

    meta = json.loads(target_meta.read_text(encoding="utf-8"))
    expected = str(meta.get("sha256", "")).strip()
    actual = sha256_file(dump_path)
    if not expected or actual != expected:
        raise ValueError(
            f"Backup SHA-256 mismatch for {dump_path.name}: expected {expected!r}, got {actual!r}."
        )
    return {"verified": True, "sha256": actual, "meta": meta}


def restore_backup(
    *,
    mode: str = "compose",
    project_name: str = "medicortex-ai",
    dump_path: Path,
    db_name: str | None = None,
    db_user: str | None = None,
    service: str = "postgres",
    verify_checksum: bool = True,
    clean_first: bool = True,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Verify checksum and restore a compressed pg_dump (-Fc) archive into PostgreSQL."""
    root = project_root or Path(__file__).resolve().parents[1]
    eff_db, eff_user, eff_host, eff_port, eff_pass = _resolve_db_identity(root, db_name, db_user)
    dump_path = Path(dump_path)

    if verify_checksum:
        verify_backup_checksum(dump_path)

    sub_env = os.environ.copy()
    if mode == "compose":
        restore_flags = [
            "docker",
            "compose",
            "-p",
            project_name,
            "exec",
            "-T",
            service,
            "pg_restore",
            "-U",
            eff_user,
            "-d",
            eff_db,
            "--no-owner",
            "--no-privileges",
        ]
    elif mode == "local":
        pg_restore_bin = _find_pg_tool("pg_restore")
        if eff_pass:
            sub_env["PGPASSWORD"] = eff_pass
        restore_flags = [
            pg_restore_bin,
            "-h",
            eff_host,
            "-p",
            str(eff_port),
            "-U",
            eff_user,
            "-d",
            eff_db,
            "--no-owner",
            "--no-privileges",
        ]
    else:
        raise ValueError(f"Unsupported restore mode: {mode!r}")

    if clean_first:
        restore_flags.extend(["--clean", "--if-exists"])

    res = subprocess.run(
        restore_flags,
        cwd=root,
        env=sub_env,
        input=dump_path.read_bytes(),
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        err_msg = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"pg_restore failed (exit {res.returncode}): {err_msg}")

    return {
        "restored": True,
        "mode": mode,
        "project_name": project_name,
        "database": eff_db,
        "dump_file": str(dump_path),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MediCortex AI PostgreSQL backup & recovery CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("backup", help="Create SHA-256 verified pg_dump backup.")
    b.add_argument("--mode", default="compose", choices=["compose", "local"])
    b.add_argument("--project-name", default="medicortex-ai")
    b.add_argument("--output-dir", required=True, type=Path)
    b.add_argument("--db-name", default=None)
    b.add_argument("--db-user", default=None)
    b.add_argument("--service", default="postgres")

    r = sub.add_parser("restore", help="Verify checksum and restore pg_dump backup.")
    r.add_argument("--mode", default="compose", choices=["compose", "local"])
    r.add_argument("--project-name", default="medicortex-ai")
    r.add_argument("--backup-file", required=True, type=Path)
    r.add_argument("--db-name", default=None)
    r.add_argument("--db-user", default=None)
    r.add_argument("--service", default="postgres")
    r.add_argument("--no-clean", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "backup":
        res = create_backup(
            mode=args.mode,
            project_name=args.project_name,
            output_dir=args.output_dir,
            db_name=args.db_name,
            db_user=args.db_user,
            service=args.service,
        )
        print(json.dumps(res, indent=2))
        return 0
    res = restore_backup(
        mode=args.mode,
        project_name=args.project_name,
        dump_path=args.backup_file,
        db_name=args.db_name,
        db_user=args.db_user,
        service=args.service,
        clean_first=not args.no_clean,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
