"""Secure local CLI bootstrap utility to create the initial Administrator account.

Reads administrator credentials strictly from environment variables or CLI flags/prompt.
Never hardcodes default passwords, never exposes an HTTP endpoint, and never silently
elevates an existing non-admin account.
"""

from __future__ import annotations

import argparse
from getpass import getpass
import os
from pathlib import Path
import sys

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.database import SessionLocal  # noqa: E402
from backend.app.core.security import hash_password  # noqa: E402
from backend.app.models.user import User, UserRole  # noqa: E402
from backend.app.schemas.user import validate_email_value, validate_username_value  # noqa: E402


class AdminBootstrapError(RuntimeError):
    """Raised when admin bootstrap inputs or account conflict checks fail."""


def bootstrap_initial_admin(
    db: Session,
    *,
    username: str,
    email: str,
    full_name: str,
    password: str,
) -> tuple[User, bool]:
    """Create the initial active Admin account idempotently without privilege elevation.

    Returns ``(user, created)`` where ``created`` is ``False`` only if the identical
    username/email already exists as an active Admin account. Raises
    ``AdminBootstrapError`` if a conflicting non-admin account exists or inputs fail
    validation.
    """
    clean_username = validate_username_value(username)
    clean_email = validate_email_value(email)
    clean_full_name = full_name.strip()
    if not clean_full_name:
        raise AdminBootstrapError("Administrator full name cannot be blank.")
    if not password or len(password) < 8 or "CHANGE_ME" in password.upper():
        raise AdminBootstrapError(
            "Administrator password must be at least 8 characters and not a placeholder."
        )

    existing = db.execute(
        select(User).where(
            or_(User.username == clean_username, User.email == clean_email)
        )
    ).scalar_one_or_none()

    if existing is not None:
        if existing.role != UserRole.ADMIN.value:
            raise AdminBootstrapError(
                f"Account '{existing.username}' already exists with role '{existing.role}'. "
                "Refusing to silently elevate an existing non-admin account."
            )
        if existing.username != clean_username or existing.email != clean_email:
            raise AdminBootstrapError(
                "An existing admin account conflicts on username vs email."
            )
        return existing, False

    admin_user = User(
        username=clean_username,
        email=clean_email,
        full_name=clean_full_name,
        hashed_password=hash_password(password),
        role=UserRole.ADMIN.value,
        is_active=True,
    )
    db.add(admin_user)
    db.commit()
    db.refresh(admin_user)
    return admin_user, True


def _resolve_arg(cli_value: str | None, env_name: str) -> str:
    if cli_value is not None and cli_value.strip():
        return cli_value.strip()
    return os.environ.get(env_name, "").strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Securely bootstrap an initial MediCortex AI Admin user locally."
    )
    parser.add_argument(
        "--username",
        help="Admin username (or set MEDICORTEX_ADMIN_USERNAME)",
    )
    parser.add_argument(
        "--email",
        help="Admin email address (or set MEDICORTEX_ADMIN_EMAIL)",
    )
    parser.add_argument(
        "--full-name",
        help="Admin display name (or set MEDICORTEX_ADMIN_FULL_NAME)",
    )
    parser.add_argument(
        "--prompt-password",
        action="store_true",
        help="Prompt interactively for password instead of reading MEDICORTEX_ADMIN_PASSWORD.",
    )
    args = parser.parse_args(argv)

    username = _resolve_arg(args.username, "MEDICORTEX_ADMIN_USERNAME")
    email = _resolve_arg(args.email, "MEDICORTEX_ADMIN_EMAIL")
    full_name = _resolve_arg(args.full_name, "MEDICORTEX_ADMIN_FULL_NAME") or "Workspace Administrator"
    if args.prompt_password:
        password = getpass("Initial Admin password (min 8 chars): ")
    else:
        password = os.environ.get("MEDICORTEX_ADMIN_PASSWORD", "")

    if not username or not email or not password:
        print(
            "Error: Provide --username/--email (or MEDICORTEX_ADMIN_USERNAME / "
            "MEDICORTEX_ADMIN_EMAIL) and MEDICORTEX_ADMIN_PASSWORD or --prompt-password.",
            file=sys.stderr,
        )
        return 2

    db = SessionLocal()
    try:
        user, created = bootstrap_initial_admin(
            db,
            username=username,
            email=email,
            full_name=full_name,
            password=password,
        )
        status_word = "Created" if created else "Verified existing"
        print(
            f"{status_word} Admin account: user_id={user.user_id}, "
            f"username={user.username}, role={user.role}, active={user.is_active}"
        )
        return 0
    except (AdminBootstrapError, ValueError) as exc:
        print(f"Bootstrap failed: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
