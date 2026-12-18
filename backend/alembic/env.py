"""Alembic environment configuration for MediCortex AI."""

from logging.config import fileConfig
from pathlib import Path
import sys

from alembic import context
from sqlalchemy import create_engine, pool
from typing import Any

# Ensure `backend/` is importable regardless of the working directory.
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.core.database import Base, EHR_SCHEMA, SAFETY_SCHEMA  # noqa: E402
import app.models  # noqa: E402, F401  # Registers all EHR and Safety ORM models

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata
TARGET_SCHEMAS = {EHR_SCHEMA, SAFETY_SCHEMA}
VERSION_TABLE_SCHEMA = "public"


def include_name(name: str | None, type_: str, parent_names: dict) -> bool:
    """Restrict Alembic autogenerate inspection to ehr, safety, and public.users."""
    if type_ == "schema":
        return name in TARGET_SCHEMAS or name in (VERSION_TABLE_SCHEMA, None)
    if type_ == "table" and parent_names.get("schema_name") in (VERSION_TABLE_SCHEMA, None):
        return name == "users"
    return True


def include_object(
    object_: Any, name: str | None, type_: str, reflected: bool, compare_to: Any
) -> bool:
    """Ignore PostgreSQL default-schema (`public` vs `None`) reflection mismatch on cross-schema FK."""
    if type_ == "foreign_key_constraint" and name in (
        "fk_clinician_reviews_clinician_user_id_users",
        "fk_medication_candidate_decisions_clinician_id_users",
        "fk_patient_medication_assessments_created_by_user_id_users",
    ):
        return False
    return True


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode using the typed database URL."""
    url = settings.build_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_schemas=True,
        include_name=include_name,
        include_object=include_object,
        version_table_schema=VERSION_TABLE_SCHEMA,
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode with a live PostgreSQL connection."""
    connectable = create_engine(
        settings.build_database_url(),
        poolclass=pool.NullPool,
    )

    try:
        with connectable.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                include_schemas=True,
                include_name=include_name,
                include_object=include_object,
                version_table_schema=VERSION_TABLE_SCHEMA,
                compare_type=True,
                compare_server_default=True,
            )

            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
