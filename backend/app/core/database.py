"""SQLAlchemy 2.x PostgreSQL engine, session management, and schema metadata."""

from collections.abc import Generator
from threading import Lock
from typing import Any

from sqlalchemy import MetaData, create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import settings

EHR_SCHEMA = settings.EHR_SCHEMA
SAFETY_SCHEMA = settings.SAFETY_SCHEMA

NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Shared SQLAlchemy 2.x declarative base preserving ehr and safety schemas."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


_DB_LOCK = Lock()
_ENGINE: Engine | None = None
_SESSION_FACTORY: sessionmaker[Session] | None = None


def create_db_engine() -> Engine:
    """Create the SQLAlchemy 2.x engine for PostgreSQL using psycopg 3."""
    return create_engine(
        settings.build_database_url(),
        pool_pre_ping=True,
        echo=settings.DEBUG,
    )


def get_engine() -> Engine:
    """Lazily construct and cache the SQLAlchemy Engine on first database usage."""
    global _ENGINE
    if _ENGINE is None:
        with _DB_LOCK:
            if _ENGINE is None:
                _ENGINE = create_db_engine()
    return _ENGINE


def get_session_local() -> sessionmaker[Session]:
    """Lazily construct and cache the SQLAlchemy sessionmaker bound to get_engine()."""
    global _SESSION_FACTORY
    if _SESSION_FACTORY is None:
        active_engine = get_engine()
        with _DB_LOCK:
            if _SESSION_FACTORY is None:
                _SESSION_FACTORY = sessionmaker(
                    bind=active_engine,
                    autoflush=False,
                    autocommit=False,
                    expire_on_commit=False,
                    class_=Session,
                )
    return _SESSION_FACTORY


def SessionLocal(*args: Any, **kwargs: Any) -> Session:
    """Instantiate a scoped SQLAlchemy Session lazily without import-time DB init."""
    return get_session_local()(*args, **kwargs)


def __getattr__(name: str) -> Any:
    """Provide backward-compatible lazy attribute access for `database.engine`."""
    if name == "engine":
        return get_engine()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_database_health() -> dict[str, Any]:
    """Verify PostgreSQL connectivity and presence of ehr and safety schemas."""
    required_schemas = (EHR_SCHEMA, SAFETY_SCHEMA)
    dialect = "postgresql"
    try:
        active_engine = get_engine()
        dialect = active_engine.dialect.name
        with active_engine.connect() as connection:
            connection.execute(text("SELECT 1"))
            rows = connection.execute(
                text(
                    "SELECT schema_name FROM information_schema.schemata "
                    "WHERE schema_name IN (:ehr_schema, :safety_schema)"
                ),
                {
                    "ehr_schema": EHR_SCHEMA,
                    "safety_schema": SAFETY_SCHEMA,
                },
            ).scalars().all()
        present = set(rows)
        schemas_status = {schema: (schema in present) for schema in required_schemas}
        return {
            "connected": True,
            "dialect": dialect,
            "schemas": schemas_status,
            "error": None,
        }
    except SQLAlchemyError:
        return {
            "connected": False,
            "dialect": dialect,
            "schemas": {schema: False for schema in required_schemas},
            "error": "Database connection check failed.",
        }
    except Exception:
        return {
            "connected": False,
            "dialect": dialect,
            "schemas": {schema: False for schema in required_schemas},
            "error": "Unexpected error during database health check.",
        }
