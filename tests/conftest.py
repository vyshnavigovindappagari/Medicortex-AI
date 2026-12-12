"""Global pytest fixtures ensuring runtime history artifacts stay isolated from repo workspace."""

from __future__ import annotations

import pytest

from backend.app.core.config import get_settings


@pytest.fixture(autouse=True, scope="session")
def isolate_prediction_history_file(tmp_path_factory: pytest.TempPathFactory):
    """Redirect JSONL prediction history writes during pytest runs into a temp folder."""
    settings = get_settings()
    original_path = settings.PREDICTION_HISTORY_PATH
    temp_dir = tmp_path_factory.mktemp("runtime_history")
    settings.PREDICTION_HISTORY_PATH = str(temp_dir / "prediction_history.jsonl")
    try:
        yield
    finally:
        settings.PREDICTION_HISTORY_PATH = original_path
