from __future__ import annotations

from pathlib import Path

import pytest

from finreport_agent.config import Settings, get_settings
from finreport_agent.service import AppService

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "sample_data"


def make_settings(tmp_path: Path, **overrides) -> Settings:
    base = dict(_env_file=None, llm_api_key="", data_dir=SAMPLE, index_dir=tmp_path / "index",
                database_url="sqlite://", reports_out_dir=tmp_path / "reports", log_level="WARNING")
    base.update(overrides)
    return Settings(**base)


@pytest.fixture(scope="session")
def shared_service(tmp_path_factory) -> AppService:
    """Index once per test session (read-only tests)."""
    svc = AppService(make_settings(tmp_path_factory.mktemp("shared")))
    svc.build_index()
    return svc


@pytest.fixture
def service(tmp_path) -> AppService:
    svc = AppService(make_settings(tmp_path))
    svc.build_index()
    return svc


@pytest.fixture
def sample_dir() -> Path:
    return SAMPLE


@pytest.fixture
def env_settings(tmp_path, monkeypatch):
    """For CLI/UI tests that build settings from environment variables."""
    monkeypatch.chdir(tmp_path)
    for k, v in {"LLM_API_KEY": "", "DATA_DIR": str(SAMPLE), "INDEX_DIR": str(tmp_path / "index"),
                 "DATABASE_URL": f"sqlite:///{(tmp_path / 'm.db').as_posix()}",
                 "REPORTS_OUT_DIR": str(tmp_path / "out"), "LOG_LEVEL": "WARNING"}.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()
