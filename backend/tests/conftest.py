"""Pytest bootstrap: isolate state BEFORE any app import.

- Point Chroma at a temp dir (never touch ./dp).
- Strip LangSmith env so tests never emit traces.
- Force tracing off on the settings object per test.
- Point DATABASE_URL at the test Postgres if not supplied by the environment.
"""

import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="dm-test-")
os.environ["LORE_DB_PERSIST_DIR"] = os.path.join(_tmp, "lore")
os.environ.setdefault("DATABASE_URL", "postgresql://dm:dm@localhost:5432/dm")
# The LLM client is constructed at import time and newer langchain-google-genai
# requires a key present (never called in tests — all LLM uses are mocked).
# Local dev supplies the real key via backend/.env; CI has neither.
os.environ.setdefault("GEMINI_API_KEY", "test-dummy-key-never-used")
# Set (not just pop) so config.py's load_dotenv() cannot re-enable tracing from .env.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGSMITH_API_KEY"] = ""
for _v in ("LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT"):
    os.environ.pop(_v, None)

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_tracking(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "langsmith_tracing", False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)


@pytest.fixture(scope="session")
def _database():
    from app.core import db

    db.init_db()
    yield
    db.close_pool()


@pytest.fixture
def db(_database):
    from app.core.db import get_pool

    def _clean():
        with get_pool().connection() as conn:
            conn.execute("TRUNCATE game_players, game_summaries, messages, games CASCADE")

    _clean()
    yield
    _clean()
