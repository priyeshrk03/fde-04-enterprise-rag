import os

os.environ.setdefault("TRACE_DB", ":memory:")
os.environ.setdefault("LLM_PROVIDER", "local")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.auth import User  # noqa: E402
from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.rag import RAGService  # noqa: E402

KEYS = {
    "support": "demo-support-key",
    "finance": "demo-finance-key",
    "legal": "demo-legal-key",
    "admin": "demo-admin-key",
}


@pytest.fixture(scope="session")
def settings():
    s = Settings.from_env()
    return Settings(**{**s.__dict__, "trace_db": ":memory:", "llm_provider": "local"})


@pytest.fixture(scope="session")
def service(settings):
    return RAGService(settings)


@pytest.fixture()
def client(settings):
    return TestClient(create_app(settings))


def headers(role):
    return {"X-API-Key": KEYS[role]}


def user(*groups):
    return User("test-user", frozenset(groups))
