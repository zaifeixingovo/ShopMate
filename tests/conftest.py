from __future__ import annotations

import os
import tempfile
from pathlib import Path

_database_file = tempfile.NamedTemporaryFile(prefix="shopmate-test-", suffix=".db", delete=False)
_database_file.close()
os.environ["DATABASE_URL"] = f"sqlite:///{_database_file.name}"
os.environ["DEEPSEEK_API_KEY"] = ""
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""
os.environ["LANGFUSE_HOST"] = ""
os.environ["LANGFUSE_BASE_URL"] = ""
os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:1"
os.environ["MILVUS_LITE_PATH"] = f"{_database_file.name}.milvus.db"
os.environ["RERANKER_ENABLED"] = "false"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from shopmate.api import app  # noqa: E402
from shopmate.database import Base, engine  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client
    Base.metadata.drop_all(bind=engine)
    engine.dispose()
    Path(_database_file.name).unlink(missing_ok=True)
