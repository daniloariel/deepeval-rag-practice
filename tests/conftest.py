"""Fixtures shared by the unit tests and the evals.

Tests receive their dependencies from fixtures, never build them. The
model-backed fixtures (app model, judge, metrics) are in tests/evals/conftest.py,
so the unit tests cannot reach a model by accident.

Scopes:
- session: expensive objects that are safe to share because tests only read
  them (settings, retrieval index).
- function (the default): anything a test changes, so every test gets its own.
"""

import pytest

from rag_app.config import load_settings
from rag_app.retriever import Bm25Retriever, load_chunks


@pytest.fixture(scope="session")
def settings():
    return load_settings()


@pytest.fixture(scope="session")
def retriever(settings):
    """The BM25 index over the knowledge base, built once."""
    return Bm25Retriever(load_chunks(settings.docs_dir), settings.top_k)
