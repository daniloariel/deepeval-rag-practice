"""Builds the real assistant from the settings.

Every call returns a new object: there is no module-level instance. Whoever
needs to share one (the CLI, a PyTest session fixture) decides its lifetime.
"""

from rag_app.assistant import Assistant
from rag_app.config import Settings
from rag_app.llm import create_llm_client
from rag_app.retriever import Bm25Retriever, load_chunks


def build_assistant(settings: Settings) -> Assistant:
    return Assistant(
        retriever=Bm25Retriever(load_chunks(settings.docs_dir), settings.top_k),
        llm=create_llm_client(settings),
        system_prompt=settings.system_prompt_path.read_text(encoding="utf-8"),
    )
