"""DeepEval tracing for the assistant, added from the outside.

Each class wraps a real component and implements the same interface, so the
assistant cannot tell the difference (decorator pattern). The app code does not
import DeepEval and does not change: tracing is composed in by the evals.

One request produces one trace with two spans:

    answer (trace)                      question -> answer, retrieved chunks
    ├── retrieve   type="retriever"     query -> chunks, top_k
    └── generate   type="llm"           prompts -> JSON reply, model, tokens

The trace is what the end-to-end metrics score; the retriever span is what
the retrieval metrics score (see metrics.py). A plain assistant built by
rag_app.factory has none of this.

Manual @observe is used instead of an integration: DeepEval has no
integration for BM25 or for this app's LLM client, and one instrumentation for
every provider keeps their traces identical.
"""

import hashlib

from deepeval.tracing import (
    observe,
    update_current_span,
    update_current_trace,
    update_llm_span,
    update_retriever_span,
)

from rag_app.assistant import Assistant, RagResponse
from rag_app.interfaces import LLMClient, LLMResult, Retriever


def prompt_version(system_prompt: str) -> str:
    """Short fingerprint of the system prompt, to tell traces of two prompts apart."""
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:8]


class TracedRetriever:
    def __init__(self, inner: Retriever, top_k: int):
        self._inner = inner
        self._top_k = top_k

    @observe(type="retriever")
    def retrieve(self, query: str) -> list[str]:
        chunks = self._inner.retrieve(query)
        update_current_span(input=query, output=chunks, retrieval_context=chunks)
        update_retriever_span(embedder="bm25", top_k=self._top_k)
        return chunks


class TracedLLMClient:
    def __init__(self, inner: LLMClient):
        self._inner = inner
        self.model = inner.model

    @observe(type="llm")
    def generate(self, system_prompt: str, user_prompt: str, schema: dict) -> LLMResult:
        result = self._inner.generate(system_prompt, user_prompt, schema)
        update_current_span(
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            output=[{"role": "assistant", "content": result.text}],
        )
        update_llm_span(
            model=self.model,
            input_token_count=result.input_tokens,
            output_token_count=result.output_tokens,
        )
        return result

    def close(self) -> None:
        self._inner.close()


class TracedAssistant:
    """The trace boundary: one call to answer() is one trace."""

    def __init__(self, inner: Assistant, system_prompt: str):
        self._inner = inner
        self._prompt_version = prompt_version(system_prompt)

    @observe()
    def answer(self, question: str, tags: list[str] | None = None) -> RagResponse:
        response = self._inner.answer(question)
        update_current_trace(
            input=question,
            output=response.answer,
            retrieval_context=response.retrieval_context,
            tags=tags,
            metadata={
                "status": response.status,
                "prompt_version": self._prompt_version,
                "latency_seconds": round(response.latency_seconds, 3),
            },
        )
        return response


def build_traced_assistant(
    retriever: Retriever, llm: LLMClient, system_prompt: str, top_k: int
) -> TracedAssistant:
    assistant = Assistant(TracedRetriever(retriever, top_k), TracedLLMClient(llm), system_prompt)
    return TracedAssistant(assistant, system_prompt)
