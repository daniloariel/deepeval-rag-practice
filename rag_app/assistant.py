"""The RAG pipeline: retrieve chunks, build the prompt, generate the answer.

Assistant depends on two small interfaces (rag_app/interfaces.py), not on BM25
or the Anthropic SDK. Any object with the right method can be plugged in: a fake one in a
unit test, or a wrapper that records a trace in the evals.

The system prompt is not written here: it lives in its own versioned file
(rag_app/prompts/system_prompt.txt) and is passed in, so a prompt change is a
one-file diff that can be compared against the saved baseline.
"""

import json
import time
from dataclasses import dataclass

from rag_app.interfaces import InvalidModelOutputError, Retriever, TextGenerator

# What the assistant did with the question. A fixed set of values can be
# checked with a plain assert, without asking an LLM judge.
STATUSES = ("answered", "not_found", "declined", "needs_clarification")

# The model must reply with JSON of this shape. The API enforces it
# (structured output), so the reply is never free text.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": list(STATUSES)},
        "answer": {"type": "string"},
    },
    "required": ["status", "answer"],
    "additionalProperties": False,
}

USER_PROMPT_TEMPLATE = """\
CONTEXT:
{context}

QUESTION:
{question}
"""


@dataclass(frozen=True)
class RagResponse:
    answer: str
    status: str
    # The chunks given to the LLM. Tests need them: the retrieval and
    # faithfulness metrics are computed against this list.
    retrieval_context: list[str]
    # Cost of this request: wall-clock time of the model call, and its tokens.
    latency_seconds: float
    input_tokens: int
    output_tokens: int


def parse_model_output(raw: str) -> tuple[str, str]:
    """Validate the model's JSON reply and return (status, answer)."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        raise InvalidModelOutputError(f"Model output is not valid JSON: {raw!r}") from error
    if not isinstance(data, dict):
        raise InvalidModelOutputError(f"Model output is not a JSON object: {raw!r}")
    missing = [field for field in ANSWER_SCHEMA["required"] if field not in data]
    if missing:
        raise InvalidModelOutputError(f"Model output is missing {missing}: {raw!r}")
    status, answer = data["status"], data["answer"]
    if status not in STATUSES:
        raise InvalidModelOutputError(f"Unknown status {status!r} (use one of: {STATUSES})")
    if not isinstance(answer, str) or not answer.strip():
        raise InvalidModelOutputError(f"Model output has an empty answer: {raw!r}")
    return status, answer.strip()


class Assistant:
    def __init__(self, retriever: Retriever, llm: TextGenerator, system_prompt: str):
        self._retriever = retriever
        self._llm = llm
        self._system_prompt = system_prompt

    def answer(self, question: str) -> RagResponse:
        chunks = self._retriever.retrieve(question)
        context = "\n".join(f"[{i}] {chunk}" for i, chunk in enumerate(chunks, start=1))
        user_prompt = USER_PROMPT_TEMPLATE.format(context=context, question=question)
        started = time.perf_counter()
        result = self._llm.generate(self._system_prompt, user_prompt, ANSWER_SCHEMA)
        latency_seconds = time.perf_counter() - started
        status, answer = parse_model_output(result.text)
        return RagResponse(
            answer=answer,
            status=status,
            retrieval_context=chunks,
            latency_seconds=latency_seconds,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
        )
