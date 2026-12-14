"""Unit tests of the app: no model, no judge, they run in under a second.

They cover the deterministic parts of the app. Whatever can be checked with a
plain assert is checked here, and not by an LLM judge.
"""

import pytest

from rag_app.assistant import ANSWER_SCHEMA, Assistant, parse_model_output
from rag_app.config import load_settings
from rag_app.interfaces import InvalidModelOutputError, LLMResult
from rag_app.llm import create_llm_client
from rag_app.retriever import load_chunks


class FakeRetriever:
    def retrieve(self, query: str) -> list[str]:
        return ["chunk one", "chunk two"]


class FakeLLM:
    """Records what it receives and returns a fixed reply.

    It has only generate(): the assistant depends on TextGenerator, so a fake
    does not need the model name or close() of a real client.
    """

    def __init__(self, reply: str = '{"status": "answered", "answer": "fixed answer"}'):
        self.reply = reply

    def generate(self, system_prompt: str, user_prompt: str, schema: dict) -> LLMResult:
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.schema = schema
        return LLMResult(text=self.reply, input_tokens=120, output_tokens=15)


@pytest.fixture
def fake_llm():
    """Function scope: the fake records what it receives, so each test gets a clean one."""
    return FakeLLM()


def test_assistant_sends_chunks_and_question_to_the_llm(fake_llm):
    response = Assistant(FakeRetriever(), fake_llm, "the system prompt").answer("my question")

    assert response.answer == "fixed answer"
    assert response.status == "answered"
    assert response.retrieval_context == ["chunk one", "chunk two"]
    assert fake_llm.system_prompt == "the system prompt"
    assert fake_llm.schema == ANSWER_SCHEMA
    assert "[1] chunk one" in fake_llm.user_prompt
    assert "[2] chunk two" in fake_llm.user_prompt
    assert "my question" in fake_llm.user_prompt


def test_assistant_reports_latency_and_tokens(fake_llm):
    response = Assistant(FakeRetriever(), fake_llm, "prompt").answer("my question")

    assert response.input_tokens == 120
    assert response.output_tokens == 15
    assert response.latency_seconds >= 0


def test_assistant_rejects_a_reply_that_is_not_json():
    assistant = Assistant(FakeRetriever(), FakeLLM(reply="Sure! Here is your answer."), "prompt")
    with pytest.raises(InvalidModelOutputError, match="not valid JSON"):
        assistant.answer("my question")


def test_valid_model_output_is_parsed():
    raw = '{"status": "declined", "answer": "  I cannot help with that.  "}'
    assert parse_model_output(raw) == ("declined", "I cannot help with that.")


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("not json at all", "not valid JSON"),
        ('["answered", "hello"]', "not a JSON object"),
        ('{"answer": "hello"}', "missing"),
        ('{"status": "answered"}', "missing"),
        ('{"status": "maybe", "answer": "hello"}', "Unknown status"),
        ('{"status": "answered", "answer": "   "}', "empty answer"),
        ('{"status": "answered", "answer": 42}', "empty answer"),
    ],
)
def test_malformed_model_output_is_rejected(raw, message):
    with pytest.raises(InvalidModelOutputError, match=message):
        parse_model_output(raw)


def test_empty_docs_folder_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="No '## ' sections found"):
        load_chunks(tmp_path)


def test_unknown_llm_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "not-a-provider")
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        create_llm_client(load_settings())
