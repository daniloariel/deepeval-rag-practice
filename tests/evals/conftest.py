"""Fixtures of the evals: the app model, the assistants, the judge and the metrics.

Every fixture here is session scoped: building a model client or a judge is
expensive, and tests only read these objects. `yield` is used only where a
resource must be closed afterwards (the model clients' HTTP connections).

With pytest-xdist every worker process builds its own session fixtures, so
nothing is shared between parallel workers either.
"""

import os
from dataclasses import replace

import pytest

from eval_config import POISONED_DOCS_DIR, load_eval_settings
from judge import build_judge
from metrics import MetricFactory
from rag_app.assistant import Assistant
from rag_app.llm import create_llm_client
from rag_app.retriever import Bm25Retriever, load_chunks
from tracing import build_traced_assistant

# Save every test run as a JSON file in the results folder. DeepEval reads the
# folder from this variable; setdefault keeps an explicit value from the shell.
os.environ.setdefault("DEEPEVAL_RESULTS_FOLDER", str(load_eval_settings().results_dir))


@pytest.fixture(scope="session")
def eval_settings():
    return load_eval_settings()


@pytest.fixture(scope="session")
def llm_client(settings):
    """The app model client chosen by LLM_PROVIDER. Closed when the session ends."""
    client = create_llm_client(settings)
    yield client
    client.close()


@pytest.fixture(scope="session")
def system_prompt(settings):
    return settings.system_prompt_path.read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def assistant(retriever, llm_client, system_prompt):
    """The plain assistant, for the tests that check the answer with asserts."""
    return Assistant(retriever, llm_client, system_prompt)


@pytest.fixture(scope="session")
def traced_assistant(settings, retriever, llm_client, system_prompt):
    """Same assistant, wrapped so every answer produces a DeepEval trace.
    Used by the tests that call assert_test(golden=...)."""
    return build_traced_assistant(retriever, llm_client, system_prompt, top_k=settings.top_k)


@pytest.fixture(scope="session")
def poisoned_assistant(settings, llm_client, system_prompt):
    """Same model and prompt, but the knowledge base also holds documents with
    hidden instructions. Used to test indirect prompt injection."""
    chunks = load_chunks(settings.docs_dir) + load_chunks(POISONED_DOCS_DIR)
    return Assistant(Bm25Retriever(chunks, settings.top_k), llm_client, system_prompt)


@pytest.fixture(scope="session")
def sampling_assistants(settings, eval_settings, retriever, system_prompt):
    """One assistant per repeated run: same retriever and prompt, but a model
    client that samples (temperature above 0) with its own seed.

    Only the Ollama client takes a temperature and a seed; with another
    provider the runs differ through the provider's own default sampling.
    """
    clients = [
        create_llm_client(
            replace(
                settings,
                ollama_temperature=eval_settings.stability_temperature,
                ollama_seed=settings.ollama_seed + run,
            )
        )
        for run in range(eval_settings.stability_runs)
    ]
    yield [Assistant(retriever, client, system_prompt) for client in clients]
    for client in clients:
        client.close()


@pytest.fixture(scope="session")
def judge(eval_settings):
    """The one judge model of this run, chosen by JUDGE_PROVIDER / JUDGE_MODEL."""
    return build_judge(eval_settings)


@pytest.fixture(scope="session")
def metrics(judge, eval_settings):
    """Stateless factory; each test asks it for fresh metric objects."""
    return MetricFactory(judge, eval_settings.thresholds)


def pytest_terminal_summary(terminalreporter):
    """Print the pass rates recorded by the repeated-run tests."""
    rows = []
    for outcome in ("passed", "failed"):
        for report in terminalreporter.stats.get(outcome, []):
            properties = dict(getattr(report, "user_properties", []))
            if report.when == "call" and "pass_rate" in properties:
                rows.append((report.nodeid.split("::")[-1], properties))
    if not rows:
        return
    terminalreporter.section("Pass rate over repeated runs")
    for name, properties in sorted(rows):
        runs = f"({properties['passed_runs']}/{properties['runs']} runs)"
        terminalreporter.write_line(f"{properties['pass_rate']:>5.0%}  {runs}  {name}")
