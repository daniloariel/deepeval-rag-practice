"""Unit tests of the evaluation tooling: settings, datasets, tracing wrappers and
the report scripts. No model and no judge.

A broken dataset or a broken report script makes the evals fail for the wrong
reason, so these run on every pull request together with the app's unit tests.
"""

import pytest
from deepeval.dataset import EvaluationDataset

from compare_baseline import compare
from eval_config import (
    CURATED_DATASET_PATH,
    DEFAULT_THRESHOLDS,
    RAG_DATASET_PATH,
    load_eval_settings,
)
from goldens import CATEGORIES
from rag_app.interfaces import LLMResult
from rag_dataset import golden_names
from show_results import case_metrics, print_case, print_summary, request_cost
from tracing import TracedLLMClient, TracedRetriever
from validate_judge import agreement


def load(path) -> EvaluationDataset:
    dataset = EvaluationDataset()
    dataset.add_goldens_from_json_file(file_path=str(path))
    return dataset


def test_threshold_can_be_overridden_from_the_environment(monkeypatch):
    monkeypatch.setenv("THRESHOLD_FAITHFULNESS", "0.9")
    thresholds = load_eval_settings().thresholds

    assert thresholds["faithfulness"] == 0.9
    assert thresholds["answer_relevancy"] == DEFAULT_THRESHOLDS["answer_relevancy"]


def test_threshold_outside_zero_to_one_is_rejected(monkeypatch):
    monkeypatch.setenv("THRESHOLD_FAITHFULNESS", "1.5")
    with pytest.raises(ValueError, match="between 0 and 1"):
        load_eval_settings()


def test_curated_goldens_are_complete_and_labelled(retriever):
    goldens = load(CURATED_DATASET_PATH).goldens
    names = [golden.name for golden in goldens]
    assert len(names) == len(set(names)), "golden names must be unique"

    sections = {chunk.split(":")[0] for chunk in retriever.chunks}
    for golden in goldens:
        metadata = golden.additional_metadata
        assert golden.input.strip(), golden.name
        assert golden.expected_output.strip(), golden.name
        assert metadata["category"] in CATEGORIES, golden.name
        # A typo in expected_context would make a retrieval test fail for the wrong reason.
        for section in metadata.get("expected_context", []):
            assert section in sections, f"{golden.name}: unknown section {section!r}"
        if metadata["category"] == "common":
            assert metadata.get("key_facts"), golden.name
            assert metadata.get("expected_context"), golden.name

    assert {g.additional_metadata["category"] for g in goldens} == set(CATEGORIES)


@pytest.mark.skipif(not RAG_DATASET_PATH.exists(), reason="generate it first (README, The datasets)")
def test_generated_goldens_are_named_and_complete():
    goldens = load(RAG_DATASET_PATH).goldens
    names = [golden.name for golden in goldens]

    # The baseline comparison matches cases by name.
    assert all(names), "every generated golden needs a name"
    assert len(names) == len(set(names)), "golden names must be unique"
    for golden in goldens:
        assert golden.input.strip(), golden.name
        # Correctness and Contextual Recall read the expected answer.
        assert golden.expected_output and golden.expected_output.strip(), golden.name


class FakeRetriever:
    def retrieve(self, query: str) -> list[str]:
        return [f"chunk about {query}"]


class FakeLLM:
    model = "fake-model"
    closed = False

    def generate(self, system_prompt: str, user_prompt: str, schema: dict) -> LLMResult:
        return LLMResult(text='{"status": "answered", "answer": "ok"}', input_tokens=3, output_tokens=2)

    def close(self) -> None:
        self.closed = True


def test_tracing_wrappers_do_not_change_what_the_components_return():
    inner_llm = FakeLLM()
    traced_llm = TracedLLMClient(inner_llm)

    assert TracedRetriever(FakeRetriever(), top_k=1).retrieve("fees") == ["chunk about fees"]
    assert traced_llm.generate("system", "user", {}) == inner_llm.generate("system", "user", {})
    traced_llm.close()
    assert inner_llm.closed
    assert traced_llm.model == "fake-model"


def test_report_reads_trace_and_span_metrics():
    case = {
        "metricsData": [{"name": "Faithfulness", "score": 1.0}],
        "trace": {"retrieverSpans": [{"metricsData": [{"name": "Contextual Recall", "score": 0.5}]}]},
    }

    assert [(label, metric["score"]) for label, metric in case_metrics(case)] == [
        ("Faithfulness", 1.0),
        ("Contextual Recall [retriever]", 0.5),
    ]


def test_report_reads_latency_and_tokens_from_the_llm_span():
    # Span times are ISO 8601 strings in the run file.
    span = {
        "startTime": "2026-12-13T20:29:01.000Z",
        "endTime": "2026-12-13T20:29:02.500Z",
        "inputTokenCount": 540,
        "outputTokenCount": 30,
    }

    assert request_cost({"trace": {"llmSpans": [span]}}) == (1.5, 540, 30)
    assert request_cost({"input": "a retrieval-only case"}) is None


def test_report_survives_a_metric_that_errored(capsys):
    # An errored metric has no score: the run file leaves the key out.
    case = {
        "name": "case_a",
        "success": False,
        "input": "question",
        "metricsData": [{"name": "Faithfulness", "success": False, "threshold": 0.7, "error": "timeout"}],
    }

    print_case(case)
    print_summary([case])

    assert "error" in capsys.readouterr().out


def test_baseline_comparison_refuses_runs_with_nothing_in_common():
    with pytest.raises(SystemExit, match="Nothing to compare"):
        compare({("old_case", "Contextual Precision"): 1.0}, {("new_case", "Faithfulness"): 1.0}, 0.05)


def test_generated_goldens_get_a_unique_name_from_their_section():
    goldens = [
        {"context": ["Fees and Payments - No-show fee: A no-show costs 15 USD."]},
        {"context": ["Fees and Payments - No-show fee: A no-show costs 15 USD."]},
        {"context": ["Opening Hours - Saturday: Open from 8 to 12."]},
    ]

    assert golden_names(goldens) == ["no_show_fee_1", "no_show_fee_2", "saturday_1"]


def test_baseline_comparison_reports_the_case_that_dropped(capsys):
    baseline = {("case_a", "Faithfulness"): 1.0, ("case_b", "Faithfulness"): 1.0}
    current = {("case_a", "Faithfulness"): 1.0, ("case_b", "Faithfulness"): 0.4}

    dropped = compare(baseline, current, tolerance=0.05)

    assert dropped == 1
    assert "case_b" in capsys.readouterr().out.split("Scores that went DOWN")[1]


def test_baseline_comparison_ignores_changes_within_the_tolerance(capsys):
    baseline = {("case_a", "Faithfulness"): 0.80}
    current = {("case_a", "Faithfulness"): 0.78}

    assert compare(baseline, current, tolerance=0.05) == 0


def test_judge_agreement_counts_each_kind_of_disagreement():
    rows = [("pass", "pass"), ("fail", "fail"), ("pass", "fail"), ("fail", "pass"), ("pass", "fail")]

    assert agreement(rows) == {"agree": 2, "judge_too_strict": 2, "judge_too_lenient": 1}
