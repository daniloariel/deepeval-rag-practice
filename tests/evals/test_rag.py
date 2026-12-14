"""RAG quality on the generated dataset, scored from the trace of each request.

Each test runs the real assistant once. The trace it records is scored twice:
- the retriever span by Contextual Relevancy and Contextual Recall, so a
  retrieval failure is reported on the retriever
- the whole trace by Answer Relevancy, Faithfulness and Correctness

Run with `deepeval test run tests/evals/test_rag.py`: assert_test(golden=...)
reads the trace from DeepEval's pytest plugin, so plain pytest cannot run it.
"""

import pytest
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.tracing import next_retriever_span

from eval_config import RAG_DATASET_PATH

pytestmark = pytest.mark.quality

if not RAG_DATASET_PATH.exists():
    # Without this, a missing file would stop the collection of every eval file.
    pytest.skip(
        f"{RAG_DATASET_PATH.name} not generated yet: see docs/evaluation.md, 'The datasets'",
        allow_module_level=True,
    )

dataset = EvaluationDataset()
dataset.add_goldens_from_json_file(file_path=str(RAG_DATASET_PATH))


@pytest.mark.parametrize("golden", dataset.goldens, ids=lambda golden: golden.name)
def test_rag_answer(golden: Golden, traced_assistant, metrics):
    # Contextual Recall compares the chunks with the expected answer, so the
    # retriever span needs it too.
    with next_retriever_span(
        expected_output=golden.expected_output, metrics=metrics.retriever_span_metrics()
    ):
        traced_assistant.answer(golden.input, tags=["rag"])

    assert_test(golden=golden, metrics=metrics.rag_trace_metrics())
