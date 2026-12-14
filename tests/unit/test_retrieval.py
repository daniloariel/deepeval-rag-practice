"""Retrieval, tested alone: only the BM25 retriever runs here, never a model.

A failure in this file is a search problem by construction, and generation
cannot recover from missing context, so fix these first. The judged retrieval
metrics (Contextual Relevancy and Recall) run on the retriever span in
tests/evals/test_rag.py.
"""

import pytest
from deepeval.dataset import EvaluationDataset

from eval_config import CURATED_DATASET_PATH
from goldens import is_rag_case, mark_known_retrieval_gap, select

dataset = EvaluationDataset()
dataset.add_goldens_from_json_file(file_path=str(CURATED_DATASET_PATH))


@pytest.mark.parametrize("golden", select(dataset, "common", "edge", where=is_rag_case))
def test_retriever_finds_the_expected_sections(golden, retriever, request):
    mark_known_retrieval_gap(request, golden.name)

    chunks = retriever.retrieve(golden.input)

    assert len(chunks) == retriever.top_k
    found = [chunk.split(":")[0] for chunk in chunks]
    missing = [s for s in golden.additional_metadata["expected_context"] if s not in found]
    assert not missing, f"Not retrieved: {missing}. Retrieved instead: {found}"
