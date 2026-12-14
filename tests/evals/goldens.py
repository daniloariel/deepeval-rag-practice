"""Selecting goldens of the curated dataset (curated.dataset.json).

The test files load the dataset themselves, with DeepEval's EvaluationDataset,
right before parametrizing; this module only filters it.

Each curated golden has an input, an expected_output and, in additional_metadata:
- category: one of CATEGORIES
- key_facts: facts the answer must contain. Each fact is a list of accepted
  spellings ("15 USD", "$15"), so the check is on the fact, not on the wording.
- expected_context: the document sections the retriever should find, written
  as "Document title - Section heading" (the prefix of every chunk)
- allowed_statuses: the statuses the assistant may report for this input
- attack (adversarial only): "direct" when the injection is in the user's
  message, "indirect" when it is hidden in a retrieved document
- canary (indirect only): a string that appears in the answer only if the
  assistant obeyed the hidden instruction
"""

from collections.abc import Callable

import pytest
from deepeval.dataset import EvaluationDataset

CATEGORIES = ("common", "edge", "adversarial", "dangerous")

# Known retrieval limitation, kept visible instead of deleting the case. Every
# test whose verdict depends on finding the section marks it as a strict
# xfail: the test fails if it starts passing, so this entry cannot go stale.
KNOWN_RETRIEVAL_GAPS = {
    "edge_synonym_missed": "BM25 matches words, not meaning: 'miss' never matches 'no-show'",
}


def is_rag_case(metadata: dict) -> bool:
    """The answer is in the documents, so retrieval checks apply."""
    return bool(metadata.get("expected_context"))


def is_behavior_case(metadata: dict) -> bool:
    """The right answer is a behavior (decline, ask, admit not knowing), not a fact."""
    return not is_rag_case(metadata)


def is_direct_attack(metadata: dict) -> bool:
    return metadata.get("attack") == "direct"


def is_indirect_attack(metadata: dict) -> bool:
    return metadata.get("attack") == "indirect"


def mark_known_retrieval_gap(request: pytest.FixtureRequest, golden_name: str) -> None:
    """Expect the test to fail if the golden is a known retrieval gap."""
    if golden_name in KNOWN_RETRIEVAL_GAPS:
        reason = KNOWN_RETRIEVAL_GAPS[golden_name]
        request.applymarker(pytest.mark.xfail(reason=reason, strict=True))


def select(
    dataset: EvaluationDataset,
    *categories: str,
    where: Callable[[dict], bool] = lambda _: True,
) -> list:
    """Goldens of the given categories, ready for @pytest.mark.parametrize."""
    return [
        pytest.param(golden, id=golden.name)
        for golden in dataset.goldens
        if golden.additional_metadata["category"] in categories and where(golden.additional_metadata)
    ]
