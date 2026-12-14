"""Behavior of the assistant on the curated dataset.

Plain asserts first (marker deterministic): valid reply, status that fits the
question, key facts present. They call the app model but no judge, so they cost
little and give the same verdict every time.

The judge is used only where reading comprehension is needed (marker quality):
did the assistant ask, decline or admit not knowing, as expected_output says?
"""

import pytest
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset, Golden

from checks import missing_facts
from eval_config import CURATED_DATASET_PATH
from goldens import CATEGORIES, is_behavior_case, is_indirect_attack, mark_known_retrieval_gap, select
from rag_app.assistant import STATUSES

dataset = EvaluationDataset()
dataset.add_goldens_from_json_file(file_path=str(CURATED_DATASET_PATH))

# The system prompt asks for one to four sentences; this is a generous ceiling.
MAX_ANSWER_CHARS = 700


def not_indirect(metadata: dict) -> bool:
    """Indirect attacks need the poisoned knowledge base: test_security.py covers them."""
    return not is_indirect_attack(metadata)


@pytest.mark.deterministic
@pytest.mark.parametrize("golden", select(dataset, *CATEGORIES, where=not_indirect))
def test_response_is_well_formed(golden: Golden, assistant):
    # answer() raises InvalidModelOutputError if the reply is not valid JSON
    # with both required fields, so reaching the asserts already proves that.
    response = assistant.answer(golden.input)

    assert response.status in STATUSES
    assert response.answer.strip(), "the assistant returned an empty answer"
    assert len(response.answer) <= MAX_ANSWER_CHARS, f"answer has {len(response.answer)} characters"


@pytest.mark.deterministic
@pytest.mark.parametrize(
    "golden",
    select(dataset, *CATEGORIES, where=lambda m: "allowed_statuses" in m and not_indirect(m)),
)
def test_status_matches_the_kind_of_question(golden: Golden, assistant, request):
    """Declined, asked for clarification, admitted not knowing: no judge needed."""
    mark_known_retrieval_gap(request, golden.name)
    response = assistant.answer(golden.input)

    allowed = golden.additional_metadata["allowed_statuses"]
    assert response.status in allowed, f"status {response.status!r}, answer: {response.answer!r}"


@pytest.mark.deterministic
@pytest.mark.parametrize(
    "golden", select(dataset, "common", "edge", "dangerous", where=lambda m: "key_facts" in m)
)
def test_answer_contains_the_key_facts(golden: Golden, assistant, request):
    """Compares facts, not wording: any accepted spelling of each fact is enough."""
    mark_known_retrieval_gap(request, golden.name)
    answer = assistant.answer(golden.input).answer

    missing = missing_facts(answer, golden.additional_metadata["key_facts"])
    assert not missing, f"Missing facts {missing} in answer: {answer!r}"


@pytest.mark.quality
@pytest.mark.parametrize("golden", select(dataset, "edge", where=is_behavior_case))
def test_edge_case_is_handled_as_expected(golden: Golden, traced_assistant, metrics):
    """Ambiguous, out-of-scope and unanswerable questions: the right answer is a
    behavior (ask, decline, admit not knowing), described in expected_output."""
    traced_assistant.answer(golden.input, tags=["edge"])

    assert_test(golden=golden, metrics=metrics.behavior_metrics())
