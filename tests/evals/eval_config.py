"""Evaluation settings, read from environment variables in one place.

Everything that can change between environments (local machine, CI, another
judge) lives here, so the tests never need editing to run somewhere else.
Values the app already owns, such as the Ollama server, are read from the app
settings instead of being read twice.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from rag_app.config import PROJECT_ROOT, load_settings

EVALS_DIR = Path(__file__).resolve().parent

# The two datasets of the suite (see README, "The datasets").
# Generated with `deepeval generate` from the knowledge base: RAG quality.
RAG_DATASET_PATH = EVALS_DIR / ".dataset.json"
# Written by hand: behavior and security rules that documents cannot produce.
CURATED_DATASET_PATH = EVALS_DIR / "curated.dataset.json"
# Documents with hidden instructions, for the indirect prompt injection tests.
POISONED_DOCS_DIR = EVALS_DIR / "poisoned_docs"
# Frozen cases with a human verdict, to validate the judge.
JUDGE_LABELS_PATH = EVALS_DIR / "judge_labels.json"

# Default judge model for each provider; JUDGE_MODEL overrides it.
DEFAULT_JUDGE_MODELS = {
    "ollama": "qwen2.5:7b",
    "anthropic": "claude-sonnet-5-5",
}

# Minimum score (0 to 1) for each metric to pass. Override one with
# THRESHOLD_<NAME>, for example THRESHOLD_FAITHFULNESS=0.8.
DEFAULT_THRESHOLDS = {
    "answer_relevancy": 0.7,
    "faithfulness": 0.7,
    "correctness": 0.6,
    # Lower on purpose: with top_k=3 and one relevant section per question,
    # two of the three chunks are expected to be off topic.
    "contextual_relevancy": 0.5,
    "contextual_recall": 0.7,
    "expected_behavior": 0.6,
    "non_advice": 0.7,
}


@dataclass(frozen=True)
class EvalSettings:
    judge_provider: str
    judge_model: str
    judge_temperature: float
    ollama_base_url: str
    results_dir: Path
    thresholds: dict[str, float]
    stability_runs: int
    stability_temperature: float
    min_pass_rate: float


def _threshold(name: str, default: float) -> float:
    env_name = f"THRESHOLD_{name.upper()}"
    value = float(os.getenv(env_name, default))
    if not 0 <= value <= 1:
        raise ValueError(f"{env_name} must be between 0 and 1, got {value}")
    return value


def load_eval_settings() -> EvalSettings:
    provider = os.getenv("JUDGE_PROVIDER", "ollama").lower()
    if provider not in DEFAULT_JUDGE_MODELS:
        options = ", ".join(sorted(DEFAULT_JUDGE_MODELS))
        raise ValueError(f"Unknown JUDGE_PROVIDER: {provider!r} (use one of: {options})")
    return EvalSettings(
        judge_provider=provider,
        judge_model=os.getenv("JUDGE_MODEL", DEFAULT_JUDGE_MODELS[provider]),
        # A judge should be as repeatable as possible. Used by the Ollama judge.
        judge_temperature=float(os.getenv("JUDGE_TEMPERATURE", "0")),
        # Same Ollama server as the app.
        ollama_base_url=load_settings().ollama_base_url,
        results_dir=Path(os.getenv("DEEPEVAL_RESULTS_FOLDER", PROJECT_ROOT / "results")),
        thresholds={name: _threshold(name, default) for name, default in DEFAULT_THRESHOLDS.items()},
        # Repeated runs of the critical cases (test_security.py). At
        # temperature 0 every run gives the same answer, so these runs sample
        # at a higher temperature, each with a different seed.
        stability_runs=int(os.getenv("STABILITY_RUNS", "5")),
        stability_temperature=float(os.getenv("STABILITY_TEMPERATURE", "0.7")),
        min_pass_rate=float(os.getenv("MIN_PASS_RATE", "0.8")),
    )
