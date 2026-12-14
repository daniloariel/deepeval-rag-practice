"""The judge: the LLM that DeepEval metrics use to score the app's answers.

JUDGE_PROVIDER=ollama     -> local judge served by Ollama (default)
JUDGE_PROVIDER=anthropic  -> Anthropic API judge (needs ANTHROPIC_API_KEY); used in CI

This is the only place where a judge is built. Every metric of a run receives
the same judge object, so all scores of that run come from one model.

To add a judge provider: register a builder in JUDGE_FACTORIES and a default
model in eval_config.DEFAULT_JUDGE_MODELS.
"""

from collections.abc import Callable

from deepeval.models import AnthropicModel, DeepEvalBaseLLM, OllamaModel

from eval_config import EvalSettings

JUDGE_FACTORIES: dict[str, Callable[[EvalSettings], DeepEvalBaseLLM]] = {
    "ollama": lambda s: OllamaModel(
        model=s.judge_model,
        base_url=s.ollama_base_url,
        temperature=s.judge_temperature,
    ),
    # Temperature is left to the API default: some Claude models reject it.
    "anthropic": lambda s: AnthropicModel(model=s.judge_model),
}


def build_judge(settings: EvalSettings) -> DeepEvalBaseLLM:
    return JUDGE_FACTORIES[settings.judge_provider](settings)
