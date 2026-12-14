"""LLM clients. Each provider is one class that implements interfaces.LLMClient.

generate() takes a JSON schema and returns an LLMResult: the model's reply as
JSON text, plus the token counts the provider reports for that request.

To add a provider: write a class with generate() and close(), and register it
in LLM_FACTORIES. No existing code needs to change.
"""

from collections.abc import Callable

import anthropic

from rag_app.config import Settings
from rag_app.interfaces import InvalidModelOutputError, LLMClient, LLMResult


class AnthropicClient:
    """Anthropic API. The SDK reads ANTHROPIC_API_KEY from the environment."""

    def __init__(self, model: str, max_tokens: int):
        self.model = model
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic()

    def generate(self, system_prompt: str, user_prompt: str, schema: dict) -> LLMResult:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            # Structured output: the API constrains the reply to this JSON schema.
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        if response.stop_reason == "max_tokens":
            # Cut JSON would fail to parse; say why instead of "not valid JSON".
            raise InvalidModelOutputError(
                f"Reply cut at max_tokens={self.max_tokens}: raise ANTHROPIC_MAX_TOKENS"
            )
        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResult(
            text=text.strip(),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    def close(self) -> None:
        self._client.close()


LLM_FACTORIES: dict[str, Callable[[Settings], LLMClient]] = {
    "anthropic": lambda s: AnthropicClient(
        model=s.anthropic_model,
        max_tokens=s.anthropic_max_tokens,
    ),
}


def create_llm_client(settings: Settings) -> LLMClient:
    """Factory: the provider is chosen by settings.llm_provider (LLM_PROVIDER)."""
    try:
        factory = LLM_FACTORIES[settings.llm_provider]
    except KeyError:
        options = ", ".join(sorted(LLM_FACTORIES))
        raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r} (use one of: {options})") from None
    return factory(settings)
