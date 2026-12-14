"""The interfaces the assistant depends on, and the values they exchange.

They live in their own module so that the assistant, the concrete clients and
the test doubles all depend on these abstractions, never on each other.

Each interface is as small as its user needs (interface segregation):
- the assistant only generates text, so it depends on TextGenerator
- whoever creates a client also names its model and closes it: LLMClient
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int


class InvalidModelOutputError(ValueError):
    """The model's reply cannot be used: not the expected JSON, or cut short."""


class Retriever(Protocol):
    def retrieve(self, query: str) -> list[str]:
        """Return the chunks most relevant to the query, most relevant first."""
        ...


class TextGenerator(Protocol):
    def generate(self, system_prompt: str, user_prompt: str, schema: dict) -> LLMResult:
        """Return the model's reply, constrained to the given JSON schema."""
        ...


class LLMClient(TextGenerator, Protocol):
    """A provider client: generates text, names its model, holds connections."""

    model: str

    def close(self) -> None:
        """Release the client's connections."""
        ...
