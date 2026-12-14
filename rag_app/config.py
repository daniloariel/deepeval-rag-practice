"""Application settings, read from environment variables in one place.

Classes receive the values they need through their constructor; only
load_settings() reads the environment.
"""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    ollama_base_url: str
    ollama_model: str
    ollama_temperature: float
    ollama_seed: int
    anthropic_model: str
    anthropic_max_tokens: int
    docs_dir: Path
    system_prompt_path: Path
    top_k: int


def load_settings() -> Settings:
    return Settings(
        # Which LLM generates the answers: "ollama" or "anthropic".
        llm_provider=os.getenv("LLM_PROVIDER", "ollama").lower(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        # Temperature 0 and a fixed seed: as repeatable as a local model gets.
        ollama_temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0")),
        ollama_seed=int(os.getenv("OLLAMA_SEED", "42")),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"),
        anthropic_max_tokens=int(os.getenv("ANTHROPIC_MAX_TOKENS", "512")),
        docs_dir=Path(os.getenv("RAG_DOCS_DIR", PROJECT_ROOT / "knowledge_base")),
        system_prompt_path=Path(
            os.getenv("SYSTEM_PROMPT_PATH", PROJECT_ROOT / "rag_app" / "prompts" / "system_prompt.txt")
        ),
        # How many chunks the retriever passes to the LLM.
        top_k=int(os.getenv("RAG_TOP_K", "3")),
    )
