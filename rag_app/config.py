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
    anthropic_model: str
    anthropic_max_tokens: int
    docs_dir: Path
    system_prompt_path: Path
    top_k: int


def load_settings() -> Settings:
    return Settings(
        # Which provider generates the answers (a key of llm.LLM_FACTORIES).
        llm_provider=os.getenv("LLM_PROVIDER", "anthropic").lower(),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"),
        anthropic_max_tokens=int(os.getenv("ANTHROPIC_MAX_TOKENS", "512")),
        docs_dir=Path(os.getenv("RAG_DOCS_DIR", PROJECT_ROOT / "knowledge_base")),
        system_prompt_path=Path(
            os.getenv("SYSTEM_PROMPT_PATH", PROJECT_ROOT / "rag_app" / "prompts" / "system_prompt.txt")
        ),
        # How many chunks the retriever passes to the LLM.
        top_k=int(os.getenv("RAG_TOP_K", "3")),
    )
