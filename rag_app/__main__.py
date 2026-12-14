"""Ask one question from the terminal: python -m rag_app "How do I cancel?"

Add --show-context to also print the retrieved chunks.
"""

import sys

from rag_app.config import load_settings
from rag_app.factory import build_assistant

SHOW_CONTEXT_FLAG = "--show-context"


def main() -> None:
    args = [a for a in sys.argv[1:] if a != SHOW_CONTEXT_FLAG]
    if not args:
        sys.exit(f'Usage: python -m rag_app "your question" [{SHOW_CONTEXT_FLAG}]')
    response = build_assistant(load_settings()).answer(" ".join(args))
    if SHOW_CONTEXT_FLAG in sys.argv:
        for i, chunk in enumerate(response.retrieval_context, start=1):
            print(f"[{i}] {chunk}\n")
    print(response.answer)
    print(
        f"\n[{response.status}] {response.latency_seconds:.1f} s, "
        f"{response.input_tokens} input tokens, {response.output_tokens} output tokens",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
