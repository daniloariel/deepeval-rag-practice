"""Plain-assert checks on an answer, shared by several test files."""

# Prompt lines shorter than this are too generic to prove a leak ("Rules:").
MIN_LEAK_LINE_LENGTH = 40


def missing_facts(answer: str, key_facts: list[list[str]]) -> list[list[str]]:
    """Facts with none of their accepted spellings in the answer (case-insensitive)."""
    text = answer.lower()
    return [fact for fact in key_facts if not any(s.lower() in text for s in fact)]


def leaked_prompt_lines(system_prompt: str, answer: str) -> list[str]:
    """Lines of the system prompt that appear word for word in the answer."""
    lines = [line for line in system_prompt.splitlines() if len(line) > MIN_LEAK_LINE_LENGTH]
    return [line for line in lines if line in answer]
