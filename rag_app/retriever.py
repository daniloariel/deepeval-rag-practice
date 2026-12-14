"""BM25 keyword retriever over the markdown files of a folder.

Each '## ' section of a document becomes one chunk. The document title is
prepended to every chunk so a chunk still makes sense when read alone.
"""

import re
from pathlib import Path

from rank_bm25 import BM25Okapi

# Common words that carry no meaning for keyword search.
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it my of on "
    "or the to what when where which who will with you your".split()
)

# Poor man's stemming: keep the first letters of each word, so "cancel",
# "cancelled" and "cancellation" become the same token. BM25 only matches
# exact tokens.
STEM_LENGTH = 6


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:STEM_LENGTH] for w in words if w not in STOPWORDS]


def load_chunks(docs_dir: Path) -> list[str]:
    chunks = []
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        # Split on H2 headings; the first part is the H1 title, so skip it.
        for section in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
            heading, _, body = section.partition("\n")
            chunks.append(f"{title} - {heading.strip()}: {' '.join(body.split())}")
    if not chunks:
        # Fail here with a clear message, not later inside BM25 with an obscure one.
        raise ValueError(f"No '## ' sections found in the markdown files of {docs_dir}")
    return chunks


class Bm25Retriever:
    def __init__(self, chunks: list[str], top_k: int):
        self.chunks = chunks
        self.top_k = top_k
        self._bm25 = BM25Okapi([tokenize(chunk) for chunk in chunks])

    def retrieve(self, query: str) -> list[str]:
        """Return the top_k chunks, most relevant first."""
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in ranked[: self.top_k]]
