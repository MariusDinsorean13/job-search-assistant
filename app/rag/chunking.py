"""Split text into chunks small enough for the embedding model (128 tokens)."""

import re

# ~3-4 characters per token in Romanian and English, so 350 characters stay under 128 tokens
MAX_CHARS = 350
OVERLAP_CHARS = 60


def _split_long(text: str) -> list[str]:
    """Break a paragraph that is too long: by lines, then sentences, then words."""
    if len(text) <= MAX_CHARS:
        return [text]
    for separator in (r"\n", r"(?<=[.!?;])\s+", r"\s+"):
        parts = [p.strip() for p in re.split(separator, text) if p.strip()]
        if len(parts) > 1:
            return [piece for part in parts for piece in _split_long(part)]
    return [text[i : i + MAX_CHARS] for i in range(0, len(text), MAX_CHARS)]  # one huge "word"


def _tail(text: str) -> str:
    """The last few whole words of a chunk, repeated at the start of the next one."""
    if len(text) <= OVERLAP_CHARS:
        return text
    _, _, tail = text[-OVERLAP_CHARS:].partition(" ")
    return tail.strip()


def chunk_text(text: str) -> list[str]:
    """Paragraph-aware chunks of at most MAX_CHARS, with a small overlap.

    Whole paragraphs (separated by blank lines) are packed together while they fit; only
    paragraphs that are too long get split. The overlap keeps some context for a sentence
    or section that was cut in two.
    """
    chunks: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        for piece in _split_long(paragraph.strip()):
            if not piece:
                continue
            if current and len(current) + 1 + len(piece) > MAX_CHARS:
                chunks.append(current)
                overlap = _tail(current)
                fits = len(overlap) + 1 + len(piece) <= MAX_CHARS
                current = f"{overlap}\n{piece}" if overlap and fits else piece
            else:
                current = f"{current}\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks
