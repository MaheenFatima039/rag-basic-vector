"""Step 2 – Chunking.

A simple recursive character splitter: it tries to split on paragraph breaks
first, then on lines, then sentences, then words, so chunks stay as close as
possible to `chunk_size` characters without cutting ideas in half. Neighbouring
chunks overlap by `chunk_overlap` characters so that a fact sitting on a
boundary is still retrievable.
"""
from __future__ import annotations

from dataclasses import dataclass

from .loader import Document

SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    id: int
    text: str
    metadata: dict


def _split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    if not separators:  # hard cut as last resort
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    pieces, current = [], ""
    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                pieces.append(current)
            if len(part) > chunk_size:
                pieces.extend(_split(part, chunk_size, rest))
                current = ""
            else:
                current = part
    if current:
        pieces.append(current)
    return pieces


def chunk_documents(docs: list[Document], chunk_size: int = 500, chunk_overlap: int = 80) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    chunks: list[Chunk] = []
    for doc in docs:
        pieces = _split(doc.text, chunk_size, SEPARATORS)
        for i, piece in enumerate(pieces):
            # prepend the tail of the previous piece as overlap
            if i > 0 and chunk_overlap:
                tail = pieces[i - 1][-chunk_overlap:]
                tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
                piece = f"{tail} {piece}"
            text = piece.strip()
            if text:
                chunks.append(Chunk(id=len(chunks), text=text, metadata={**doc.metadata, "chunk": i}))
    return chunks
