"""Sliding-window overlapping text chunker (zero dependencies)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str


def chunk_documents(
    docs: list[dict],
    chunk_words: int = 120,
    overlap_words: int = 25,
) -> list[Chunk]:
    """Split each document into overlapping word windows so facts across boundaries aren't cut."""
    if chunk_words <= 0:
        raise ValueError("chunk_words must be > 0")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < chunk_words")

    step = chunk_words - overlap_words
    chunks: list[Chunk] = []
    for doc in docs:
        doc_id = str(doc["id"])
        title = str(doc["title"])
        words = str(doc["text"]).split()
        if len(words) <= chunk_words:
            chunks.append(Chunk(f"{doc_id}#0", doc_id, title, f"{title}. {doc['text']}"))
            continue
        idx = 0
        for start in range(0, len(words), step):
            window = words[start : start + chunk_words]
            if not window:
                break
            chunks.append(Chunk(f"{doc_id}#{idx}", doc_id, title, f"{title}. {' '.join(window)}"))
            idx += 1
            if start + chunk_words >= len(words):
                break
    return chunks
