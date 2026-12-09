"""Okapi BM25 sparse keyword retriever implemented from scratch (pure Python stdlib)."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from .chunker import Chunk

# Keep alphanumeric tokens + underscores/hyphens so error codes like RB-PG-4117 stay intact
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.\-/]*")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from",
        "how", "i", "in", "is", "it", "my", "of", "on", "or", "our", "so", "that",
        "the", "their", "this", "to", "we", "what", "when", "where", "which", "why",
        "with", "you", "your",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer preserving technical identifiers, flags, and error codes."""
    raw = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw:
        cleaned = tok.strip(".-/")
        if not cleaned or cleaned in _STOPWORDS:
            continue
        tokens.append(cleaned)
        # Split meaningful snake_case/hyphenated words (len >= 4) without leaking 2-3 char prefixes like rb/pg/alt
        if "_" in cleaned or "-" in cleaned:
            for part in re.split(r"[_\-/]+", cleaned):
                if len(part) >= 4 and part != cleaned and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


class BM25Index:
    """In-memory Okapi BM25 inverted index (k1=1.5, b=0.75)."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n_docs = len(chunks)
        self.doc_lens: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for idx, ch in enumerate(chunks):
            toks = tokenize(ch.text)
            self.doc_lens.append(len(toks))
            for term, tf in Counter(toks).items():
                self.postings[term].append((idx, tf))

        self.avgdl = sum(self.doc_lens) / max(self.n_docs, 1)
        # Robertson-Sparck Jones IDF with +1 floor so common terms never go negative
        self.idf: dict[str, float] = {
            term: math.log((self.n_docs - len(plist) + 0.5) / (len(plist) + 0.5) + 1.0)
            for term, plist in self.postings.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return [(chunk_idx, bm25_score), ...] sorted descending."""
        scores: dict[int, float] = defaultdict(float)
        for term in tokenize(query):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_idx, tf in plist:
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        if not ranked:
            return []
        # Drop near-zero boilerplate matches so junk scores (e.g. 0.004 vs 5.2) don't pollute RRF ranks
        floor = ranked[0][1] * 0.20
        return [(idx, sc) for idx, sc in ranked[:top_k] if sc >= floor]
