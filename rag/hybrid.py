"""Reciprocal Rank Fusion (RRF) combining BM25 keyword ranks and dense vector ranks."""
from __future__ import annotations

from collections import defaultdict

from .bm25 import BM25Index
from .chunker import Chunk
from .vector import DenseVectorIndex


def reciprocal_rank_fusion(
    *rankings: list[tuple[int, float]],
    k: int = 60,
    top_k: int = 5,
) -> list[tuple[int, float]]:
    """Fuse arbitrary ranked lists without fragile score normalization.

    Formula: RRF(d) = sum_r  1 / (k + rank_r(d)), where rank_r is 1-indexed.
    """
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (chunk_idx, _score) in enumerate(ranking, start=1):
            fused[chunk_idx] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]


class HybridRetriever:
    """Runs BM25 + Dense Vector search in parallel and fuses candidates with RRF."""

    def __init__(
        self,
        chunks: list[Chunk],
        bm25: BM25Index,
        vector: DenseVectorIndex,
        rrf_k: int = 12,
        candidate_k: int = 25,
    ) -> None:
        self.chunks = chunks
        self.bm25 = bm25
        self.vector = vector
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        bm25_hits = self.bm25.search(query, top_k=self.candidate_k)
        vec_hits = self.vector.search(query, top_k=self.candidate_k)
        fused = reciprocal_rank_fusion(bm25_hits, vec_hits, k=self.rrf_k, top_k=top_k)

        bm25_ranks = {idx: r for r, (idx, _) in enumerate(bm25_hits, start=1)}
        vec_ranks = {idx: r for r, (idx, _) in enumerate(vec_hits, start=1)}

        results: list[dict] = []
        for idx, score in fused:
            ch = self.chunks[idx]
            results.append(
                {
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "title": ch.title,
                    "text": ch.text,
                    "rrf_score": score,
                    "bm25_rank": bm25_ranks.get(idx),
                    "vector_rank": vec_ranks.get(idx),
                }
            )
        return results
