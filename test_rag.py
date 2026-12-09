"""Unit self-checks for chunker, BM25, and Reciprocal Rank Fusion (zero network required)."""
from __future__ import annotations

from rag.bm25 import BM25Index, tokenize
from rag.chunker import chunk_documents
from rag.hybrid import reciprocal_rank_fusion


def run_tests() -> None:
    # 1. Chunker overlap preserves boundary terms
    words = " ".join(f"w{i}" for i in range(150))
    chunks = chunk_documents([{"id": "d1", "title": "Doc1", "text": words}], chunk_words=60, overlap_words=15)
    assert len(chunks) >= 3, f"Expected >=3 chunks, got {len(chunks)}"
    assert "w55" in chunks[0].text and "w55" in chunks[1].text, "Overlap window failed"

    # 2. Tokenizer preserves exact error codes and splits snake_case parts
    toks = tokenize("SQLSTATE ERR_42P01 max_prepared_transactions")
    assert "err_42p01" in toks and "42p01" in toks and "max_prepared_transactions" in toks

    # 3. BM25 ranks exact error code match #1
    sample_chunks = chunk_documents(
        [
            {"id": "a", "title": "Auth", "text": "JWT tokens expire after fifteen minutes."},
            {"id": "b", "title": "Postgres", "text": "Error ERR_42P01 means relation does not exist."},
            {"id": "c", "title": "Redis", "text": "Use SCAN instead of KEYS in production."},
        ]
    )
    bm25 = BM25Index(sample_chunks)
    hits = bm25.search("ERR_42P01", top_k=3)
    assert hits and sample_chunks[hits[0][0]].doc_id == "b", f"BM25 failed exact code match: {hits}"

    # 4. RRF promotes items ranked well across both retrievers
    fused = reciprocal_rank_fusion([(0, 10.0), (1, 8.0), (2, 1.0)], [(1, 0.9), (2, 0.7), (0, 0.2)], k=60, top_k=3)
    assert fused[0][0] == 1, f"Expected doc 1 (ranks #2 and #1) to win RRF, got {fused}"

    print("ALL HYBRID RAG SELF-CHECKS PASSED")


if __name__ == "__main__":
    run_tests()
