"""Interactive CLI to query the zero-framework Hybrid RAG engine and inspect BM25 vs Vector vs RRF."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag import BM25Index, DenseVectorIndex, HybridRetriever, chunk_documents

REPO_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Query local Hybrid RAG (BM25 + Vector + RRF)")
    parser.add_argument("query", help="Search query string")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to return")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    docs = json.loads((REPO_DIR / "data" / "docs.json").read_text(encoding="utf-8"))
    chunks = chunk_documents(docs, chunk_words=120, overlap_words=25)
    bm25 = BM25Index(chunks)
    vector = DenseVectorIndex(chunks, model_name_or_path=args.model)
    hybrid = HybridRetriever(chunks, bm25, vector)

    hits = hybrid.search(args.query, top_k=args.top_k)
    print(f'\nQuery: "{args.query}"\n')
    for rank, hit in enumerate(hits, start=1):
        b_rank = f"#{hit['bm25_rank']}" if hit["bm25_rank"] else "miss"
        v_rank = f"#{hit['vector_rank']}" if hit["vector_rank"] else "miss"
        print(f"[{rank}] {hit['title']}  ({hit['doc_id']})")
        print(f"    RRF={hit['rrf_score']:.4f}  |  BM25={b_rank}  |  Vector={v_rank}")
        snippet = hit["text"][:155].replace("\n", " ")
        print(f"    {snippet}...\n")


if __name__ == "__main__":
    main()
