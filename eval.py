"""Evaluate BM25 Only vs Dense Vector Only vs Hybrid (BM25 + Vector + RRF) on 40 labeled queries."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rag import BM25Index, DenseVectorIndex, HybridRetriever, chunk_documents

REPO_DIR = Path(__file__).resolve().parent


def evaluate_retriever(
    name: str,
    search_fn,
    queries: list[dict],
    k: int = 5,
) -> dict:
    """Measure Recall@1, Recall@k, MRR@k, per-category Recall@k, and avg latency (ms)."""
    hits_at_1 = 0
    hits_at_k = 0
    mrr_sum = 0.0
    by_cat: dict[str, list[int]] = {}
    t0 = time.perf_counter()

    for q in queries:
        ranked_doc_ids = search_fn(q["query"], k)
        expected = q["expected_doc"]
        cat = q["category"]
        by_cat.setdefault(cat, [])

        if ranked_doc_ids and ranked_doc_ids[0] == expected:
            hits_at_1 += 1
        if expected in ranked_doc_ids:
            hits_at_k += 1
            by_cat[cat].append(1)
            rank = ranked_doc_ids.index(expected) + 1
            mrr_sum += 1.0 / rank
        else:
            by_cat[cat].append(0)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = len(queries)
    return {
        "name": name,
        "recall_at_1": round(100.0 * hits_at_1 / n, 1),
        "recall_at_5": round(100.0 * hits_at_k / n, 1),
        "mrr_at_5": round(mrr_sum / n, 3),
        "exact_code_r5": round(100.0 * sum(by_cat.get("exact_code", [])) / max(len(by_cat.get("exact_code", [])), 1), 1),
        "conceptual_r5": round(100.0 * sum(by_cat.get("conceptual", [])) / max(len(by_cat.get("conceptual", [])), 1), 1),
        "avg_ms": round(elapsed_ms / n, 2),
        "hits_at_5": hits_at_k,
        "total": n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark BM25 vs Dense Vector vs Hybrid RRF")
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="HuggingFace model ID or local path to model directory",
    )
    parser.add_argument("--save", default=None, help="Optional JSON path to save eval summary")
    args = parser.parse_args()

    docs = json.loads((REPO_DIR / "data" / "docs.json").read_text(encoding="utf-8"))
    queries = json.loads((REPO_DIR / "data" / "queries.json").read_text(encoding="utf-8"))

    t_idx = time.perf_counter()
    chunks = chunk_documents(docs, chunk_words=120, overlap_words=25)
    bm25 = BM25Index(chunks)
    vector = DenseVectorIndex(chunks, model_name_or_path=args.model)
    hybrid = HybridRetriever(chunks, bm25, vector, rrf_k=12, candidate_k=25)
    index_ms = (time.perf_counter() - t_idx) * 1000.0

    def dedup_docs(chunk_hits: list[tuple[int, float]], k: int) -> list[str]:
        seen: list[str] = []
        for idx, _ in chunk_hits:
            did = chunks[idx].doc_id
            if did not in seen:
                seen.append(did)
                if len(seen) == k:
                    break
        return seen

    res_bm25 = evaluate_retriever("BM25 Only", lambda q, k: dedup_docs(bm25.search(q, top_k=k * 3), k), queries)
    res_vec = evaluate_retriever("Vector Only", lambda q, k: dedup_docs(vector.search(q, top_k=k * 3), k), queries)
    res_hyb = evaluate_retriever(
        "Hybrid (RRF)",
        lambda q, k: [r["doc_id"] for r in hybrid.search(q, top_k=k)],
        queries,
    )

    rows = [res_bm25, res_vec, res_hyb]
    print(f"\nIndexed {len(docs)} docs -> {len(chunks)} chunks in {index_ms:.0f} ms (CPU)\n")
    print(f"{'RETRIEVER':<15} | {'RECALL@1':>8} | {'RECALL@5':>8} | {'EXACT R@5':>9} | {'CONCEPT R@5':>11} | {'MRR@5':>6} | {'LATENCY':>8}")
    print("-" * 82)
    for r in rows:
        print(
            f"{r['name']:<15} | {r['recall_at_1']:>7.1f}% | {r['recall_at_5']:>7.1f}% | "
            f"{r['exact_code_r5']:>8.1f}% | {r['conceptual_r5']:>10.1f}% | "
            f"{r['mrr_at_5']:>6.3f} | {r['avg_ms']:>6.2f}ms"
        )

    if args.save:
        out = {"docs": len(docs), "chunks": len(chunks), "index_ms": round(index_ms, 1), "results": rows}
        Path(args.save).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation JSON -> {args.save}")


if __name__ == "__main__":
    main()
