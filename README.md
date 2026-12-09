# Hybrid RAG From Scratch (No Frameworks)

A complete, zero-framework **Hybrid Retrieval-Augmented Generation (RAG)** engine in ~180 lines of Python — built from first principles for the **EmbracingLowLevel** YouTube deep dive.

No LangChain. No LlamaIndex. No vector database server. Just:
1. **Sliding-Window Chunker** ([`rag/chunker.py`](rag/chunker.py)) — overlapping word windows with document titles prepended.
2. **Okapi BM25 Inverted Index** ([`rag/bm25.py`](rag/bm25.py)) — pure Python stdlib (`k1=1.5`, `b=0.75`, IDF, stopword & relative noise-floor filtering).
3. **Dense Vector Search** ([`rag/vector.py`](rag/vector.py)) — ~15 lines of raw PyTorch (`all-MiniLM-L6-v2` mean pooling + L2 norm) + NumPy dot-product cosine similarity.
4. **Reciprocal Rank Fusion (RRF)** ([`rag/hybrid.py`](rag/hybrid.py)) — scoreless rank fusion (`sum(1 / (k + rank))`) combining sparse + dense candidates.
5. **60-Query Benchmark Harness** ([`eval.py`](eval.py)) — real Recall@1, Recall@5, Exact vs Conceptual split, MRR@5, and CPU latency across 120 production engineering runbooks.

---

## Real Laptop Benchmark (120 Runbooks · 60 Labeled Queries · CPU)

| Retriever | Recall@1 | Recall@5 | Exact Codes R@5 | Conceptual R@5 | MRR@5 | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Vector Only** (`all-MiniLM-L6-v2`) | 26.7% | **50.0%** | 20.0% | 80.0% | 0.371 | 6.94 ms |
| **BM25 Only** (Pure Python) | 86.7% | **91.7%** | 100.0% | 83.3% | 0.887 | 0.03 ms |
| **Hybrid (BM25 + Vector + RRF)** | **86.7%** | **98.3%** | **100.0%** | **96.7%** | **0.913** | **7.19 ms** |

### Why Hybrid Beats Both
- **Exact code query:** `"remediation steps for RB-PG-4117"`
  - Dense Vector ranked the right runbook `#13` (miss); BM25 ranked it `#1` → **Hybrid RRF ranked it `#1`**.
- **Plain-English symptom query:** `"hard drive keeps getting fuller even after wiping out millions of old entries"`
  - BM25 ranked the wrong doc `#1` and pushed MVCC bloat to `#5`; Dense Vector ranked it `#1` → **Hybrid RRF ranked it `#1`**.

---

## Architecture

```text
                    +--> [BM25 Inverted Index] --(top-25 + noise floor)-->+
Query --> Tokenize -|                                                     |--> [RRF Fusion] --> Top-K Context
                    +--> [MiniLM + Cosine]     -------(top-25)----------->+
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Run unit self-checks (offline, instant)
python test_rag.py

# 2. Reproduce the 120-doc / 60-query benchmark on your own CPU
python eval.py

# 3. Query interactively and inspect BM25 rank vs Vector rank vs RRF score
python ask.py "remediation steps for RB-PG-4117"
python ask.py "hard drive keeps getting fuller even after wiping out millions of old entries"
```

## Repository Layout

```text
hybrid-rag-from-scratch/
├── rag/
│   ├── chunker.py   # Sliding-window overlapping chunker
│   ├── bm25.py      # Okapi BM25 from scratch (stdlib only)
│   ├── vector.py    # 15-line PyTorch mean-pooling + NumPy cosine similarity
│   └── hybrid.py    # Reciprocal Rank Fusion (RRF)
├── data/
│   ├── docs.json    # 120 engineering runbooks across 9 subsystems
│   ├── queries.json # 60 ground-truth queries (30 exact codes + 30 conceptual)
│   └── generate_corpus.py
├── eval.py          # Recall@1, Recall@5, MRR@5, and latency harness
├── ask.py           # Interactive CLI showing BM25 vs Vector vs RRF ranks
└── test_rag.py      # Fast offline self-checks
```
