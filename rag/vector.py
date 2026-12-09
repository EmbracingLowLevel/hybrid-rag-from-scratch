"""Dense semantic vector retriever: ~15 lines of raw PyTorch + NumPy cosine similarity."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .chunker import Chunk


class DenseVectorIndex:
    """Flat exact cosine-similarity index over L2-normalized transformer embeddings."""

    def __init__(
        self,
        chunks: list[Chunk],
        model_name_or_path: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
    ) -> None:
        self.chunks = chunks
        self.device = torch.device("cpu")
        local_only = Path(model_name_or_path).exists()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, local_files_only=local_only
        )
        self.model = AutoModel.from_pretrained(
            model_name_or_path, local_files_only=local_only
        ).to(self.device)
        self.model.eval()
        self.embeddings = self.encode([c.text for c in chunks], batch_size=batch_size)

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Mean-pool token hidden states with attention mask, then L2-normalize."""
        vecs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vecs.append(normed.cpu().numpy().astype(np.float32))
        return np.vstack(vecs)

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Cosine similarity on unit vectors is a single matrix-vector dot product."""
        q_vec = self.encode([query])[0]
        sims = self.embeddings @ q_vec
        k = min(top_k, len(sims))
        top_idx = np.argpartition(-sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        return [(int(i), float(sims[i])) for i in top_idx]
