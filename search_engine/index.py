"""Acoustic similarity search over a labelled recording database.

Embeddings are L2-normalised vectors (default: hand-crafted feature vector;
swap `embedding_fn` for a fine-tuned CNN/CLAP encoder without changing the
index API). FAISS is used when installed; otherwise an exact NumPy cosine
index — identical ranking, just slower at scale. Metadata filtering by
label/species/session is supported on top of either backend.
"""
from __future__ import annotations
import numpy as np


class AcousticIndex:
    def __init__(self, faiss_index=None):
        self.embeddings: np.ndarray | None = None
        self.meta: list[dict] = []
        self.faiss = faiss_index

    def build(self, embeddings: np.ndarray, meta: list[dict]):
        E = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(E, axis=1, keepdims=True); norms[norms == 0] = 1
        self.embeddings = E / norms
        self.meta = list(meta)
        try:
            import faiss
            self.faiss = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.faiss.add(self.embeddings)
        except Exception:
            self.faiss = None
        return self

    def _filter_mask(self, filters: dict | None):
        if not filters:
            return None
        mask = np.ones(len(self.meta), dtype=bool)
        for k, v in filters.items():
            mask &= np.array([m.get(k) == v for m in self.meta])
        return mask

    def search(self, query_emb: np.ndarray, top_k: int = 10, filters: dict | None = None) -> list[dict]:
        q = np.asarray(query_emb, dtype=np.float32).reshape(-1)
        n = np.linalg.norm(q);  q = q / n if n > 0 else q
        mask = self._filter_mask(filters)
        if self.faiss is not None and mask is None:
            scores, idx = self.faiss.search(q.reshape(1, -1), top_k)
            return [{"index": int(i), "score": float(s), **self.meta[int(i)]}
                    for s, i in zip(scores[0], idx[0]) if i >= 0]
        scores = self.embeddings @ q
        order = np.argsort(-scores)
        out = []
        for i in order:
            if mask is not None and not mask[i]:
                continue
            out.append({"index": int(i), "score": float(scores[i]), **self.meta[int(i)]})
            if len(out) >= top_k:
                break
        return out

    def retrieval_metrics(self, query_embs, query_labels, top_k=5) -> dict:
        """Recall@K / mAP for same-label retrieval (embeddings must exclude self)."""
        hits, aps = 0, []
        for q, lab in zip(query_embs, query_labels):
            res = self.search(q, top_k=top_k * 4)
            rel = [1 if r["label"] == lab else 0 for r in res[:top_k]]
            hits += 1 if rel and rel[0] else 0
            prec = np.cumsum(rel) / (np.arange(len(rel)) + 1)
            aps.append(float((prec * np.array(rel)).sum() / max(1, sum(rel))))
        n = max(1, len(query_labels))
        return {"precision_at_1": hits / n, "map_at_k": float(np.mean(aps)) if aps else 0.0, "k": top_k}
