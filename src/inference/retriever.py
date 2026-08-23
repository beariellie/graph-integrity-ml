"""
FAISS retrieval — "given a flagged account, return k similar accounts."

WHY FAISS (and specifically HNSW at portfolio scale):
  * FAISS is the industry-standard ANN library (Meta AI). Every serious
    similarity-search system uses it or its ideas.
  * HNSW (Hierarchical Navigable Small-World graphs) is the modern default
    at up to ~10M vectors: sub-millisecond queries, ~200x speedup over exact.
  * At our scale (8k vectors) even Flat (exact) is fast enough. We use HNSW
    to demonstrate the pattern that scales.

Reference:
  Malkov & Yashunin (2018) "Efficient and Robust Approximate Nearest Neighbor
  Search Using Hierarchical Navigable Small World Graphs"
  Johnson, Douze, Jégou (2019) "Billion-scale similarity search with GPUs"
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np


@dataclass
class HNSWConfig:
    """HNSW hyperparameters — each with a WHY.

    M=32           → # neighbors per node in the graph. Higher = better recall,
                     more memory. 32 is a solid default up to ~1M vectors.
    efConstruction=200 → search width during build. Higher = better graph
                         quality (better recall at query time), slower build.
                         Doesn't affect query speed.
    efSearch=64    → search width at query time. Higher = better recall,
                     slower queries. Tune this to trade recall for latency.
    metric=IP      → inner product. Pairs with L2-normalized vectors to give
                     cosine similarity, which is what we want on learned
                     embeddings (magnitude carries less info than direction).
    """
    M: int = 32
    efConstruction: int = 200
    efSearch: int = 64


class FaissHNSWRetriever:
    """Thin FAISS-HNSW wrapper.

    build(embeddings)  → index
    search(query, k)   → (distances, ids)
    save / load        → disk persistence
    """

    def __init__(self, cfg: HNSWConfig | None = None):
        self.cfg = cfg or HNSWConfig()
        self.index: faiss.IndexHNSWFlat | None = None
        self.dim: int | None = None

    def build(self, emb: np.ndarray) -> "FaissHNSWRetriever":
        """Build the HNSW index. Normalizes vectors for cosine similarity."""
        emb = np.ascontiguousarray(emb, dtype=np.float32)
        # WHY L2-normalize before an IP index:
        #   cosine(u, v) = u·v / (|u||v|). If we normalize both to unit length,
        #   the inner-product IS the cosine. Cheaper than a custom metric,
        #   works with any FAISS IP index.
        faiss.normalize_L2(emb)

        self.dim = emb.shape[1]
        self.index = faiss.IndexHNSWFlat(self.dim, self.cfg.M, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = self.cfg.efConstruction
        self.index.hnsw.efSearch = self.cfg.efSearch
        self.index.add(emb)
        return self

    def search(self, query: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Return (distances, ids) for each query row.

        query shape: (n_queries, dim)  or (dim,) for a single query.
        Distances are inner-products (cosine similarities when normalized).
        """
        assert self.index is not None, "call build() first"
        query = np.ascontiguousarray(query, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        # WHY normalize the query too:
        #   The index was built on normalized vectors. If we forget to
        #   normalize the query the distances are meaningless.
        faiss.normalize_L2(query)
        distances, ids = self.index.search(query, k)
        return distances, ids

    def save(self, path: str | Path) -> None:
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path: str | Path, cfg: HNSWConfig | None = None) -> "FaissHNSWRetriever":
        r = cls(cfg)
        r.index = faiss.read_index(str(path))
        r.dim = r.index.d
        return r


# -----------------------------------------------------------------------------
# EVALUATION — how many top-K neighbors are truly anomalies?
# -----------------------------------------------------------------------------
def precision_at_k_retrieval(
    retriever: FaissHNSWRetriever,
    emb: np.ndarray,
    labels: np.ndarray,
    k: int = 10,
    query_class: int = 1,
) -> dict:
    """For each node with label == query_class, retrieve top-K neighbors and
    measure what fraction of them ALSO have label == query_class.

    WHY this metric:
      Real T&S workflow — analyst clicks on a flagged account, expects the
      system to return other suspicious accounts for expansion. Precision@10
      = "how much of the analyst's ranked list is actually bad."

    We exclude self-matches (the query itself is at rank 0 in its own index).
    """
    query_ids = np.where(labels == query_class)[0]
    # +1 because the top result will be the query itself
    _, neighbor_ids = retriever.search(emb[query_ids], k=k + 1)
    # drop self from each row
    neighbor_ids_no_self = np.array([
        [nid for nid in row if nid != qid][:k]
        for row, qid in zip(neighbor_ids, query_ids)
    ])
    # what fraction match the query class?
    matches = (labels[neighbor_ids_no_self] == query_class).astype(float)
    return {
        "k": k,
        "query_class": int(query_class),
        "n_queries": len(query_ids),
        "precision_at_k_mean": round(float(matches.mean()), 4),
        "precision_at_k_median": round(float(np.median(matches.sum(axis=1) / k)), 4),
        "recall_at_k_100pct": round(float((matches.sum(axis=1) == k).mean()), 4),
    }
