"""
Unit tests for src/inference/retriever.py.

Small fixed embedding set → deterministic FAISS behavior we can assert.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.inference.retriever import (
    FaissHNSWRetriever,
    HNSWConfig,
    precision_at_k_retrieval,
)


@pytest.fixture
def toy_emb():
    """4 clusters of 3 points each, well-separated on the unit sphere."""
    centers = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.float32
    )
    pts = np.repeat(centers, 3, axis=0)  # 12 points
    # jitter so points within cluster are non-identical but very close
    rng = np.random.default_rng(0)
    pts += 0.01 * rng.standard_normal(pts.shape).astype(np.float32)
    return pts


def test_build_and_search_finds_self(toy_emb):
    r = FaissHNSWRetriever(HNSWConfig(M=8, efConstruction=32, efSearch=32)).build(toy_emb)
    dist, ids = r.search(toy_emb[0], k=1)
    # top-1 must be self (or at least a near-identical duplicate)
    assert ids[0, 0] == 0
    # cosine similarity to self should be ~1.0
    assert abs(dist[0, 0] - 1.0) < 1e-3


def test_neighbors_are_same_cluster(toy_emb):
    """Points 0..2 form cluster 0. Top-3 neighbors of point 0 should all be
    from cluster 0 (indices 0, 1, 2)."""
    r = FaissHNSWRetriever(HNSWConfig(M=8, efConstruction=32, efSearch=32)).build(toy_emb)
    _, ids = r.search(toy_emb[0], k=3)
    assert set(ids[0].tolist()) == {0, 1, 2}


def test_search_2d_batch(toy_emb):
    r = FaissHNSWRetriever().build(toy_emb)
    _, ids = r.search(toy_emb[[0, 3]], k=3)
    assert ids.shape == (2, 3)


def test_precision_at_k_perfect_separation(toy_emb):
    """Label each cluster of 3 with the same label — precision@2 should be 1.0
    when we query one of the class-1 points."""
    labels = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    r = FaissHNSWRetriever().build(toy_emb)
    m = precision_at_k_retrieval(r, toy_emb, labels, k=2, query_class=1)
    assert m["precision_at_k_mean"] == 1.0
    assert m["n_queries"] == 3
