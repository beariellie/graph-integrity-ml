"""
Structural feature extractors: pure functions that take a NetworkX graph
and return per-node numeric features.

WHY structural features exist:
  Anomalous / fake accounts often have distinctive graph *positions* — not
  just distinctive content. A bot farm creating fake likes has:
    * unusually high or low degree (mass-follow or mass-followed patterns)
    * low local clustering (its neighbors don't know each other)
    * low k-core (fringe of the graph, not embedded in the dense middle)
    * anomalous PageRank (either amplified or ignored by the propagation)
  Feeding these into XGBoost gives us the tabular baseline. The GNN must
  beat this baseline to be interesting.

WHY pure functions on a networkx.Graph (no DB, no side effects):
  Testability. Same functions work in a notebook / a spark job / a unit test
  without a running Postgres. Persistence is the CALLER's job (see
  scripts/build_features.py).

Reference:
  Chapters 3+5 of Hamilton (2020) "Graph Representation Learning". Book is
  free online. These features are the classical baseline every GNN paper
  is measured against.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable

import networkx as nx
import numpy as np


# -----------------------------------------------------------------------------
# The result shape — one row per node, one column per feature.
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureRow:
    """A single row of structural features for one node."""
    node_id: int
    degree: int
    pagerank: float
    k_core: int
    clustering_coeff: float


# -----------------------------------------------------------------------------
# Individual feature computations. Each returns dict[node_id -> value].
# -----------------------------------------------------------------------------
def degree(G: nx.Graph) -> dict[int, int]:
    """Trivial baseline feature — degree centrality without normalization.

    WHY unnormalized:
      XGBoost handles raw magnitudes fine (trees are scale-invariant).
      Normalizing here would only hide the range from a debugger.
    """
    return dict(G.degree())


def pagerank(G: nx.Graph, alpha: float = 0.85, tol: float = 1e-6,
             max_iter: int = 200) -> dict[int, float]:
    """PageRank — random-walk-with-teleport centrality.

    WHY it matters here:
      Unlike degree, PageRank weights a node's importance by the importance of
      its neighbors. A bot with many low-importance followers gets a low PR;
      a bot embedded in a real community inherits importance. This asymmetry
      often separates coordinated inauthentic clusters (self-referential →
      low overall PR) from organic engagement.

    Defaults:
      alpha=0.85 — the classic Brin & Page value; teleport 15% of the time.
      tol=1e-6 — 6-digit convergence, plenty for tree features.
    """
    return nx.pagerank(G, alpha=alpha, tol=tol, max_iter=max_iter)


def k_core(G: nx.Graph) -> dict[int, int]:
    """Core number — max k such that the node is in a k-core subgraph.

    WHY:
      A high k-core number means the node is deep inside a densely
      interconnected region. Fringe / newly-created / spam accounts tend to
      have low k-core numbers — they live on the boundary.

    NOTE: NetworkX's `core_number` requires no self-loops. We defensively
    remove them here (self-loops in a social graph are usually data errors).
    """
    # WHY .copy() before mutating:
    #   Caller passed us a Graph — mutating theirs would be a surprise.
    G_ = G.copy()
    G_.remove_edges_from(nx.selfloop_edges(G_))
    return nx.core_number(G_)


def clustering_coeff(G: nx.Graph) -> dict[int, float]:
    """Local clustering coefficient — P(two neighbors of v are also connected).

    WHY:
      Bots that mass-follow random accounts have LOW clustering (their
      neighbors don't know each other). Organic accounts embedded in a
      social community have HIGHER clustering (friends know friends).
      This is one of the clearest structural anomaly signals.
    """
    return nx.clustering(G)


# -----------------------------------------------------------------------------
# Batch orchestration — one call, one return, timing included.
# -----------------------------------------------------------------------------
def compute_all(G: nx.Graph, node_ids: Iterable[int] | None = None) -> list[FeatureRow]:
    """Compute every structural feature for every node, one FeatureRow per node.

    WHY one batch function (not just call each computer):
      Keeps timing / logging in one place. Also ensures consistent ordering
      when the caller inserts into Postgres.

    If node_ids is None, uses all nodes in G.
    """
    t0 = time.time()
    print(f"[features] computing degree ...")
    deg = degree(G)

    t = time.time()
    print(f"[features] computing pagerank ...")
    pr = pagerank(G)
    print(f"[features]   pagerank {time.time() - t:.2f}s")

    t = time.time()
    print(f"[features] computing k_core ...")
    kc = k_core(G)
    print(f"[features]   k_core {time.time() - t:.2f}s")

    t = time.time()
    print(f"[features] computing clustering coefficient ...")
    cc = clustering_coeff(G)
    print(f"[features]   clustering {time.time() - t:.2f}s")

    ids = list(node_ids) if node_ids is not None else list(G.nodes())
    rows = [
        FeatureRow(
            node_id=int(i),
            degree=int(deg.get(i, 0)),
            pagerank=float(pr.get(i, 0.0)),
            k_core=int(kc.get(i, 0)),
            clustering_coeff=float(cc.get(i, 0.0)),
        )
        for i in ids
    ]
    print(f"[features] all done in {time.time() - t0:.2f}s ({len(rows)} rows)")
    return rows


# -----------------------------------------------------------------------------
# Sanity helpers (used by the ingest CLI and by tests).
# -----------------------------------------------------------------------------
def summarize(rows: list[FeatureRow]) -> dict:
    """Human-readable summary of a batch of feature rows — used for smoke tests."""
    deg_arr = np.array([r.degree for r in rows])
    pr_arr = np.array([r.pagerank for r in rows])
    kc_arr = np.array([r.k_core for r in rows])
    cc_arr = np.array([r.clustering_coeff for r in rows])
    return {
        "n_rows": len(rows),
        "degree_range": (int(deg_arr.min()), int(deg_arr.max())),
        "pagerank_sum": round(float(pr_arr.sum()), 4),  # should be ~1.0
        "k_core_range": (int(kc_arr.min()), int(kc_arr.max())),
        "clustering_range": (
            round(float(cc_arr.min()), 4),
            round(float(cc_arr.max()), 4),
        ),
    }
