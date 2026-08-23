"""
Load GraphSAGE embeddings → build FAISS HNSW → evaluate top-K retrieval quality.

Prereqs: scripts/train_graphsage.py has produced models/graphsage_emb.npy.

Usage:
  python scripts/build_faiss.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.inference.retriever import FaissHNSWRetriever, HNSWConfig, precision_at_k_retrieval  # noqa: E402

DEFAULT_DB_URL = "postgresql://graph:graph@localhost:5432/graph_integrity"
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def main() -> int:
    emb_path = MODELS_DIR / "graphsage_emb.npy"
    if not emb_path.exists():
        sys.exit(f"[error] {emb_path} not found — run scripts/train_graphsage.py first")

    print(f"[load] {emb_path}")
    emb = np.load(emb_path)
    print(f"[load] shape={emb.shape} dtype={emb.dtype}")

    # labels for eval
    url = os.environ.get("DATABASE_URL", DEFAULT_DB_URL)
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        cur.execute("SELECT label FROM nodes ORDER BY node_id")
        y = np.array([r[0] for r in cur.fetchall()], dtype=int)

    # Build
    print("[build] FAISS HNSW (M=32, efConstruction=200, efSearch=64)")
    t = time.time()
    retriever = FaissHNSWRetriever(HNSWConfig()).build(emb)
    print(f"[build]  done in {time.time() - t:.2f}s, index size = {retriever.index.ntotal}")

    # Save index
    out_index = MODELS_DIR / "graphsage_faiss.index"
    retriever.save(out_index)
    print(f"[save] {out_index}")

    # Eval precision@K for the anomaly class
    metrics = {}
    for k in (5, 10, 20):
        m = precision_at_k_retrieval(retriever, emb, y, k=k, query_class=1)
        print(f"[eval] anomaly-query k={k}: mean p@k = {m['precision_at_k_mean']}")
        metrics[f"anomaly_p_at_{k}"] = m

    # Also do a sanity check: precision@10 for a benign query should be much higher
    # (majority class → easy to find similar).
    m_benign = precision_at_k_retrieval(retriever, emb, y, k=10, query_class=0)
    print(f"[eval] benign-query k=10: mean p@k = {m_benign['precision_at_k_mean']}")
    metrics["benign_p_at_10_sanity"] = m_benign

    # Store
    with open(REPORTS_DIR / "faiss_retrieval.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[save] {REPORTS_DIR / 'faiss_retrieval.json'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
