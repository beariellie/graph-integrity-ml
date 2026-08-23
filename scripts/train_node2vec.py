"""
Train Node2Vec → save embeddings → cluster with K-Means and DBSCAN →
report ARI vs. labels → save UMAP scatter.

Prereqs: docker + schema + ingest all done.

Usage:
  python scripts/train_node2vec.py

Outputs:
  models/node2vec_emb.npy              — (8405, 128) float32 embeddings
  reports/n2v_clustering.json          — ARI + silhouette
  reports/figures/06_n2v_umap.png      — UMAP scatter colored by label
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import psycopg
import torch
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.node2vec import Node2VecConfig, train_node2vec  # noqa: E402

DEFAULT_DB_URL = "postgresql://graph:graph@localhost:5432/graph_integrity"
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"


def load_pyg_data_from_postgres(url: str) -> tuple[Data, np.ndarray]:
    """Rebuild a PyG Data object from Postgres, return (data, labels)."""
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM nodes")
        (n,) = cur.fetchone()
        cur.execute("SELECT label FROM nodes ORDER BY node_id")
        y = np.array([r[0] for r in cur.fetchall()], dtype=np.int64)
        cur.execute("SELECT src_id, dst_id FROM edges")
        edges = cur.fetchall()

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    # WHY we don't load x (features) here:
    #   Node2Vec is structure-only — it learns from walks over edge_index alone.
    #   No attribute features needed. That's the whole point of the unsupervised
    #   comparison: does structural position alone predict anomaly?
    data = Data(edge_index=edge_index, num_nodes=n)
    return data, y


def cluster_and_score(emb: np.ndarray, y: np.ndarray) -> dict:
    """Run K-Means and DBSCAN on the embeddings, score against labels."""
    print("[cluster] K-Means k=8 ...")
    km = KMeans(n_clusters=8, random_state=42, n_init=10).fit(emb)
    ari_km = adjusted_rand_score(y, km.labels_)
    sil_km = silhouette_score(emb, km.labels_)

    print("[cluster] DBSCAN eps=0.5 min_samples=5 ...")
    db = DBSCAN(eps=0.5, min_samples=5, n_jobs=-1).fit(emb)
    ari_db = adjusted_rand_score(y, db.labels_)
    n_clusters_db = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    n_noise = int((db.labels_ == -1).sum())

    return {
        "kmeans": {
            "k": 8,
            "ari_vs_labels": round(float(ari_km), 4),
            "silhouette": round(float(sil_km), 4),
        },
        "dbscan": {
            "eps": 0.5,
            "min_samples": 5,
            "n_clusters": n_clusters_db,
            "n_noise_points": n_noise,
            "ari_vs_labels": round(float(ari_db), 4),
        },
    }


def save_umap(emb: np.ndarray, y: np.ndarray, out_path: Path):
    """UMAP scatter — anomalies red, benign blue."""
    import umap
    print("[umap] projecting to 2-D (n_neighbors=15, min_dist=0.1)")
    t = time.time()
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                        random_state=42)
    xy = reducer.fit_transform(emb)
    print(f"[umap]  done in {time.time() - t:.2f}s")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(xy[y == 0, 0], xy[y == 0, 1], s=4, alpha=0.4,
               c="#4c78a8", label="benign")
    ax.scatter(xy[y == 1, 0], xy[y == 1, 1], s=8, alpha=0.9,
               c="#e45756", label="anomaly", edgecolors="black", linewidths=0.3)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title("Node2Vec embeddings (128-d → UMAP 2-D)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f"[umap] saved {out_path}")


def main() -> int:
    MODELS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    url = os.environ.get("DATABASE_URL", DEFAULT_DB_URL)
    print("[load] pulling graph from Postgres")
    data, y = load_pyg_data_from_postgres(url)
    print(f"[load]  {data.num_nodes} nodes, {data.edge_index.shape[1]} edge-rows")

    print("[train] Node2Vec (p=q=1, dim=128, walks/node=10)")
    t = time.time()
    emb = train_node2vec(data, Node2VecConfig())
    print(f"[train]  emb shape {emb.shape} in {time.time() - t:.2f}s")

    np.save(MODELS_DIR / "node2vec_emb.npy", emb)
    print(f"[save] {MODELS_DIR / 'node2vec_emb.npy'}")

    scores = cluster_and_score(emb, y)
    scores["embedding_dim"] = emb.shape[1]
    scores["n_nodes"] = int(emb.shape[0])
    print(f"[scores] {json.dumps(scores, indent=2)}")

    with open(REPORTS_DIR / "n2v_clustering.json", "w") as f:
        json.dump(scores, f, indent=2)
    print(f"[save] {REPORTS_DIR / 'n2v_clustering.json'}")

    save_umap(emb, y, FIG_DIR / "06_n2v_umap.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
