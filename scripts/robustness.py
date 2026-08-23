"""
Robustness stress test — how much does GraphSAGE degrade when we randomly
drop edges before training?

WHY random edge-drop (and not Nettack / Metattack):
  * Random perturbation is the honest floor: if the model can't survive
    losing 10% of its edges to noise, structured adversarial attacks will
    demolish it.
  * Nettack / Metattack are research-grade papers to reproduce; they teach
    the *concept* of adversarial robustness but the delivery cost is huge.
  * A clean edge-drop curve at 5% / 10% / 20% answers 80% of "how robust
    is your model?" — the honest first line of defence.

Prereqs: docker + ingest + build_features + all trained already.

Outputs:
  reports/robustness.json
  reports/figures/09_robustness.png
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import psycopg
import torch
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.graphsage import GraphSAGE, GraphSAGEConfig  # noqa: E402
from src.training.losses import weighted_bce_with_logits  # noqa: E402
from src.training.metrics import auroc, f1_macro, pr_auc  # noqa: E402

DEFAULT_DB_URL = "postgresql://graph:graph@localhost:5432/graph_integrity"
ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_all(url: str):
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT n.node_id, n.split, n.label,
                   sf.degree, sf.pagerank, sf.k_core, sf.clustering_coeff,
                   bf.features
            FROM nodes n
            JOIN structural_features sf USING (node_id)
            JOIN bond_features       bf USING (node_id)
            ORDER BY n.node_id
        """)
        rows = cur.fetchall()
        cur.execute("SELECT src_id, dst_id FROM edges")
        edges = cur.fetchall()
    splits = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows], dtype=np.int64)
    struct = np.array([r[3:7] for r in rows], dtype=np.float32)
    bond = np.array([r[7] for r in rows], dtype=np.float32)
    X = np.hstack([struct, bond])
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return X, y, splits, edge_index


def drop_edges_random(edge_index: torch.Tensor, drop_rate: float, seed: int = 42) -> torch.Tensor:
    """Randomly drop `drop_rate` fraction of edges.

    WHY drop BOTH directions symmetrically:
      Our edge_index stores (u, v) AND (v, u) for the undirected graph. If
      we drop only one direction we break the undirected assumption + make
      the sampler behave weirdly. Simplest fix: work in "unique undirected
      edges" space (u < v), drop, then symmetrize.
    """
    e = edge_index.t().numpy()
    undirected = np.unique(np.sort(e, axis=1), axis=0)  # (E_undir, 2)
    n_drop = int(len(undirected) * drop_rate)
    rng = np.random.default_rng(seed)
    keep_idx = rng.permutation(len(undirected))[n_drop:]
    kept = undirected[keep_idx]
    # symmetrize
    both = np.concatenate([kept, kept[:, ::-1]], axis=0)
    return torch.from_numpy(both.T).contiguous()


def train_and_eval(X, y, splits, edge_index, drop_rate: float, seed: int = 42) -> dict:
    """Train GraphSAGE on the perturbed graph, eval on the untouched test set."""
    torch.manual_seed(seed)
    ei_perturbed = drop_edges_random(edge_index, drop_rate, seed=seed)

    tr_mask = torch.from_numpy(splits == "train")
    va_mask = torch.from_numpy(splits == "val")
    te_mask = torch.from_numpy(splits == "test")
    y_t = torch.from_numpy(y).long()

    data = Data(x=torch.from_numpy(X).float(), edge_index=ei_perturbed, y=y_t)
    data.num_nodes = X.shape[0]
    data.train_mask, data.val_mask, data.test_mask = tr_mask, va_mask, te_mask

    n_pos = int(y_t[tr_mask].sum().item())
    n_neg = int(tr_mask.sum().item() - n_pos)
    pos_weight = n_neg / max(n_pos, 1)

    cfg = GraphSAGEConfig(in_channels=X.shape[1])
    model = GraphSAGE(cfg).to(DEVICE)
    optim = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=5e-4)
    loader = NeighborLoader(data, num_neighbors=list(cfg.fanout),
                            batch_size=256, input_nodes=data.train_mask, shuffle=True)

    best_f1, best_state, patience_left = -1.0, None, 15
    for epoch in range(1, 51):
        model.train()
        for batch in loader:
            batch = batch.to(DEVICE)
            optim.zero_grad()
            logits = model(batch.x, batch.edge_index).squeeze(-1)
            loss = weighted_bce_with_logits(
                logits[: batch.batch_size],
                batch.y[: batch.batch_size], pos_weight=pos_weight)
            loss.backward()
            optim.step()
        model.eval()
        with torch.no_grad():
            logits = model(data.x.to(DEVICE), data.edge_index.to(DEVICE)).squeeze(-1).cpu()
            val_pred = (torch.sigmoid(logits[va_mask]).numpy() >= 0.5).astype(int)
            f1 = f1_macro(y[va_mask.numpy()], val_pred)
        if f1 > best_f1:
            best_f1, best_state, patience_left = f1, copy.deepcopy(model.state_dict()), 15
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    with torch.no_grad():
        logits = model(data.x.to(DEVICE), data.edge_index.to(DEVICE)).squeeze(-1).cpu()
        test_score = torch.sigmoid(logits[te_mask]).numpy()
        test_pred = (test_score >= 0.5).astype(int)

    return {
        "drop_rate": drop_rate,
        "edges_after_drop": int(ei_perturbed.shape[1]),
        "epochs_run": epoch,
        "test_f1_macro": round(f1_macro(y[te_mask.numpy()], test_pred), 4),
        "test_auroc": round(auroc(y[te_mask.numpy()], test_score), 4),
        "test_pr_auc": round(pr_auc(y[te_mask.numpy()], test_score), 4),
    }


def plot_robustness(results, out_path: Path):
    xs = [r["drop_rate"] * 100 for r in results]
    f1 = [r["test_f1_macro"] for r in results]
    auc = [r["test_auroc"] for r in results]
    prauc = [r["test_pr_auc"] for r in results]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, f1, marker="o", label="F1-macro", color="#4c78a8")
    ax.plot(xs, auc, marker="s", label="AUROC", color="#e45756")
    ax.plot(xs, prauc, marker="^", label="PR-AUC", color="#54a24b")
    for x, y in zip(xs, f1):
        ax.text(x, y - 0.03, f"{y:.3f}", ha="center", fontsize=9)
    ax.set_xlabel("% edges randomly dropped before training")
    ax.set_ylabel("test metric")
    ax.set_title("GraphSAGE robustness to random edge perturbation")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f"[plot] saved {out_path}")


def main() -> int:
    REPORTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    url = os.environ.get("DATABASE_URL", DEFAULT_DB_URL)

    print("[load] pulling from Postgres")
    X, y, splits, edge_index = load_all(url)

    results = []
    for rate in [0.0, 0.05, 0.10, 0.20]:
        print(f"\n=== drop {rate * 100:.0f}% edges ===")
        t = time.time()
        r = train_and_eval(X, y, splits, edge_index, drop_rate=rate)
        print(f"[done] {rate * 100:.0f}%  test F1={r['test_f1_macro']}  AUROC={r['test_auroc']}  ({time.time() - t:.1f}s)")
        results.append(r)

    with open(REPORTS_DIR / "robustness.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[save] {REPORTS_DIR / 'robustness.json'}")

    plot_robustness(results, FIG_DIR / "09_robustness.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
