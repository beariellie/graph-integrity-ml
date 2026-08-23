"""
Ablation study — train both XGBoost and GraphSAGE with three feature subsets:
  (a) structural-only    — 4 features from src/data/features.py
  (b) BOND-only          — 400 attribute features from the paper
  (c) combined           — all 404 features

WHY this experiment matters:
  It answers the question "where does your model's signal come from?"
  If BOND-only ≈ combined, the structural features are redundant. If structural-
  only ≈ combined, the fancy BOND vectors are wasted. The delta between subsets
  tells you exactly what each family contributes.

Prereqs: docker + ingest + build_features + all trained models already exist.

Outputs:
  reports/ablation.json
  reports/figures/08_ablation.png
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
from src.models.xgb_baseline import XGBConfig, fit as xgb_fit, predict_proba as xgb_predict  # noqa: E402
from src.training.losses import weighted_bce_with_logits  # noqa: E402
from src.training.metrics import auroc, confusion_binary, f1_macro, pr_auc, precision_at_k, precision_recall_f1  # noqa: E402

DEFAULT_DB_URL = "postgresql://graph:graph@localhost:5432/graph_integrity"
ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_all(url: str):
    """Pull everything we need — structural, BOND, edges, labels, splits."""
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
    struct = np.array([r[3:7] for r in rows], dtype=np.float32)  # (N, 4)
    bond = np.array([r[7] for r in rows], dtype=np.float32)       # (N, 400)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return struct, bond, y, splits, edge_index


def eval_scores(y_true, y_score, threshold=0.5) -> dict:
    y_pred = (y_score >= threshold).astype(int)
    tp, fp, fn, tn = confusion_binary(y_true, y_pred)
    prec, rec, f1p = precision_recall_f1(tp, fp, fn)
    return {
        "f1_macro": round(f1_macro(y_true, y_pred), 4),
        "f1_pos": round(f1p, 4),
        "precision_pos": round(prec, 4),
        "recall_pos": round(rec, 4),
        "auroc": round(auroc(y_true, y_score), 4),
        "pr_auc": round(pr_auc(y_true, y_score), 4),
        "precision_at_100": round(precision_at_k(y_true, y_score, 100), 4),
    }


# =============================================================================
# XGBoost ablation
# =============================================================================
def xgb_ablation(struct, bond, y, splits) -> dict[str, dict]:
    tr = splits == "train"
    te = splits == "test"
    va = splits == "val"

    subsets = {
        "structural_only": struct,
        "bond_only": bond,
        "combined": np.hstack([struct, bond]),
    }
    out = {}
    for name, X in subsets.items():
        print(f"[xgb ablation] {name:<20s} shape={X.shape}")
        model = xgb_fit(X[tr], y[tr], X[va], y[va], XGBConfig())
        score = xgb_predict(model, X[te])
        out[name] = eval_scores(y[te], score)
        print(f"   → test {out[name]}")
    return out


# =============================================================================
# GraphSAGE ablation
# =============================================================================
def graphsage_ablation(struct, bond, y, splits, edge_index) -> dict[str, dict]:
    tr_mask = torch.from_numpy(splits == "train")
    va_mask = torch.from_numpy(splits == "val")
    te_mask = torch.from_numpy(splits == "test")
    y_t = torch.from_numpy(y).long()

    subsets = {
        "structural_only": struct,
        "bond_only": bond,
        "combined": np.hstack([struct, bond]),
    }

    n_pos = int(y_t[tr_mask].sum().item())
    n_neg = int(tr_mask.sum().item() - n_pos)
    pos_weight = n_neg / max(n_pos, 1)

    out = {}
    for name, X in subsets.items():
        torch.manual_seed(42)
        # z-score normalize (same as train_graphsage.py — features must be scaled
        # or GraphSAGE mean-aggregation is dominated by the largest-magnitude feature)
        X_norm = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        data = Data(x=torch.from_numpy(X_norm).float(),
                    edge_index=edge_index, y=y_t)
        data.num_nodes = X.shape[0]
        data.train_mask, data.val_mask, data.test_mask = tr_mask, va_mask, te_mask

        cfg = GraphSAGEConfig(in_channels=X.shape[1])
        model = GraphSAGE(cfg).to(DEVICE)
        optim = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=5e-4)
        loader = NeighborLoader(data, num_neighbors=list(cfg.fanout),
                                batch_size=256, input_nodes=data.train_mask,
                                shuffle=True)

        best_f1, best_state, patience_left = -1.0, None, 15
        print(f"[graphsage ablation] {name:<20s} in_channels={X.shape[1]}  training ...", end="", flush=True)
        t0 = time.time()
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
                val_score = torch.sigmoid(logits[va_mask]).numpy()
                val_pred = (val_score >= 0.5).astype(int)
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
        out[name] = eval_scores(y[te_mask.numpy()], test_score)
        print(f" done in {time.time() - t0:.1f}s, epochs={epoch}, val_best={best_f1:.4f}")
        print(f"   → test {out[name]}")
    return out


def plot_ablation(results: dict, out_path: Path):
    """Grouped bar chart of F1-macro across model x feature-subset."""
    subsets = ["structural_only", "bond_only", "combined"]
    labels = ["structural\n(4-d)", "BOND\n(400-d)", "combined\n(404-d)"]
    xgb_vals = [results["xgboost"][s]["f1_macro"] for s in subsets]
    gs_vals = [results["graphsage"][s]["f1_macro"] for s in subsets]

    x = np.arange(len(subsets))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.5))
    b1 = ax.bar(x - w/2, xgb_vals, w, label="XGBoost", color="#4c78a8")
    b2 = ax.bar(x + w/2, gs_vals, w, label="GraphSAGE", color="#e45756")
    for b, v in list(zip(b1, xgb_vals)) + list(zip(b2, gs_vals)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005,
                f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("F1-macro (test)")
    ax.set_ylim(0.4, max(max(xgb_vals), max(gs_vals)) + 0.05)
    ax.set_title("Ablation: where does the signal come from?")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f"[plot] saved {out_path}")


def main() -> int:
    REPORTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    url = os.environ.get("DATABASE_URL", DEFAULT_DB_URL)

    print("[load] pulling features + edges from Postgres")
    struct, bond, y, splits, edge_index = load_all(url)
    print(f"[load]  struct={struct.shape} bond={bond.shape} edges={edge_index.shape}")

    print("\n=== XGBoost ablation ===")
    xgb_results = xgb_ablation(struct, bond, y, splits)

    print("\n=== GraphSAGE ablation ===")
    gs_results = graphsage_ablation(struct, bond, y, splits, edge_index)

    all_results = {"xgboost": xgb_results, "graphsage": gs_results}
    with open(REPORTS_DIR / "ablation.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[save] {REPORTS_DIR / 'ablation.json'}")

    plot_ablation(all_results, FIG_DIR / "08_ablation.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
