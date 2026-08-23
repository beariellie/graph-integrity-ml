"""
Train GraphSAGE on BOND-Weibo with mini-batch NeighborLoader.

Prereqs: docker + schema + ingest + features all done.

Usage:
  python scripts/train_graphsage.py

Outputs:
  models/graphsage.pt                  — trained model state_dict
  models/graphsage_emb.npy             — penultimate-layer embeddings (for FAISS)
  reports/graphsage_metrics.json       — headline metrics
  reports/figures/07_graphsage_confusion.png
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
from src.training.metrics import auroc, confusion_binary, f1_macro, pr_auc, precision_at_k, precision_recall_f1  # noqa: E402

DEFAULT_DB_URL = "postgresql://graph:graph@localhost:5432/graph_integrity"
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------------------------------------------------------
# LOAD — build a PyG Data object with x, edge_index, y, and split masks
# -----------------------------------------------------------------------------
def load_pyg(url: str) -> Data:
    """Load everything needed for supervised GraphSAGE training."""
    print("[load] pulling features + labels + splits")
    t = time.time()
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

    n = len(rows)
    splits = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows], dtype=np.int64)
    struct = np.array([r[3:7] for r in rows], dtype=np.float32)
    bond = np.array([r[7] for r in rows], dtype=np.float32)
    x = np.hstack([struct, bond])                                    # (N, 404)

    # WHY z-score normalize node features:
    #   GraphSAGE mean-aggregates neighbor features. Raw features have
    #   very different scales (pagerank ~1e-4 vs degree in thousands) — without
    #   normalization, one feature dominates and training becomes unstable.
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    data = Data(
        x=torch.from_numpy(x).float(),
        edge_index=edge_index,
        y=torch.from_numpy(y).long(),
    )
    data.num_nodes = n
    data.train_mask = torch.from_numpy(splits == "train")
    data.val_mask = torch.from_numpy(splits == "val")
    data.test_mask = torch.from_numpy(splits == "test")
    print(f"[load]  {n} nodes, x shape {tuple(data.x.shape)}, "
          f"train/val/test = {int(data.train_mask.sum())}/{int(data.val_mask.sum())}/{int(data.test_mask.sum())}"
          f"  in {time.time() - t:.2f}s")
    return data


# -----------------------------------------------------------------------------
# EVAL — full-batch inference on val/test masks
# -----------------------------------------------------------------------------
@torch.no_grad()
def eval_mask(model, data, mask, threshold=0.5, name="") -> dict:
    model.eval()
    logits = model(data.x.to(DEVICE), data.edge_index.to(DEVICE)).squeeze(-1).cpu()
    y_true = data.y[mask].numpy()
    y_score = torch.sigmoid(logits[mask]).numpy()
    y_pred = (y_score >= threshold).astype(int)
    tp, fp, fn, tn = confusion_binary(y_true, y_pred)
    prec, rec, f1p = precision_recall_f1(tp, fp, fn)
    f1m = f1_macro(y_true, y_pred)
    return {
        "split": name,
        "f1_macro": round(f1m, 4),
        "f1_pos": round(f1p, 4),
        "precision_pos": round(prec, 4),
        "recall_pos": round(rec, 4),
        "auroc": round(auroc(y_true, y_score), 4),
        "pr_auc": round(pr_auc(y_true, y_score), 4),
        "precision_at_100": round(precision_at_k(y_true, y_score, 100), 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "n": int(mask.sum()),
    }


# -----------------------------------------------------------------------------
# TRAIN
# -----------------------------------------------------------------------------
def train():
    torch.manual_seed(42)
    MODELS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    url = os.environ.get("DATABASE_URL", DEFAULT_DB_URL)
    data = load_pyg(url)

    n_pos = int(data.y[data.train_mask].sum().item())
    n_neg = int(data.train_mask.sum().item() - n_pos)
    pos_weight = n_neg / max(n_pos, 1)
    print(f"[train] class imbalance in TRAIN: {n_pos} pos / {n_neg} neg → pos_weight={pos_weight:.2f}")

    cfg = GraphSAGEConfig(in_channels=data.x.shape[1])
    model = GraphSAGE(cfg).to(DEVICE)
    print(f"[model] GraphSAGE {cfg.in_channels}->{cfg.hidden_channels}->{cfg.out_channels}, "
          f"{sum(p.numel() for p in model.parameters()):,} params")

    optim = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=5e-4)

    # WHY NeighborLoader for the training loop:
    #   Even though this graph fits in memory, sampling neighbors mimics
    #   the pattern that would be REQUIRED at 100M+ nodes. Interview signal
    #   worth carrying. fanout=(15,10) means: hop-1 samples up to 15
    #   neighbors, hop-2 samples up to 10 of THEIR neighbors. Bounds the
    #   receptive field per target node.
    train_loader = NeighborLoader(
        data,
        num_neighbors=list(cfg.fanout),
        batch_size=256,
        input_nodes=data.train_mask,
        shuffle=True,
    )

    # Early stopping on val F1-macro
    best_val_f1 = -1.0
    best_state = None
    patience = 15
    patience_left = patience
    max_epochs = 100

    hist = []
    print(f"[train] max {max_epochs} epochs, patience {patience}")
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optim.zero_grad()
            # WHY batch.batch_size for the loss slice:
            #   NeighborLoader returns the target nodes FIRST in the batch.
            #   We compute loss only on those; the rest are just structural
            #   context for message passing.
            logits = model(batch.x, batch.edge_index).squeeze(-1)
            loss = weighted_bce_with_logits(
                logits[: batch.batch_size],
                batch.y[: batch.batch_size],
                pos_weight=pos_weight,
            )
            loss.backward()
            optim.step()
            total_loss += loss.item()
            n_batches += 1

        val = eval_mask(model, data, data.val_mask, name="val")
        hist.append({"epoch": epoch, "loss": total_loss / n_batches, **val})
        print(f"  ep {epoch:>3d}  loss={total_loss/n_batches:.4f}  "
              f"val F1m={val['f1_macro']:.4f}  AUROC={val['auroc']:.4f}  "
              f"PR-AUC={val['pr_auc']:.4f}")

        if val["f1_macro"] > best_val_f1:
            best_val_f1 = val["f1_macro"]
            best_state = copy.deepcopy(model.state_dict())
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[early stop] no val improvement for {patience} epochs")
                break

    # Restore best
    model.load_state_dict(best_state)
    print(f"\n[final] best val F1-macro = {best_val_f1:.4f}")

    val_final = eval_mask(model, data, data.val_mask, name="val")
    test_final = eval_mask(model, data, data.test_mask, name="test")
    print(f"[val ] {val_final}")
    print(f"[test] {test_final}")

    # ---- Save artifacts ----
    torch.save({"state_dict": model.state_dict(), "config": vars(cfg)},
               MODELS_DIR / "graphsage.pt")
    print(f"[save] {MODELS_DIR / 'graphsage.pt'}")

    with torch.no_grad():
        emb = model.embed(data.x.to(DEVICE), data.edge_index.to(DEVICE)).cpu().numpy()
    np.save(MODELS_DIR / "graphsage_emb.npy", emb)
    print(f"[save] {MODELS_DIR / 'graphsage_emb.npy'} shape={emb.shape}")

    metrics = {
        "config": {**vars(cfg), "fanout": list(cfg.fanout)},
        "class_imbalance": {"n_pos_train": n_pos, "n_neg_train": n_neg, "pos_weight": pos_weight},
        "val": val_final,
        "test": test_final,
        "epochs_run": len(hist),
        "best_val_f1_macro": round(best_val_f1, 4),
    }
    with open(REPORTS_DIR / "graphsage_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[save] {REPORTS_DIR / 'graphsage_metrics.json'}")

    # confusion plot
    cm = np.array([[test_final["confusion"]["tn"], test_final["confusion"]["fp"]],
                   [test_final["confusion"]["fn"], test_final["confusion"]["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks([0, 1], ["pred 0", "pred 1"])
    ax.set_yticks([0, 1], ["true 0", "true 1"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_title(f"GraphSAGE — test confusion  (F1-macro {test_final['f1_macro']})")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_graphsage_confusion.png", dpi=100)
    plt.close()
    print(f"[save] {FIG_DIR / '07_graphsage_confusion.png'}")


if __name__ == "__main__":
    train()
