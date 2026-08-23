"""
Train the XGBoost baseline: load features from Postgres → train → evaluate
on val + test → save model + metrics + SHAP.

Prereqs:
  1) docker stack running
  2) schema initialized
  3) data ingested (scripts/ingest_data.py)
  4) structural features computed (scripts/build_features.py)

Usage:
  python scripts/train_xgb.py

Outputs:
  models/xgb_baseline.pkl              — trained model
  reports/xgb_metrics.json             — headline metrics
  reports/figures/04_xgb_shap.png      — SHAP summary plot
  reports/figures/05_xgb_confusion.png — confusion matrix on test
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import psycopg
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.xgb_baseline import XGBConfig, fit, predict_proba  # noqa: E402
from src.training.metrics import auroc, f1_macro, pr_auc, precision_at_k, precision_recall_f1, confusion_binary  # noqa: E402

DEFAULT_DB_URL = "postgresql://graph:graph@localhost:5432/graph_integrity"
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"


# -----------------------------------------------------------------------------
# LOAD — pull features + labels + splits, materialize as numpy arrays
# -----------------------------------------------------------------------------
def load_dataset(url: str):
    """Return (X, y, split_vec, feature_names).

    X shape: (n_nodes, 4 structural + 400 bond) = (8405, 404)
    y shape: (n_nodes,)
    split_vec: array of str 'train'|'val'|'test' per node
    """
    print("[load] pulling features + labels")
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

    node_ids = np.array([r[0] for r in rows])
    splits = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows], dtype=int)
    struct = np.array([r[3:7] for r in rows], dtype=float)
    bond = np.array([r[7] for r in rows], dtype=float)  # 400-d each
    X = np.hstack([struct, bond])
    feature_names = (
        ["degree", "pagerank", "k_core", "clustering_coeff"]
        + [f"bond_{i}" for i in range(bond.shape[1])]
    )
    print(f"[load]  {len(y)} rows, X shape {X.shape} in {time.time() - t:.2f}s")
    return X, y, splits, feature_names, node_ids


# -----------------------------------------------------------------------------
# EVAL — one function, both val and test go through it
# -----------------------------------------------------------------------------
def evaluate(name: str, y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute the headline metrics and print a compact report line."""
    y_pred = (y_score >= threshold).astype(int)
    tp, fp, fn, tn = confusion_binary(y_true, y_pred)
    prec, rec, f1_pos = precision_recall_f1(tp, fp, fn)
    f1m = f1_macro(y_true, y_pred)
    roc = auroc(y_true, y_score)
    prauc = pr_auc(y_true, y_score)
    p_at_50 = precision_at_k(y_true, y_score, k=50)
    p_at_100 = precision_at_k(y_true, y_score, k=100)

    print(
        f"[{name:>5s}] "
        f"F1-macro={f1m:.4f}  "
        f"F1-pos={f1_pos:.4f}  "
        f"AUROC={roc:.4f}  "
        f"PR-AUC={prauc:.4f}  "
        f"P@50={p_at_50:.2f}  P@100={p_at_100:.2f}  "
        f"(TP={tp} FP={fp} FN={fn} TN={tn})"
    )
    return {
        "split": name,
        "threshold": threshold,
        "f1_macro": round(f1m, 4),
        "f1_pos": round(f1_pos, 4),
        "precision_pos": round(prec, 4),
        "recall_pos": round(rec, 4),
        "auroc": round(roc, 4),
        "pr_auc": round(prauc, 4),
        "precision_at_50": round(p_at_50, 4),
        "precision_at_100": round(p_at_100, 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


# -----------------------------------------------------------------------------
# SHAP — top-K global feature importance
# -----------------------------------------------------------------------------
def save_shap_plot(model, X_test, feature_names, out_path: Path):
    """SHAP summary plot showing which features move the anomaly score."""
    print("[shap] computing values (TreeExplainer — exact + fast)")
    t = time.time()
    explainer = shap.TreeExplainer(model)
    # WHY explicit .values (not the Explanation obj):
    #   XGBoost 2.x TreeExplainer returns raw arrays; keep it explicit.
    sv = explainer.shap_values(X_test)
    print(f"[shap]  done in {time.time() - t:.2f}s")

    plt.figure(figsize=(8, 6))
    shap.summary_plot(
        sv, X_test, feature_names=feature_names,
        max_display=15, show=False, plot_size=(8, 6),
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f"[shap] saved {out_path}")


def save_confusion_plot(y_true, y_pred, out_path: Path):
    """Confusion matrix as a small heatmap."""
    tp, fp, fn, tn = confusion_binary(y_true, y_pred)
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["pred 0 (benign)", "pred 1 (anomaly)"])
    ax.set_yticks([0, 1], ["true 0", "true 1"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14)
    ax.set_title(f"XGBoost baseline — test confusion")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f"[cm] saved {out_path}")


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main() -> int:
    MODELS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    url = os.environ.get("DATABASE_URL", DEFAULT_DB_URL)
    X, y, splits, feature_names, node_ids = load_dataset(url)

    tr_mask = splits == "train"
    va_mask = splits == "val"
    te_mask = splits == "test"
    print(f"[split] train={tr_mask.sum()} val={va_mask.sum()} test={te_mask.sum()}")

    model = fit(X[tr_mask], y[tr_mask], X[va_mask], y[va_mask], XGBConfig())

    val_score = predict_proba(model, X[va_mask])
    test_score = predict_proba(model, X[te_mask])

    print()
    metrics = {
        "val": evaluate("val", y[va_mask], val_score),
        "test": evaluate("test", y[te_mask], test_score),
        "n_features": X.shape[1],
        "features_structural": 4,
        "features_bond": X.shape[1] - 4,
        "hyperparams": {
            "n_estimators_used": int(model.best_iteration + 1),
            "max_depth": model.max_depth,
            "learning_rate": model.learning_rate,
        },
    }

    # Save artifacts
    with open(MODELS_DIR / "xgb_baseline.pkl", "wb") as f:
        pickle.dump(model, f)
    print(f"[save] {MODELS_DIR / 'xgb_baseline.pkl'}")

    with open(REPORTS_DIR / "xgb_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[save] {REPORTS_DIR / 'xgb_metrics.json'}")

    save_shap_plot(model, X[te_mask], feature_names, FIG_DIR / "04_xgb_shap.png")
    y_pred_test = (test_score >= 0.5).astype(int)
    save_confusion_plot(y[te_mask], y_pred_test, FIG_DIR / "05_xgb_confusion.png")

    return 0


if __name__ == "__main__":
    sys.exit(main())
