"""
Platt scaling — fit a logistic regression on top of each model's raw scores so
their probabilities become comparable and better-calibrated.

WHY calibration matters for THIS project:
  In the results table we noticed GraphSAGE wins F1-macro but LOSES AUROC vs
  XGBoost. That gap says something specific: at threshold=0.5 the GNN is more
  decisive, but its raw scores rank worse. Platt scaling refits the mapping
  from raw score → probability, letting us compare both models at the SAME
  operating point (P(anomaly) ≥ 0.5) fairly.

WHY Platt (not isotonic, not temperature scaling):
  * Platt = fit sigmoid a·s + b on validation scores. 2 parameters, works well
    on small val sets. First choice for binary problems.
  * Isotonic regression: non-parametric, flexible, but overfits on small val.
    Our val has 1,680 rows with only 69 anomalies — too few for isotonic.
  * Temperature scaling: 1-parameter, specific to softmax multi-class. This is
    binary, so Platt is the direct analog.

Prereqs: both models trained (train_xgb.py + train_graphsage.py have run).

Outputs:
  reports/calibration.json
  reports/figures/10_calibration.png
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import psycopg
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.graphsage import GraphSAGE, GraphSAGEConfig  # noqa: E402
from src.training.metrics import auroc, confusion_binary, f1_macro, precision_recall_f1  # noqa: E402

DEFAULT_DB_URL = "postgresql://graph:graph@localhost:5432/graph_integrity"
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_scores(url: str):
    """Get val + test raw scores from both models, plus true labels."""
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
    X_raw = np.hstack([struct, bond])
    X_norm = (X_raw - X_raw.mean(axis=0)) / (X_raw.std(axis=0) + 1e-8)

    # XGBoost scores
    with open(MODELS_DIR / "xgb_baseline.pkl", "rb") as f:
        xgb = pickle.load(f)
    xgb_scores = xgb.predict_proba(X_raw)[:, 1]

    # GraphSAGE scores (full-batch inference)
    ckpt = torch.load(MODELS_DIR / "graphsage.pt", weights_only=False, map_location="cpu")
    cfg = GraphSAGEConfig(**ckpt["config"])
    gs = GraphSAGE(cfg)
    gs.load_state_dict(ckpt["state_dict"])
    gs.eval()
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    with torch.no_grad():
        logits = gs(torch.from_numpy(X_norm).float(), edge_index).squeeze(-1)
        gs_scores = torch.sigmoid(logits).numpy()

    return {
        "y": y,
        "splits": splits,
        "xgb_scores": xgb_scores,
        "gs_scores": gs_scores,
    }


def platt_calibrate(val_scores: np.ndarray, val_labels: np.ndarray,
                    test_scores: np.ndarray) -> np.ndarray:
    """Fit logistic regression on val (score → label), apply to test scores."""
    # WHY reshape(-1, 1): sklearn expects a 2-D feature matrix.
    lr = LogisticRegression(C=1e6)  # C large → nearly no regularization (2 params only)
    lr.fit(val_scores.reshape(-1, 1), val_labels)
    return lr.predict_proba(test_scores.reshape(-1, 1))[:, 1]


def find_best_threshold_on_val(val_y: np.ndarray, val_score: np.ndarray) -> float:
    """Grid-search the threshold that maximizes val F1-macro.

    WHY: naive Platt scaling rescales scores toward the class prior (~4% here),
    so the 0.5 default threshold becomes wrong. Always tune the threshold on
    val AFTER any calibration step.
    """
    best_f1, best_t = -1.0, 0.5
    for t in np.linspace(0.01, 0.99, 99):
        pred = (val_score >= t).astype(int)
        f1 = f1_macro(val_y, pred)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t)


def summarize(name: str, y: np.ndarray, s: np.ndarray, threshold=0.5) -> dict:
    pred = (s >= threshold).astype(int)
    tp, fp, fn, tn = confusion_binary(y, pred)
    prec, rec, f1p = precision_recall_f1(tp, fp, fn)
    return {
        "name": name,
        "threshold": round(threshold, 4),
        "f1_macro": round(f1_macro(y, pred), 4),
        "f1_pos": round(f1p, 4),
        "precision_pos": round(prec, 4),
        "recall_pos": round(rec, 4),
        "auroc": round(auroc(y, s), 4),
    }


def plot_reliability(results: dict, out_path: Path):
    """Reliability diagram: bin predicted probabilities, plot fraction positive."""
    fig, ax = plt.subplots(figsize=(6, 6))
    bins = np.linspace(0, 1, 11)
    for name, (y, s, color) in results.items():
        bin_centers, fracs = [], []
        for i in range(len(bins) - 1):
            mask = (s >= bins[i]) & (s < bins[i + 1])
            if mask.sum() > 0:
                bin_centers.append((bins[i] + bins[i + 1]) / 2)
                fracs.append(y[mask].mean())
        ax.plot(bin_centers, fracs, marker="o", label=name, color=color)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfect calibration")
    ax.set_xlabel("predicted P(anomaly)")
    ax.set_ylabel("empirical fraction anomaly")
    ax.set_title("Reliability diagram (test set)")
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

    print("[load] scores from both models")
    d = load_scores(url)
    va, te = d["splits"] == "val", d["splits"] == "test"

    # Also compute Platt-calibrated val scores so we can grid-search a val-optimal threshold
    xgb_va_cal = platt_calibrate(d["xgb_scores"][va], d["y"][va], d["xgb_scores"][va])
    gs_va_cal = platt_calibrate(d["gs_scores"][va], d["y"][va], d["gs_scores"][va])
    xgb_te_cal = platt_calibrate(d["xgb_scores"][va], d["y"][va], d["xgb_scores"][te])
    gs_te_cal = platt_calibrate(d["gs_scores"][va], d["y"][va], d["gs_scores"][te])

    # WHY: after Platt scaling the 0.5 threshold becomes inappropriate on
    # imbalanced problems (scores get squashed toward the class prior).
    # The FAIR comparison is at each model's F1-optimal threshold on val.
    xgb_best_t = find_best_threshold_on_val(d["y"][va], xgb_va_cal)
    gs_best_t = find_best_threshold_on_val(d["y"][va], gs_va_cal)
    print(f"[threshold] xgb best on val = {xgb_best_t:.3f}")
    print(f"[threshold] gs  best on val = {gs_best_t:.3f}")

    out = {
        "xgb_before":                 summarize("xgb_before", d["y"][te], d["xgb_scores"][te]),
        "xgb_after_platt_default_t":  summarize("xgb_after_platt_default_t", d["y"][te], xgb_te_cal),
        "xgb_after_platt_optimal_t":  summarize("xgb_after_platt_optimal_t", d["y"][te], xgb_te_cal, threshold=xgb_best_t),
        "gs_before":                  summarize("gs_before", d["y"][te], d["gs_scores"][te]),
        "gs_after_platt_default_t":   summarize("gs_after_platt_default_t", d["y"][te], gs_te_cal),
        "gs_after_platt_optimal_t":   summarize("gs_after_platt_optimal_t", d["y"][te], gs_te_cal, threshold=gs_best_t),
    }
    for k, v in out.items():
        print(f"  {k:32s} {v}")

    with open(REPORTS_DIR / "calibration.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[save] {REPORTS_DIR / 'calibration.json'}")

    plot_reliability(
        {
            "XGBoost (raw)":         (d["y"][te], d["xgb_scores"][te], "#4c78a8"),
            "XGBoost (Platt)":       (d["y"][te], xgb_te_cal, "#1f4e79"),
            "GraphSAGE (raw)":       (d["y"][te], d["gs_scores"][te], "#e45756"),
            "GraphSAGE (Platt)":     (d["y"][te], gs_te_cal, "#8b1a1a"),
        },
        FIG_DIR / "10_calibration.png",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
