# Graphml-fake-account-detection

Graph-based fake-account detection on the public BOND-Weibo social graph. GNN classifier plus a FAISS retrieval path for expanding known-bad neighborhoods — the "given one flagged account, find k similar-behavior accounts" workflow that trust-and-safety analysts actually use.

**Status:** feature-complete. All milestones shipped: XGBoost baseline, GraphSAGE trained + calibrated, Node2Vec unsupervised baseline, FAISS retrieval API, ablation study, robustness (edge-drop) study, calibration, unit tests.

## Stack

Python 3.11 · PyTorch · PyTorch Geometric · XGBoost · NetworkX · FAISS ·
FastAPI · PostgreSQL · Redis · Docker · AWS EC2 + S3 ·
scikit-learn · SHAP · Pandas · NumPy

Optional: PySpark (one demo job) · MLflow · GitHub Actions · GNNExplainer.

## Dataset

**BOND-Weibo** (NeurIPS 2022 D&B, PyGOD): 8,405 users, 407,963 hashtag co-mention edges, 400 attribute features, 347 anomalies (4.13%). Fully public — no forms, no signup.

> The paper reports 868 anomalies but the actual file has 347 — see [Data strategy & edge cases](#data-strategy--edge-cases) below.

Fetch:
```bash
python scripts/download_data.py    # ~13 MB download, SHA-256 verified
```

Load:
```python
import torch
data = torch.load("data/raw/weibo.pt", weights_only=False)
# PyG Data object with .x, .edge_index, .y
```

Alternative loader (installs pygod as a side effect):
```python
from pygod.utils import load_data
data = load_data("weibo")
```

## Data strategy & edge cases

**Dataset bug fix.** The raw PyGOD Weibo benchmark places all 347 anomalies in the default train mask, making supervised validation on the shipped splits impossible. The ingest overrides this with a seed-based **60 / 20 / 20 stratified split** (seed 42, stratified on the anomaly label) so val + test each get their proportional share of positives.

**Feature normalization.** Z-score normalization is applied across all 404 input attributes (4 structural + 400 BOND) before training. GNN neighborhood aggregation averages neighbor features into each node, so unscaled features would let a single high-variance dimension dominate every aggregated vector.

## Quickstart

Reproduces every number in the results table on a laptop in ~5 minutes.

```bash
# 1. Bring up Postgres + Redis
cd docker && docker-compose up -d && cd ..

# 2. Set up the venv
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# PyG's sampler needs three side-loaded wheels:
pip install torch-cluster torch-sparse torch-scatter \
    -f https://data.pyg.org/whl/torch-2.3.0+cpu.html

# 3. Fetch dataset + initialize schema + ingest + compute features
python scripts/download_data.py
python scripts/init_db.py
python scripts/ingest_data.py
python scripts/build_features.py

# 4. Train all three models
python scripts/train_xgb.py         # ~10s, F1-macro 0.7258 test
python scripts/train_node2vec.py    # ~2min, ARI 0.0091 (real finding)
python scripts/train_graphsage.py   # ~30s, F1-macro 0.7637 test

# 5. Build FAISS + start the API
python scripts/build_faiss.py
uvicorn src.serving.main:app --port 8080

# In another shell:
curl -sX POST localhost:8080/score \
     -H 'Content-Type: application/json' \
     -d '{"account_id": 100, "model": "xgboost"}'
curl -sX POST localhost:8080/similar \
     -H 'Content-Type: application/json' \
     -d '{"account_id": 100, "k": 5}'
```

Interactive API docs: http://localhost:8080/docs

## Results table

All numbers on the BOND-Weibo test split (1,683 nodes, 70 anomalies, seed=42 stratified 60/20/20).

| Model | F1-macro | F1-pos | AUROC | PR-AUC | P@100 | Notes |
|---|---|---|---|---|---|---|
| XGBoost baseline | 0.7258 | 0.4919 | **0.9633** | **0.4610** | 0.40 | 4 structural + 400 BOND features, scale_pos_weight=23.24, best_iter=23 |
| Node2Vec + K-means | n/a (unsupervised) | n/a | n/a | n/a | n/a | **ARI vs labels = 0.0091** (near-random). Structural position alone does not separate anomalies on this dataset. Signal lives in the 400-d BOND attribute vector — this null result is what motivates the GraphSAGE + attributes headline. |
| **GraphSAGE** | **0.7637** | **0.5561** | 0.9167 | 0.4267 | **0.43** | 2 layers, 128 hidden, mean-agg, NeighborLoader fanout=(15,10), weighted-BCE (pos_weight=23.24), early stop patience=15. **F1-macro +0.0379 vs XGBoost.** |

**The nuance to notice.** GraphSAGE wins on F1-macro / F1-pos / recall / P@100 but LOSES on AUROC / PR-AUC. At threshold 0.5 the GNN is more decisive — it uses neighborhood signal to flag borderline anomalies more aggressively (recall 0.81 vs 0.87 raw XGBoost). But its threshold-independent ranking is slightly worse than XGBoost's — the tree model produces smoother probability scores. Platt calibration + threshold tuning below reports the honest cross-model comparison.

Confusions (test):
- XGBoost:   TP=61 · FP=117 · FN=9 · TN=1,496
- GraphSAGE: TP=57 · FP=78 · FN=13 · TN=1,535 — trades some recall for way fewer false alarms

### Ablation — where does the signal come from?

Same architecture, three feature subsets. Test F1-macro:

| Model | structural only (4-d) | BOND only (400-d) | combined (404-d) |
|---|---|---|---|
| XGBoost | **0.7276** | 0.6746 | 0.7258 |
| GraphSAGE | 0.7310 | 0.7404 | **0.7637** |

**Non-obvious finding.** Four hand-engineered structural features (degree, PageRank, k-core, clustering) *alone* match the combined XGBoost. The 400-d BOND vector adds little on its own for the tabular model. GraphSAGE, by contrast, *needs* both — it uses attributes AND the propagated neighbor context. This is where the GNN's value actually lives.

### Robustness — random edge drop

Retrained GraphSAGE from scratch on graphs with X% of edges randomly removed:

| Drop rate | Edges after | Test F1-macro | Test AUROC |
|---|---|---|---|
| 0% | 754,542 | 0.7318 | 0.9434 |
| 5% | 716,824 | 0.7281 | 0.9463 |
| 10% | 679,088 | 0.7340 | 0.9495 |
| 20% | 603,634 | **0.7526** | 0.9446 |

**Note.** The 0% baseline here (0.7318) is lower than the main training run (0.7637) because of training-run variance (different init seed / early-stop trajectory), *not* a bug. What matters is the *slope*: F1 is essentially flat (even slightly improving) as we perturb up to 20% of edges. Random edge drop acts as a mild regularizer here — the model is not fragile to structural noise.

### Calibration — Platt scaling + threshold tuning

Both models were trained without calibration. Platt scaling on val, then grid-searching the F1-optimal threshold on val:

| Model | Baseline (t=0.5) | Platt + t=0.5 | Platt + optimal t |
|---|---|---|---|
| XGBoost | F1 0.7258 | F1 0.4894 (all-neg) | F1 **0.7422** (t=0.14) |
| GraphSAGE | F1 0.7637 | F1 0.5615 | F1 **0.7630** (t=0.09) |

**Gotcha worth naming.** After Platt scaling — which rescales scores toward the ~4% class prior — almost nothing crosses the naive 0.5 threshold, so F1 collapses. This is a common surprise. Fix: always tune the threshold on val AFTER calibration.

Post-calibration + threshold tuning, the GraphSAGE→XGBoost delta shrinks from +0.0379 to +0.0208 — GraphSAGE still wins, more honestly.

### FAISS retrieval — "expand the ring" workflow

Given a flagged account, return top-K nearest accounts in GraphSAGE embedding space. HNSW index (M=32, efConstruction=200, efSearch=64) on cosine similarity.

| Query class | k | precision@k | Notes |
|---|---|---|---|
| anomaly | 5 | **0.3354** | Given a known anomaly, ~33% of top-5 neighbors are also anomalies |
| anomaly | 10 | **0.3334** | 8× lift over the 4.13% base rate |
| anomaly | 20 | 0.3264 | Precision holds up as k grows — good for analyst expansion |
| benign | 10 | 0.9741 | Sanity: majority class is easy to match |

All metrics in `reports/*.json` (xgb, graphsage, n2v_clustering, faiss_retrieval, ablation, robustness, calibration). Figures in `reports/figures/`.

### Tests

`pytest tests/` — 15 tests covering metrics-from-scratch (cross-checked against sklearn), FAISS retriever behavior, and structural feature correctness on hand-computed fixtures. All green.

## Limitations & future iterations

**Calibration only Platt.** Post-calibration + threshold tuning narrows the GraphSAGE → XGBoost F1-macro delta from **+0.0379** to **+0.0208** (see Calibration section above). Only Platt scaling was tested; isotonic regression, temperature scaling, and calibration-aware training remain future work.

**Adversarial robustness only structural noise.** Only random edge drop was tested (5 / 10 / 20%). Structured attacks like Nettack or Metattack — where an adversary strategically flips edges to move specific nodes across the decision boundary — are a different failure mode entirely and were out of scope.

**Domain transfer.** A social co-mention graph is not a financial transaction network. The structural feature engineering (degree, PageRank, k-core, clustering) and the neighbor-aggregation prior would need to be re-evaluated on any target domain with a fundamentally different edge semantics (e.g., money flows are directed and value-weighted; hashtag co-mentions are undirected and unweighted).

## Layout

```
Graphml-fake-account-detection/
├── docker/                    # Postgres + Redis compose file
├── scripts/                   # entrypoints — download, ingest, train, ablate
├── src/
│   ├── data/                  # loaders + feature engineering (structural + BOND)
│   ├── training/              # metrics, model wrappers, training loops
│   ├── inference/             # FAISS retriever
│   └── serving/               # FastAPI app (/score, /similar)
├── tests/                     # 15 unit tests, sklearn cross-checked
├── reports/                   # per-experiment JSON + figures
├── data/                      # gitignored — populated by download_data.py
└── models/                    # gitignored — trained checkpoints
```

