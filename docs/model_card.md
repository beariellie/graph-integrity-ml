# Model Card — Graphml-fake-account-detection

Format: Mitchell et al. (2019) "Model Cards for Model Reporting"
Version: v0.1 · 2026-08-02

## Model details

| | |
|---|---|
| **Name** | Graphml-fake-account-detection (bundles two models) |
| **Version** | 0.1 |
| **Models** | (a) XGBoost tabular baseline; (b) GraphSAGE inductive GNN classifier |
| **Owner** | Hathaway Goh Yi Qing (NTU DS&E) |
| **Framework** | XGBoost 2.1.1; PyTorch 2.3.1 + PyTorch Geometric 2.5.3 |
| **Training data** | BOND-Weibo (Liu et al., NeurIPS D&B 2022): 8,405 users, 407,963 hashtag co-mention edges, 400 attribute features, 347 anomalies (4.13%) |
| **License** | MIT (code); datasets under their respective licenses |

## Intended use

**Intended:** Research / educational study of graph-based anomaly detection. Ranking accounts by risk for analyst review + "expand the ring" retrieval of similar-behavior accounts.

**Not intended:**
- Automated account termination / demonetization without human review — false-positive rate is not low enough for irreversible action.
- Any downstream that treats the score as a genetic / demographic / identity claim.
- Deployment on graphs structurally different from BOND-Weibo (Twitter-scale social, financial transactions, e-commerce) without re-training + re-evaluation.

## Training data + splits

- **Source:** [`pygod-team/data/weibo.pt.zip`](https://github.com/pygod-team/data), SHA-256 `6467688d328f...` (see `scripts/download_data.py`).
- **Split:** the dataset ships train/val/test masks, but **all 347 anomalies land in the train split** (designed for their unsupervised benchmark, not supervised eval). We fall back to a stratified 60/20/20 split by label with `seed=42`. `scripts/ingest_data.py` validates the provided masks and warns.
- **Preprocessing:** z-score normalization of all 404 input features before GraphSAGE (aggregated features must live on comparable scales).

## Evaluation data + metrics

Test split (1,683 nodes, 70 anomalies, seed=42):

| Model | F1-macro | F1-pos | AUROC | PR-AUC | P@100 | Notes |
|---|---|---|---|---|---|---|
| XGBoost | 0.7258 | 0.4919 | **0.9633** | **0.4610** | 0.40 | Tabular baseline |
| GraphSAGE | **0.7637** | **0.5561** | 0.9167 | 0.4267 | **0.43** | Main model, F1-macro +0.0379 |
| Node2Vec + K-means | ARI = 0.0091 | — | — | — | — | Unsupervised; **structural alone doesn't cluster anomalies** |
| FAISS retrieval (on GraphSAGE emb) | p@10 = 0.3334 | — | — | — | — | 8× lift over 4.13% base rate |

## Ethical considerations + known limitations

- **Weibo ≠ TikTok / Twitter.** Structural properties differ; do not extrapolate absolute performance.
- **Subgroup performance unmeasured.** Weibo dataset carries no demographic / geographic / language attributes we can slice on. Any subgroup analysis for a real deployment would require enriching the graph with those attributes and re-evaluating.
- **Feedback loops.** Flagging an account changes its owner's behavior (and their followers'). Repeated retraining on flagged data risks drift.
- **Adversarial robustness partially covered.** We did NOT run Nettack / Metattack (research-tier attacks). Random edge-perturbation stress test is on the roadmap (see spec §5.2). Do not assume this model is robust to a determined structural adversary.
- **No calibration.** Raw XGBoost + GraphSAGE probabilities have not been Platt-scaled or isotonic-regressed. `risk_score` values should not be compared across models directly.

## What we would do next

1. **Platt-scale both models** and compare at the same operating point (the AUROC-vs-F1 discrepancy suggests threshold-calibration matters here).
2. **Ablation:** BOND features only vs. structural only vs. combined, on both models — quantify how much each source contributes.
3. **Robustness curve:** F1-degradation under 5% / 10% / 20% random edge-drop.
4. **Time-series eval on TwiBot-22** or **BOND-T-Finance** for a second dataset validation.
5. **Model registry via MLflow** + shadow deployment pattern for the FastAPI serving path.
