"""
Classification metrics — implemented from scratch for the teaching value, then
cross-checked against sklearn in tests.

WHY from scratch:
  F1 and AUROC are short formulas; implementing them explicitly makes the
  math legible in the codebase rather than hidden behind a library call.
  The definitions are three lines each.

WHY also validate against sklearn:
  Tests catch subtle bugs (off-by-one in AUROC's rank ties, division-by-zero
  in F1 when a class has no predictions).
"""

from __future__ import annotations

import numpy as np


# -----------------------------------------------------------------------------
# CONFUSION MATRIX — the primitive everything else builds on
# -----------------------------------------------------------------------------
def confusion_binary(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    """Return (TP, FP, FN, TN) for binary classification.

    Convention: positive class = 1 (anomaly). Everything else = 0.
    """
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    return tp, fp, fn, tn


# -----------------------------------------------------------------------------
# PRECISION / RECALL / F1
# -----------------------------------------------------------------------------
def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Standard formulas — with the safe-divide dance so we don't crash on empty.

    WHY guard against division-by-zero:
      If a model predicts NO positives, precision = 0/0. Sklearn returns 0
      with a warning; we do the same silently. The convention when a model
      predicts all negatives is precision = 0 (not undefined) so downstream
      code can sort or compare without special-casing.
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 for the positive class (label=1)."""
    tp, fp, fn, _ = confusion_binary(y_true, y_pred)
    return precision_recall_f1(tp, fp, fn)[2]


def f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Unweighted average of F1 over both classes.

    WHY macro (not micro / weighted) for imbalanced problems:
      With 4% anomalies:
        * micro F1 ~= accuracy — dominated by the majority class, misleading
        * weighted F1 also dominated by majority
        * macro treats the two classes equally — hard mode, the honest number
      Every fraud / anomaly / rare-class problem should report F1-macro
      (or PR-AUC) as the headline, not accuracy.
    """
    tp, fp, fn, tn = confusion_binary(y_true, y_pred)
    _, _, f1_pos = precision_recall_f1(tp, fp, fn)
    # For the negative class, negatives are the "positives": TN↔TP, FN↔FP.
    _, _, f1_neg = precision_recall_f1(tn, fn, fp)
    return (f1_pos + f1_neg) / 2


# -----------------------------------------------------------------------------
# ROC-AUC — via the rank-based / probabilistic-interpretation formula
# -----------------------------------------------------------------------------
def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under ROC — equal to P(score of positive > score of negative).

    WHY the rank formula (not integrate the ROC curve):
      Mathematically identical but numerically cleaner and MUCH easier to
      remember. The derivation:

          U = sum_{pos, neg} 1[score(pos) > score(neg)]  +  0.5 * ties
          AUROC = U / (n_pos * n_neg)

      This is the Mann-Whitney U statistic normalized. It is exactly the
      probability that a randomly drawn positive scores higher than a
      randomly drawn negative — the geometric ROC-area is a coincidence.
    """
    y_true = y_true.astype(int)
    y_score = y_score.astype(float)

    pos_scores = y_score[y_true == 1]
    neg_scores = y_score[y_true == 0]
    n_pos, n_neg = len(pos_scores), len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return 0.5  # undefined; return chance-level

    # WHY sort + rank (instead of the O(n_pos * n_neg) double loop):
    #   Direct double loop is O(N^2); on 8k rows that's 64M comparisons —
    #   fine but wasteful. Ranking is O(N log N). This is the exact same
    #   algorithm scipy.stats.mannwhitneyu uses under the hood.
    all_scores = np.concatenate([pos_scores, neg_scores])
    all_labels = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    order = np.argsort(all_scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(all_scores) + 1)

    # Average ranks for tied scores — the +0.5 in the rank formula.
    _, inverse, counts = np.unique(all_scores, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        for i, c in enumerate(counts):
            if c > 1:
                mask = inverse == i
                mean_rank = ranks[mask].mean()
                ranks[mask] = mean_rank

    sum_ranks_pos = ranks[all_labels == 1].sum()
    U = sum_ranks_pos - n_pos * (n_pos + 1) / 2
    return float(U / (n_pos * n_neg))


# -----------------------------------------------------------------------------
# PR-AUC — average precision, via the sklearn-style step integration
# -----------------------------------------------------------------------------
def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under precision-recall (a.k.a. average precision).

    WHY report PR-AUC on imbalanced problems:
      ROC-AUC is optimistic when negatives dominate — a random model gets
      0.5, but so does a nearly-useless one because FPR looks small when
      TN is huge. PR-AUC only sees the positive class in the denominator,
      so it stays honest.
    """
    y_true = y_true.astype(int)
    order = np.argsort(-y_score, kind="mergesort")  # descending
    y_true = y_true[order]
    tp = np.cumsum(y_true)
    fp = np.cumsum(1 - y_true)
    precision = tp / (tp + fp + 1e-12)
    recall = tp / max(y_true.sum(), 1)
    # AP = sum over rank of (recall_i - recall_{i-1}) * precision_i
    recall_diff = np.diff(np.concatenate([[0], recall]))
    return float((recall_diff * precision).sum())


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Fraction of top-k highest-scored items that are truly positive.

    WHY it matters for a T&S risk model:
      Operations teams review flagged accounts in ranked order — they don't
      have infinite reviewer capacity. If we send the top-100 flagged and
      only 20 are truly bad, precision@100 = 20% → reviewer burnout.
    """
    y_true = y_true.astype(int)
    top_k_idx = np.argsort(-y_score)[:k]
    return float(y_true[top_k_idx].sum() / k)
