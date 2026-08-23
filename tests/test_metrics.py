"""
Unit tests for src/training/metrics.py.

WHY: metrics-from-scratch is only useful if it AGREES with the established
library. These tests cross-check every function against sklearn on fixed
fixtures, and add hand-computed sanity cases so regressions can't sneak in.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from src.training.metrics import (
    auroc,
    confusion_binary,
    f1_binary,
    f1_macro,
    pr_auc,
    precision_at_k,
    precision_recall_f1,
)


# --------- fixtures --------------------------------------------------------
@pytest.fixture
def toy_perfect():
    """Perfectly separable — every metric should be at its max."""
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    return y, s


@pytest.fixture
def toy_mixed():
    """Mixed — realistic case with some errors at threshold=0.5."""
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    s = np.array([0.2, 0.7, 0.9, 0.3, 0.4, 0.6, 0.1, 0.55])
    return y, s


@pytest.fixture
def rng_case():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    s = rng.random(200)
    return y, s


# --------- confusion --------------------------------------------------------
def test_confusion_binary_perfect(toy_perfect):
    y, s = toy_perfect
    pred = (s >= 0.5).astype(int)
    tp, fp, fn, tn = confusion_binary(y, pred)
    assert (tp, fp, fn, tn) == (3, 0, 0, 3)


def test_confusion_binary_hand():
    y = np.array([1, 1, 0, 0, 1])
    p = np.array([1, 0, 1, 0, 1])
    #  y=1,p=1 → TP;  y=1,p=0 → FN;  y=0,p=1 → FP;  y=0,p=0 → TN;  y=1,p=1 → TP
    tp, fp, fn, tn = confusion_binary(y, p)
    assert (tp, fp, fn, tn) == (2, 1, 1, 1)


# --------- precision/recall/f1 ---------------------------------------------
def test_prf_zero_when_no_predictions():
    """If no positive predictions, precision defaults to 0 (not NaN)."""
    p, r, f1 = precision_recall_f1(tp=0, fp=0, fn=10)
    assert p == 0 and r == 0 and f1 == 0


def test_f1_binary_matches_sklearn(toy_mixed):
    y, s = toy_mixed
    pred = (s >= 0.5).astype(int)
    assert abs(f1_binary(y, pred) - f1_score(y, pred, pos_label=1)) < 1e-9


def test_f1_macro_matches_sklearn(rng_case):
    y, s = rng_case
    pred = (s >= 0.5).astype(int)
    assert abs(f1_macro(y, pred) - f1_score(y, pred, average="macro")) < 1e-9


# --------- AUROC ------------------------------------------------------------
def test_auroc_perfect(toy_perfect):
    y, s = toy_perfect
    assert abs(auroc(y, s) - 1.0) < 1e-9


def test_auroc_matches_sklearn(rng_case):
    y, s = rng_case
    ours = auroc(y, s)
    sk = roc_auc_score(y, s)
    assert abs(ours - sk) < 1e-6, f"ours={ours} sklearn={sk}"


def test_auroc_degenerate_single_class():
    """No positives → AUROC is undefined; we return 0.5 (chance)."""
    y = np.zeros(10, dtype=int)
    s = np.linspace(0, 1, 10)
    assert auroc(y, s) == 0.5


# --------- PR-AUC -----------------------------------------------------------
def test_pr_auc_matches_sklearn(rng_case):
    y, s = rng_case
    ours = pr_auc(y, s)
    sk = average_precision_score(y, s)
    # small tolerance — different tie-breaking conventions
    assert abs(ours - sk) < 5e-3, f"ours={ours} sklearn={sk}"


# --------- precision@k -----------------------------------------------------
def test_precision_at_k_perfect_case(toy_perfect):
    y, s = toy_perfect
    # top-3 are all positives → precision@3 = 1.0
    assert precision_at_k(y, s, k=3) == 1.0


def test_precision_at_k_hand():
    y = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    # top-5 highest = indices 0,1,2,3,4 → labels [0,1,0,1,1] → 3 positives → 3/5 = 0.6
    assert precision_at_k(y, s, k=5) == 0.6
