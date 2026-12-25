"""Class-conditional (Mondrian) split conformal decision for one pair (guide 6.3).

Intuition: on calibration pairs that are truly NO_CHANGE, look at how high the pair model's
change probability p gets. Alerting only when p is above (almost) all of them keeps false alerts
on future NO_CHANGE pairs at about alpha0. The mirror image on CHANGE pairs keeps misses at about
alpha1. Where the two rules disagree, or both stay silent, the answer is REVIEW.

Scores: s(x, NO_CHANGE) = p and s(x, CHANGE) = 1 - p. For class y with n_y calibration pairs the
threshold is the quantile of that class's scores at level ceil((n_y + 1)(1 - alpha_y)) / n_y
(capped at 1, method "higher": an actual score, never an interpolation). A class is in the
prediction set if its score is at or below its threshold.

- set {CHANGE}    -> LIKELY_CHANGE
- set {NO_CHANGE} -> NO_CLEAR_CHANGE
- empty or both   -> REVIEW

The bound: LIKELY_CHANGE needs NO_CHANGE outside the set, which happens for a truly unchanged
pair with probability at most alpha0 when calibration and test pairs are exchangeable. Here the
calibration scores are out-of-fold scores from other sites (cross-conformal), so the bound is
approximate; the held-out false-change rate is what gets reported.
"""

from __future__ import annotations

import math

import numpy as np

LIKELY_CHANGE, NO_CLEAR_CHANGE, REVIEW = "LIKELY_CHANGE", "NO_CLEAR_CHANGE", "REVIEW"


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Threshold at level ceil((n + 1)(1 - alpha)) / n; +inf when n is too small to reach it
    (then every pair of that class is admitted: the honest consequence of too few pairs)."""
    s = np.asarray(scores, dtype=float)
    n = len(s)
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return float(np.sort(s)[k - 1])


def fit_mondrian(p_cal: np.ndarray, y_cal: np.ndarray, alpha0: float, alpha1: float) -> dict:
    """Thresholds q0 (on p, from NO_CHANGE pairs) and q1 (on 1 - p, from CHANGE pairs)."""
    p, y = np.asarray(p_cal, float), np.asarray(y_cal, int)
    return {"q0": conformal_quantile(p[y == 0], alpha0),
            "q1": conformal_quantile(1 - p[y == 1], alpha1),
            "n0": int((y == 0).sum()), "n1": int((y == 1).sum())}  # fmt: skip


def decide(p: np.ndarray, q: dict) -> np.ndarray:
    """LIKELY_CHANGE / NO_CLEAR_CHANGE / REVIEW for each change probability in ``p``."""
    p = np.asarray(p, float)
    no_change_in = p <= q["q0"]
    change_in = (1 - p) <= q["q1"]
    return np.where(change_in & ~no_change_in, LIKELY_CHANGE,
                    np.where(no_change_in & ~change_in, NO_CLEAR_CHANGE, REVIEW))  # fmt: skip
