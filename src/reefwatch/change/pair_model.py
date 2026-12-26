"""Pair-level model and its conformal thresholds, cross-fitted by site (test plan).

There are too few stable pairs (46) for separate calibration and test sets, so every pair is
scored by nested leave-one-site-out cross-fitting:

    for each site s:
        train = pairs of all other sites
        p_cal = out-of-fold change probabilities for train (leave-one-site-out inside train)
        q     = Mondrian conformal thresholds from p_cal (reefwatch.decision.conformal)
        model = pair model fitted on all of train
        score the pairs of site s with model, decide with q

So a pair's probability, its thresholds and the model behind them never saw its site.

Models (fixed, no tuning): logistic regression on standardised features (L2, C = 1.0, median
imputation) and, for comparison, a shallow gradient-boosted model (depth 3, increasing in abs_z
and abs_delta). The test plan averages the boosted model over 5 seeds; with these settings it
is deterministic, so the seeds give identical models and one fit is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from reefwatch.decision.conformal import decide, fit_mondrian


def make_model(kind: str, features: list[str], seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=2000))  # fmt: skip
    if kind == "boosting":
        mono = [1 if f in ("abs_z", "abs_delta") else 0 for f in features]
        return HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.1,
                                              min_samples_leaf=10, monotonic_cst=mono,
                                              random_state=seed)  # fmt: skip
    raise ValueError(f"unknown pair model {kind!r}")


def fit_model(kind: str, x_tr: np.ndarray, y_tr: np.ndarray, features: list[str], seeds=(0,)):
    """A function giving the change probability of new rows, from a model fitted on (x_tr,
    y_tr). A training set with one class only gives that class's share (no model can be
    fitted)."""
    if len(np.unique(y_tr)) < 2:
        share = float(np.mean(y_tr)) if len(y_tr) else 0.5
        return lambda x: np.full(len(x), share)
    if kind == "boosting":
        # Without early stopping or feature subsampling (the settings here) the boosted model
        # uses no randomness, so every seed gives the same model and their average is one fit.
        # tests/test_pair_model.py checks this stays true.
        seeds = tuple(seeds)[:1]
    models = [make_model(kind, features, s).fit(x_tr, y_tr) for s in seeds]
    return lambda x: np.mean([m.predict_proba(x)[:, 1] for m in models], axis=0)


def fit_predict(kind: str, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray,
                features: list[str], seeds=(0,)) -> np.ndarray:  # fmt: skip
    """Change probability for ``x_te`` from a model fitted on (x_tr, y_tr)."""
    return fit_model(kind, x_tr, y_tr, features, seeds)(x_te)


def loso_scores(x: np.ndarray, y: np.ndarray, sites: np.ndarray, kind: str,
                features: list[str], seeds=(0,)) -> np.ndarray:  # fmt: skip
    """Out-of-fold change probability of every row, leaving one site out at a time."""
    p = np.empty(len(y))
    for s in np.unique(sites):
        te = sites == s
        p[te] = fit_predict(kind, x[~te], y[~te], x[te], features, seeds)
    return p


def _one_site(x, y, sites, s, kind, features, seeds, alpha0, alpha1, x_extra=None):
    te = sites == s
    p_cal = loso_scores(x[~te], y[~te], sites[~te], kind, features, seeds)
    q = fit_mondrian(p_cal, y[~te], alpha0, alpha1)
    model = fit_model(kind, x[~te], y[~te], features, seeds)
    p_te = model(x[te]) if te.any() else np.empty(0)
    p_extra = np.empty(0) if x_extra is None or not len(x_extra) else model(x_extra)
    return s, p_te, {"p_cal": p_cal, "y_cal": y[~te], "q": q}, p_extra


def nested_loso(pairs: pd.DataFrame, features: list[str], kind: str = "logistic",
                alpha0: float = 0.05, alpha1: float = 0.20, seeds=(0,),
                site_col: str = "site", n_jobs: int = 1,
                extra: pd.DataFrame | None = None) -> tuple:  # fmt: skip
    """Held-out change probability and conformal decision for every row of ``pairs``.

    ``pairs`` holds only the pairs that get a model decision (labelled, gate passed), with
    ``y`` (1 = CHANGE). Returns (pairs with p_change and decision; per-site calibration scores
    so the decision can be recomputed at other alphas for the risk-coverage curve). Held-out
    sites are independent, so ``n_jobs`` > 1 runs them in parallel with identical results.

    ``extra`` (optional, same feature columns and ``site_col``, no label needed): further rows
    scored by the model and thresholds of their own site's fold, which were fitted on ``pairs``
    only, so an extra row never influences any fit. Used by the stress test, where the extra
    rows are degraded copies of the real pairs. With ``extra`` a third value is returned: the
    extra rows with p_change and decision. A site that has extra rows but no row in ``pairs``
    gets a fold fitted on all of ``pairs``.
    """
    from joblib import Parallel, delayed

    x = pairs[features].to_numpy(dtype=float)
    y = pairs["y"].to_numpy(dtype=int)
    sites = pairs[site_col].to_numpy()
    p = np.empty(len(y))
    decision = np.empty(len(y), dtype=object)
    folds = {}
    all_sites = np.unique(sites)
    if extra is not None:
        xe = extra[features].to_numpy(dtype=float)
        se = extra[site_col].to_numpy()
        all_sites = np.unique(np.concatenate([sites, se]).astype(object))
    runs = Parallel(n_jobs=n_jobs)(
        delayed(_one_site)(
            x,
            y,
            sites,
            s,
            kind,
            features,
            seeds,
            alpha0,
            alpha1,
            None if extra is None else xe[se == s],
        )  # fmt: skip
        for s in all_sites
    )
    pe = np.full(0 if extra is None else len(extra), np.nan)
    de = np.empty(len(pe), dtype=object)
    for s, p_te, fold, p_ex in runs:
        te = sites == s
        if te.any():
            p[te] = p_te
            decision[te] = decide(p_te, fold["q"])
            folds[s] = fold
        if extra is not None and len(p_ex):
            m = se == s
            pe[m] = p_ex
            de[m] = decide(p_ex, fold["q"])
    out = pairs.copy()
    out["p_change"] = p
    out["decision"] = decision
    if extra is None:
        return out, folds
    ex = extra.copy()
    ex["p_change"] = pe
    ex["decision"] = de
    return out, folds, ex


def decisions_at(scored: pd.DataFrame, folds: dict, alpha0: float, alpha1: float,
                 site_col: str = "site") -> np.ndarray:  # fmt: skip
    """Decisions of the held-out pairs with thresholds recomputed at other alphas."""
    out = np.empty(len(scored), dtype=object)
    sites = scored[site_col].to_numpy()
    for s, f in folds.items():
        m = sites == s
        out[m] = decide(scored["p_change"].to_numpy()[m],
                        fit_mondrian(f["p_cal"], f["y_cal"], alpha0, alpha1))  # fmt: skip
    return out
