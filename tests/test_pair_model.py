"""Conformal decision, nested leave-one-site-out pair model, pair features and pair evaluation."""

import json

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from reefwatch.change.pair_features import FEATURES, pair_table, usable_photos
from reefwatch.change.pair_model import decisions_at, loso_scores, nested_loso
from reefwatch.decision.conformal import (
    LIKELY_CHANGE,
    NO_CLEAR_CHANGE,
    REVIEW,
    conformal_quantile,
    decide,
    fit_mondrian,
)
from reefwatch.evaluation.pair_eval import (
    evaluate,
    holm,
    min_calibration_pairs,
    summary_lines,
)

CFG = OmegaConf.load("configs/pair_model.yaml")


def test_conformal_quantile():
    s = np.arange(1, 21) / 20  # 0.05 ... 1.0
    # n = 20, alpha 0.2: k = ceil(21 * 0.8) = 17 -> 17th smallest
    assert conformal_quantile(s, 0.2) == pytest.approx(0.85)
    # alpha 0.05 needs k = ceil(21 * 0.95) = 20 -> the maximum
    assert conformal_quantile(s, 0.05) == 1.0
    # too few scores to reach the level: every pair admitted
    assert conformal_quantile(s[:10], 0.05) == np.inf
    assert conformal_quantile(np.array([]), 0.1) == np.inf


def test_min_calibration_pairs():
    assert min_calibration_pairs(0.05) == 19  # ceil(20 * 0.95) = 19 <= 19; n = 18 needs 19
    assert min_calibration_pairs(0.20) == 4
    s = np.arange(1, 20) / 20
    assert np.isfinite(conformal_quantile(s, 0.05))
    assert conformal_quantile(s[:18], 0.05) == np.inf


def test_decide_three_ways():
    q = {"q0": 0.3, "q1": 0.4}  # NO_CHANGE if p <= 0.3; CHANGE if 1 - p <= 0.4, i.e. p >= 0.6
    got = decide(np.array([0.1, 0.45, 0.9]), q).tolist()
    assert got == [NO_CLEAR_CHANGE, REVIEW, LIKELY_CHANGE]
    both = decide(np.array([0.5]), {"q0": 0.6, "q1": 0.6})
    assert both.tolist() == [REVIEW]  # both classes in the set


def test_mondrian_bounds_false_change_rate():
    """Exchangeable scores: the false-change rate on fresh NO_CHANGE pairs stays near alpha0."""
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(300):
        p0 = rng.beta(2, 5, 200)  # NO_CHANGE scores
        p1 = rng.beta(5, 2, 200)
        q = fit_mondrian(np.r_[p0[:100], p1[:100]], np.r_[np.zeros(100), np.ones(100)], 0.05, 0.2)
        rates.append(np.mean(decide(p0[100:], q) == LIKELY_CHANGE))
    assert np.mean(rates) <= 0.05 + 0.01


def _pairs(n_sites=30, seed=0, signal=3.0):
    """One or two pairs per site; abs_z separates CHANGE from NO_CHANGE."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sites):
        for _ in range(1 + s % 2):
            y = int(rng.random() < 0.5)
            row = {f: rng.normal() for f in FEATURES}
            row["abs_z"] = abs(rng.normal(signal * y, 1.0))
            delta = (12 + 5 * rng.random()) * rng.choice([-1, 1]) if y else rng.normal(0, 2)
            model_delta = delta + rng.normal(0, 4)
            row.update({"site": f"S{s}", "y": y, "label": "CHANGE" if y else "NO_CHANGE",
                        "delta_pp": delta, "count_delta_pp": model_delta,
                        "prob_delta_pp": model_delta, "gated_delta_pp": model_delta,
                        "prob_se_delta_pp": 3.0, "scored": True,
                        "gate_ok": s % 10 != 0})  # fmt: skip
            rows.append(row)
    return pd.DataFrame(rows)


def test_held_out_site_never_influences_its_own_score():
    pairs = _pairs()
    out, folds = nested_loso(pairs, FEATURES, "logistic", 0.05, 0.2)
    flipped = pairs.copy()
    m = flipped["site"] == "S3"
    flipped.loc[m, "y"] = 1 - flipped.loc[m, "y"]  # change only site S3's labels
    out2, _ = nested_loso(flipped, FEATURES, "logistic", 0.05, 0.2)
    assert np.allclose(out.loc[m, "p_change"], out2.loc[m, "p_change"])
    assert set(out["decision"]) <= {LIKELY_CHANGE, NO_CLEAR_CHANGE, REVIEW}
    # Informative feature: held-out probabilities separate the classes.
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(pairs["y"], out["p_change"]) > 0.85
    # Recomputing at the same alphas reproduces the decisions.
    assert (decisions_at(out, folds, 0.05, 0.2) == out["decision"].to_numpy()).all()


def test_loso_scores_cover_every_row():
    pairs = _pairs(10)
    p = loso_scores(pairs[FEATURES].to_numpy(), pairs["y"].to_numpy(), pairs["site"].to_numpy(),
                    "boosting", FEATURES, (0, 1))  # fmt: skip
    assert p.shape == (len(pairs),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_boosting_seeds_give_identical_models():
    """Why fit_predict fits the boosted model once instead of once per seed."""
    from reefwatch.change.pair_model import make_model

    rng = np.random.default_rng(0)
    x, xt = rng.normal(size=(95, len(FEATURES))), rng.normal(size=(30, len(FEATURES)))
    x[rng.random(x.shape) < 0.05] = np.nan
    y = (rng.random(95) < 0.5).astype(int)
    ps = [make_model("boosting", FEATURES, s).fit(x, y).predict_proba(xt)[:, 1] for s in range(5)]
    assert all(np.array_equal(p, ps[0]) for p in ps)


def test_holm():
    h = holm({"H1": 0.01, "H2": 0.04, "H3": 0.03, "H4": float("nan")})
    assert h["H1"]["p_holm"] == pytest.approx(0.03) and h["H1"]["supported"]
    assert h["H3"]["p_holm"] == pytest.approx(0.06) and not h["H3"]["supported"]
    assert h["H2"]["p_holm"] == pytest.approx(0.06)  # never below the previous one
    assert "H4" not in h


def test_evaluate_end_to_end(tmp_path):
    pairs = _pairs(40)
    cfg = OmegaConf.merge(CFG, {"bootstrap": 200, "model": {"boosting_seeds": [0]}})
    test_res = tmp_path / "test_results.json"
    test_res.write_text(json.dumps({"differences": {"a - b": {"macro_recall_l2_within_adjusted": {
        "value": 0.2, "ci95": [0.1, 0.3], "share_of_resamples_above_0": 1.0}}}}))  # fmt: skip
    res, ev, curve = evaluate(pairs, cfg, test_res)
    assert res["pairs"]["evaluated"] == len(pairs)
    for m in ("B0", "B1", "B2", "P", "P_boost", "A1", "A2", "A3", "A4"):
        assert set(ev[f"out_{m}"]) <= {LIKELY_CHANGE, NO_CLEAR_CHANGE, REVIEW}
    gate_fail = ~ev["gate_ok"]
    assert (ev.loc[gate_fail, ["out_B1", "out_P", "out_A4"]] == REVIEW).all().all()
    assert res["methods"]["B0"]["coverage"]["value"] == 1.0
    assert res["methods"]["A4"]["coverage"]["value"] == pytest.approx(1 - gate_fail.mean())
    assert res["hypotheses"]["H4"]["p_value"] == 0.0
    assert {"H1", "H2", "H3", "H4"} <= set(res["holm"])
    assert len(curve) == 30 and curve[0]["coverage"] <= curve[-1]["coverage"] + 1e-9
    assert res["coefficients_logistic"] and next(iter(res["coefficients_logistic"])) == "abs_z"
    assert "H1:" in "\n".join(summary_lines(res))
    assert res["conformal"]["folds"] == pairs.loc[pairs["gate_ok"], "site"].nunique()
    json.dumps(res, default=float)
    from reefwatch.evaluation.figures import pair_figures

    assert all(f.stat().st_size > 10_000 for f in pair_figures(res, tmp_path / "fig"))


def test_usable_photos_and_pair_table():
    rng = np.random.default_rng(1)
    rows, quality = [], []
    for visit, _site, cover in ((1, "A", 0.4), (2, "A", 0.2), (3, "B", 0.3), (4, "B", 0.3)):
        for ph in range(12):
            name = f"{visit}_{ph}.jpg"
            quality.append({"Image_name": name, "log_lapvar": 5 + rng.normal(0, 0.1),
                            "clip_frac": 0.9 if (visit, ph) == (1, 0) else 0.01,
                            "cast_lab": 10.0 + visit, "haze_gb": 0.2, "lum_mean": 0.4})  # fmt: skip
            for k in range(10):
                hit = (ph * 10 + k) < cover * 120
                rows.append({"Image_name": name, "SITEVISITID": visit, "expert": True,
                             "l1": "hard_coral" if hit else "sand_rubble",
                             "pred_group": "hard_coral" if hit else "sand_rubble",
                             "p_hard_coral": 0.9 if hit else 0.1, "p_other_algae": 0.05,
                             "entropy": 0.3, "ood_knn": 0.2 + 0.01 * visit})  # fmt: skip
    pred, quality = pd.DataFrame(rows), pd.DataFrame(quality)
    usable, info = usable_photos(quality, 0.25, 0.0)
    assert "1_0.jpg" not in usable and info["unusable_clipped"] == 1
    reg = pd.DataFrame({"kind": ["same_quadrat"] * 2 + ["negative"], "visit_a": [1, 1, 1],
                        "visit_b": [2, 2, 1], "image_a": ["1_1.jpg", "1_2.jpg", "1_1.jpg"],
                        "image_b": ["2_1.jpg", "2_2.jpg", "1_5.jpg"],
                        "inlier_ratio": [0.5, 0.1, 0.05], "n_inliers": [200, 10, 3],
                        "status": ["OK", "FAIL", "FAIL"]})  # fmt: skip
    labels = pd.DataFrame({"site": ["A", "B"], "visit_t0": [1, 3], "visit_t1": [2, 4],
                           "delta_pp": [-20.0, 0.0], "label": ["CHANGE", "NO_CHANGE"]})  # fmt: skip
    gates = OmegaConf.merge(CFG.gates, {"lapvar_quantile": 0.0})
    pairs, info = pair_table(labels, pred, quality, reg, 0.2, set(), gates)
    a = pairs.iloc[0]
    assert a["gated_photos_t0"] == 11 and a["gate_ok"] and a["y"] == 1
    assert a["reg_ok_frac"] == 0.5 and a["inlier_ratio"] == pytest.approx(0.3)
    assert a["d_cast"] == pytest.approx(1.0) and a["ood_knn"] == pytest.approx(0.22)
    assert a["gated_delta_pp"] < -10 and a["abs_z"] > 0
    assert np.isnan(pairs.iloc[1]["reg_ok_frac"])  # no same-quadrat photo pairs: imputed later
    assert set(FEATURES) <= set(pairs.columns)
