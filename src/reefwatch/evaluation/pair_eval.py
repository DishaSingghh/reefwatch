"""Final evaluation on the real NOAA site pairs: ReefWatch against the baselines (test plan).

Methods (each pair ends as LIKELY_CHANGE, NO_CLEAR_CHANGE or REVIEW):

| ID | Method |
|---|---|
| B0 | plain subtraction of counted cover, abs(change) >= 10 pp |
| B1 | hard gates, then B0 |
| B2 | abs(change) >= 10 pp and p < 0.05, averaged cover, cluster-robust SE |
| P | hard gates, logistic pair model, Mondrian conformal (alpha0 0.05, alpha1 0.20) |
| P_boost | P with gradient boosting (comparison) |
| A1, A2, A3 | P without quality / registration / model-uncertainty features |
| A4 | P's probabilities with a plain 0.5 threshold (no REVIEW besides the gates) |

All methods are scored on the same pairs: CHANGE and NO_CHANGE pairs whose visits have enough
scored photos and expert points before gating (as in ``reefwatch.change.cover``). Pairs that
fail the hard gates are REVIEW for B1, P and the A-variants. A change call counts as caught
only if it points the way the experts' change does.

Hypotheses (Holm-corrected together, family-wise alpha 0.05):

- H1: on the stable pairs P accepts, B0 raises more false alarms than P. Exact one-sided
  McNemar test on those pairs.
- H2: on the changed pairs P accepts, P's recall is not more than 10 pp below B0's. One-sided
  bootstrap p = share of site resamples where the difference is at or below -10 pp.
- H3: at P's coverage, P's error among its accepted pairs is below A4's error among the same
  number of its most confident pairs (largest abs(p - 0.5)). Bootstrap p = share of resamples
  where P's error is not lower.
- H4: ConvNeXt-T beats the probe on the test split (from ``test_results.json``): bootstrap p =
  share of image resamples where the difference is not above 0.

Every rate has a 95% interval from 2,000 site resamples (seed 0).

Run:  python -m reefwatch.evaluation.pair_eval --root /content/drive/MyDrive/reefwatch
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from reefwatch.change.pair_features import FEATURES, GROUPS, pair_table
from reefwatch.change.pair_model import decisions_at, nested_loso
from reefwatch.decision.baselines import significance, subtract
from reefwatch.decision.conformal import LIKELY_CHANGE, NO_CLEAR_CHANGE, REVIEW
from reefwatch.evaluation.versions import overlap_name, version_of, versioned

log = logging.getLogger(__name__)
TO_OUTPUT = {"CHANGE": LIKELY_CHANGE, "NO_CHANGE": NO_CLEAR_CHANGE, "": REVIEW}
METHOD_DELTA = {"B0": "count_delta_pp", "B1": "count_delta_pp", "B2": "prob_delta_pp",
                "P": "gated_delta_pp", "P_boost": "gated_delta_pp", "A1": "gated_delta_pp",
                "A2": "gated_delta_pp", "A3": "gated_delta_pp", "A4": "gated_delta_pp"}  # fmt: skip


def run_methods(pairs: pd.DataFrame, cfg) -> tuple[pd.DataFrame, dict]:
    """Decision columns ``out_<method>`` for every evaluated pair, and P's calibration folds."""
    ev = pairs[pairs["scored"] & pairs["label"].isin(["CHANGE", "NO_CHANGE"])].copy()
    ev["out_B0"] = [TO_OUTPUT[c] for c in subtract(ev["count_delta_pp"], cfg.naive_threshold_pp)]
    ev["out_B1"] = np.where(ev["gate_ok"], ev["out_B0"], REVIEW)
    b2 = significance(ev["prob_delta_pp"], ev["prob_se_delta_pp"], cfg.change_min_pp, cfg.alpha)
    ev["out_B2"] = [TO_OUTPUT[c] for c in b2]
    a0, a1 = float(cfg.conformal.alpha0), float(cfg.conformal.alpha1)
    gated = ev[ev["gate_ok"]]
    variants = {"P": (FEATURES, cfg.model.kind, (0,)),
                "P_boost": (FEATURES, cfg.model.comparison, tuple(cfg.model.boosting_seeds)),
                "A1": ([f for f in FEATURES if f not in GROUPS["quality"]], cfg.model.kind, (0,)),
                "A2": ([f for f in FEATURES if f not in GROUPS["registration"]], cfg.model.kind,
                       (0,)),
                "A3": ([f for f in FEATURES if f not in GROUPS["uncertainty"]], cfg.model.kind,
                       (0,))}  # fmt: skip
    folds_p = {}
    for name, (feats, kind, seeds) in variants.items():
        ev[f"out_{name}"] = REVIEW
        ev[f"p_{name}"] = np.nan
        if len(gated):
            scored, folds = nested_loso(
                gated, feats, kind, a0, a1, seeds, n_jobs=int(cfg.get("n_jobs", 1))
            )
            ev.loc[scored.index, f"out_{name}"] = scored["decision"]
            ev.loc[scored.index, f"p_{name}"] = scored["p_change"]
            if name == "P":
                folds_p = folds
    ev["out_A4"] = np.where(ev["gate_ok"], np.where(ev["p_P"] >= 0.5, LIKELY_CHANGE,
                                                    NO_CLEAR_CHANGE), REVIEW)  # fmt: skip
    return ev, folds_p


def outcomes(ev: pd.DataFrame, method: str) -> pd.DataFrame:
    """Per pair: is_stable, is_change, accepted, false_alarm, caught, wrong_way, missed."""
    out = ev[f"out_{method}"].to_numpy()
    st, ch = (ev["label"] == "NO_CHANGE").to_numpy(), (ev["label"] == "CHANGE").to_numpy()
    same = np.sign(ev[METHOD_DELTA[method]].to_numpy()) == np.sign(ev["delta_pp"].to_numpy())
    alert = out == LIKELY_CHANGE
    return pd.DataFrame({
        "is_stable": st, "is_change": ch, "accepted": out != REVIEW,
        "false_alarm": st & alert, "stable_correct": st & (out == NO_CLEAR_CHANGE),
        "caught": ch & alert & same, "wrong_way": ch & alert & ~same,
        "missed": ch & (out == NO_CLEAR_CHANGE),
        "error": (st & alert) | (ch & (out == NO_CLEAR_CHANGE)) | (ch & alert & ~same),
    }, index=ev.index)  # fmt: skip


def rates(o: pd.DataFrame, idx: np.ndarray | None = None) -> dict:
    """Rates from outcome rows (``idx``: rows of one resample, repeats allowed)."""
    v = o.to_numpy(dtype=float) if idx is None else o.to_numpy(dtype=float)[idx]
    col = {c: v[:, i] for i, c in enumerate(o.columns)}
    s = {c: x.sum() for c, x in col.items()}
    acc = col["accepted"]
    div = lambda a, b: float(a / b) if b else float("nan")  # noqa: E731
    return {"false_change_rate": div(s["false_alarm"], s["is_stable"]),
            "false_change_rate_accepted": div(s["false_alarm"], (col["is_stable"] * acc).sum()),
            "recall": div(s["caught"], s["is_change"]),
            "recall_accepted": div(s["caught"], (col["is_change"] * acc).sum()),
            "coverage": div(s["accepted"], len(v)),
            "error_accepted": div((col["error"] * acc).sum(), s["accepted"])}  # fmt: skip


def site_resamples(sites: np.ndarray, n: int, seed: int) -> list[np.ndarray]:
    """Row indices of ``n`` bootstrap resamples of sites (rows of a drawn site all come along)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(sites)
    rows = {s: np.flatnonzero(sites == s) for s in uniq}
    return [np.concatenate([rows[s] for s in rng.choice(uniq, len(uniq))]) for _ in range(n)]


def ci(values: list[float]) -> list[float]:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) else [np.nan, np.nan]


def method_table(ev: pd.DataFrame, methods: list[str], resamples: list[np.ndarray]) -> dict:
    res = {}
    for m in methods:
        o = outcomes(ev, m)
        point = rates(o)
        draws = [rates(o, idx) for idx in resamples]
        counts = {k: int(o[k].sum()) for k in o.columns}
        res[m] = {k: {"value": v, "ci95": ci([d[k] for d in draws])} for k, v in point.items()}
        res[m]["counts"] = counts
    return res


def h1(ev: pd.DataFrame) -> dict:
    """B0 against P on the stable pairs P accepts: exact one-sided McNemar."""
    from scipy.stats import binomtest

    p_o, b_o = outcomes(ev, "P"), outcomes(ev, "B0")
    s = p_o["is_stable"] & p_o["accepted"]
    only_b0 = int((b_o["false_alarm"] & ~p_o["false_alarm"] & s).sum())
    only_p = int((p_o["false_alarm"] & ~b_o["false_alarm"] & s).sum())
    n = only_b0 + only_p
    pval = binomtest(only_b0, n, 0.5, alternative="greater").pvalue if n else 1.0
    return {"stable_pairs_accepted_by_P": int(s.sum()),
            "false_alarms_B0": int((b_o["false_alarm"] & s).sum()),
            "false_alarms_P": int((p_o["false_alarm"] & s).sum()),
            "only_B0": only_b0, "only_P": only_p, "p_value": float(pval)}  # fmt: skip


def h2(ev: pd.DataFrame, resamples: list[np.ndarray], margin_pp: float) -> dict:
    """P's recall minus B0's on the changed pairs P accepts; non-inferiority at -margin."""
    p_o, b_o = outcomes(ev, "P"), outcomes(ev, "B0")
    c = (p_o["is_change"] & p_o["accepted"]).to_numpy()
    cp, cb = p_o["caught"].to_numpy(), b_o["caught"].to_numpy()

    def diff(idx):
        m = c[idx]
        return (cp[idx][m].mean() - cb[idx][m].mean()) if m.any() else np.nan

    point = diff(np.arange(len(ev)))
    draws = np.array([diff(i) for i in resamples])
    ok = draws[~np.isnan(draws)]
    pval = float(np.mean(ok <= -margin_pp / 100)) if len(ok) else 1.0
    return {"changed_pairs_accepted_by_P": int(c.sum()), "recall_difference": float(point),
            "ci95": ci(list(draws)), "margin": -margin_pp / 100, "p_value": pval}  # fmt: skip


def h3(ev: pd.DataFrame, resamples: list[np.ndarray]) -> dict:
    """P's error among accepted pairs against A4's among as many of its most confident pairs."""
    p_o, a4 = outcomes(ev, "P"), outcomes(ev, "A4")
    acc, err_p, err_a4 = (p_o["accepted"].to_numpy(), p_o["error"].to_numpy(),
                          a4["error"].to_numpy())  # fmt: skip
    conf = np.abs(ev["p_P"].to_numpy() - 0.5)
    conf = np.where(np.isnan(conf), -1.0, conf)  # gated-out pairs are never "most confident"

    def errors(idx):
        k = int(acc[idx].sum())
        if k == 0:
            return np.nan, np.nan
        top = idx[np.argsort(-conf[idx], kind="stable")[:k]]
        return err_p[idx][acc[idx]].mean(), err_a4[top].mean()

    point = errors(np.arange(len(ev)))
    draws = np.array([errors(i) for i in resamples])
    d = draws[:, 0] - draws[:, 1]
    d = d[~np.isnan(d)]
    return {"coverage_P": float(acc.mean()), "error_P": float(point[0]),
            "error_A4_same_coverage": float(point[1]), "ci95_difference": ci(list(d)),
            "p_value": float(np.mean(d >= 0)) if len(d) else 1.0}  # fmt: skip


def h4(test_results: Path) -> dict:
    if not test_results.exists():
        return {"p_value": float("nan"), "note": "test_results.json not found"}
    res = json.loads(test_results.read_text())
    key = next(iter(res["differences"]))
    d = res["differences"][key]["macro_recall_l2_within_adjusted"]
    return {"comparison": key, "difference": d["value"], "ci95": d["ci95"],
            "p_value": float(1 - d["share_of_resamples_above_0"])}  # fmt: skip


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict:
    """Holm step-down: adjusted p-values and which hypotheses are supported."""
    items = sorted(((p, k) for k, p in pvals.items() if not np.isnan(p)))
    m, out, running = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = {"p": p, "p_holm": running, "supported": running < alpha}
    return out


def risk_coverage(ev: pd.DataFrame, folds: dict, alphas: np.ndarray, alpha1: float) -> list:
    """P's coverage and error among accepted pairs as alpha0 is swept (figure only)."""
    gated = ev[ev["gate_ok"]].assign(p_change=lambda d: d["p_P"])
    rows = []
    for a in alphas:
        tmp = ev.copy()
        tmp["out_P"] = REVIEW
        if len(gated):
            tmp.loc[gated.index, "out_P"] = decisions_at(gated, folds, float(a), alpha1)
        r = rates(outcomes(tmp, "P"))
        rows.append({"alpha0": float(a), "coverage": r["coverage"],
                     "error_accepted": r["error_accepted"],
                     "false_change_rate": r["false_change_rate"]})  # fmt: skip
    return rows


def coefficients(ev: pd.DataFrame) -> dict:
    """Standardised logistic coefficients on all gated pairs (descriptive, for explanation)."""
    from reefwatch.change.pair_model import make_model

    g = ev[ev["gate_ok"]]
    if g["y"].nunique() < 2:
        return {}
    model = make_model("logistic", FEATURES).fit(g[FEATURES].to_numpy(float), g["y"])
    coef = model[-1].coef_[0]
    return dict(sorted(zip(FEATURES, map(float, coef), strict=True), key=lambda kv: -abs(kv[1])))


def evaluate(pairs: pd.DataFrame, cfg, test_results: Path) -> tuple[dict, pd.DataFrame, list]:
    ev, folds = run_methods(pairs, cfg)
    resamples = site_resamples(ev["site"].to_numpy(), int(cfg.bootstrap), int(cfg.seed))
    methods = ["B0", "B1", "B2", "P", "P_boost", "A1", "A2", "A3", "A4"]
    counts = {
        "evaluated": int(len(ev)),
        "stable": int((ev["label"] == "NO_CHANGE").sum()),
        "changed": int((ev["label"] == "CHANGE").sum()),
        "gate_failed": int((~ev["gate_ok"]).sum()),
        "sites": int(ev["site"].nunique()),
    }
    res = {"pairs": counts, "methods": method_table(ev, methods, resamples)}
    hyp = {"H1": h1(ev), "H2": h2(ev, resamples, float(cfg.noninferiority_pp)),
           "H3": h3(ev, resamples), "H4": h4(test_results)}  # fmt: skip
    res["hypotheses"] = hyp
    res["holm"] = holm({k: v["p_value"] for k, v in hyp.items()})
    start, stop, step = (float(v) for v in cfg.risk_coverage_alpha0)
    curve = risk_coverage(ev, folds, np.arange(start, stop + step / 2, step),
                          float(cfg.conformal.alpha1))  # fmt: skip
    res["risk_coverage"] = curve
    res["coefficients_logistic"] = coefficients(ev)
    res["conformal"] = conformal_info(folds, float(cfg.conformal.alpha0),
                                      float(cfg.conformal.alpha1))  # fmt: skip
    return res, ev, curve


def min_calibration_pairs(alpha: float) -> int:
    """Smallest n for which the conformal quantile is finite: ceil((n + 1)(1 - alpha)) <= n."""
    n = 1
    while np.ceil((n + 1) * (1 - alpha) - 1e-9) > n:
        n += 1
    return n


def conformal_info(folds: dict, alpha0: float, alpha1: float) -> dict:
    """How many calibration pairs P's folds had, and how often each call was possible at all
    (with too few pairs of a class the threshold is infinite and that call never happens)."""
    if not folds:
        return {}
    n0 = np.array([f["q"]["n0"] for f in folds.values()])
    n1 = np.array([f["q"]["n1"] for f in folds.values()])
    return {"folds": len(folds), "stable_cal_pairs": [int(n0.min()), int(n0.max())],
            "changed_cal_pairs": [int(n1.min()), int(n1.max())],
            "min_stable_for_change_call": min_calibration_pairs(alpha0),
            "min_changed_for_no_change_call": min_calibration_pairs(alpha1),
            "folds_change_call_possible": float(np.mean([np.isfinite(f["q"]["q0"])
                                                         for f in folds.values()])),
            "folds_no_change_call_possible": float(np.mean([np.isfinite(f["q"]["q1"])
                                                            for f in folds.values()]))}  # fmt: skip


def summary_lines(res: dict) -> list[str]:
    p = res["pairs"]
    lines = [f"pairs: {p['evaluated']} evaluated ({p['changed']} changed, {p['stable']} stable, "
             f"{p['sites']} sites); {p['gate_failed']} fail the hard gates"]  # fmt: skip
    for m, r in res["methods"].items():
        f, rc, cv = r["false_change_rate"], r["recall"], r["coverage"]
        lines.append(f"  {m:8s} false alarms {_pct(f)}  changes caught {_pct(rc)}"
                     f"  answered {100 * cv['value']:5.1f}%")  # fmt: skip
    c = res.get("conformal")
    if c:
        lines.append(f"  P calibration per fold: {c['stable_cal_pairs'][0]}-"
                     f"{c['stable_cal_pairs'][1]} stable (a change call needs "
                     f"{c['min_stable_for_change_call']}), {c['changed_cal_pairs'][0]}-"
                     f"{c['changed_cal_pairs'][1]} changed; change call possible in "
                     f"{100 * c['folds_change_call_possible']:.0f}% of folds")  # fmt: skip
    for k, v in res["holm"].items():
        lines.append(f"  {k}: p = {v['p']:.4f}, Holm {v['p_holm']:.4f} -> "
                     f"{'supported' if v['supported'] else 'not supported'}")  # fmt: skip
    return lines


def _pct(d: dict) -> str:
    return f"{100 * d['value']:5.1f}% [{100 * d['ci95'][0]:.0f}-{100 * d['ci95'][1]:.0f}]"


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/pair_model.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--change-config", default="configs/change.yaml")
    parser.add_argument("--results-config", default="configs/results.yaml")
    parser.add_argument("--comparability-config", default="configs/comparability.yaml")
    parser.add_argument("--root", default=None, help="data root, e.g. a Google Drive folder")
    args = parser.parse_args(argv)

    cfg = OmegaConf.load(args.config)
    dcfg, ccfg = OmegaConf.load(args.data_config), OmegaConf.load(args.change_config)
    rcfg, kcfg = OmegaConf.load(args.results_config), OmegaConf.load(args.comparability_config)
    root = Path(args.root or dcfg.paths.root)
    interim = root / dcfg.paths.interim
    pred_dir = root / rcfg.noaa.predictions
    pred = pd.read_parquet(pred_dir / f"{Path(rcfg.runs.main).name}.parquet")
    version = version_of(rcfg)
    ov = pd.read_csv(pred_dir / overlap_name(version))
    seen = set(ov.loc[ov["seen"].astype(bool), "Image_name"])
    quality = pd.read_parquet(interim / kcfg.noaa.quality_file)
    reg = pd.read_parquet(interim / kcfg.noaa.registration_file)
    threshold = json.loads((interim / kcfg.noaa.summary_file).read_text())["inlier_ratio_threshold"]
    labels = pd.read_parquet(interim / ccfg.labels_file)
    pairs, gate_info = pair_table(labels, pred, quality, reg, threshold, seen, cfg.gates)

    test_out = root / versioned(rcfg.test.out, version)
    res, ev, curve = evaluate(pairs, cfg, test_out / "test_results.json")
    res["gates"] = gate_info
    out = root / versioned(cfg.out, version)
    out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out / "pairs.csv", index=False)
    (out / "pair_results.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(summary_lines(res)))
    from reefwatch.evaluation.figures import pair_figures

    for f in pair_figures(res, out / "figures"):
        log.info("figure: %s", f)
    log.info("wrote %s", out / "pair_results.json")


if __name__ == "__main__":
    main()
