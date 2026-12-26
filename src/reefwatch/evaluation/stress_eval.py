"""Synthetic stress test results: every method on the real NOAA pairs with the later visit
degraded (test plan, *Synthetic stress test*). Synthetic: reported apart from the real results.

Inputs: the final evaluation's inputs (as in ``reefwatch.evaluation.pair_eval``), its pair list
(``pairs.csv``) and the outputs of ``reefwatch.perturb.noaa_stress`` (rendered quality and
registration, scored patches).

Every degraded copy of a visit becomes a visit of its own (id ``<visit>|<condition>``, photos
``<photo>|<condition>``), so the pair table is built by exactly the code of the final evaluation:

- **real** rows: (earlier visit as stored, later visit degraded), with the experts' label;
- **null** rows: (later visit rendered without degradation, the same visit degraded); the true
  change is zero, so every change call is false. Only the cover-based methods are run on them:
  P's registration and change-size features are meaningless for a photo paired with itself.

Methods: B0, B1, B2 as before. P, A1 (no quality features) and A4 (P with a 0.5 threshold) use,
for each held-out site, the pair model and conformal thresholds fitted exactly as in the final
evaluation on the other sites' real, undegraded pairs (``nested_loso(..., extra=...)``): the
pair model never sees a degraded pair. The hard gates keep the final evaluation's thresholds.

Results per condition (family x level) and method, 95% intervals from 2,000 site resamples (the
same resamples as the final evaluation):

- false-change rate on the stable pairs (LIKELY_CHANGE / stable pairs; REVIEW is not an alarm);
- changes caught on the changed pairs (LIKELY_CHANGE pointing the experts' way), wrong-way calls;
- coverage (share answered);
- null pairs: false-change rate and the size of the fake cover change.

Hypotheses (own Holm correction, family-wise alpha 0.05), pooled over all degraded conditions:

- S1: P raises fewer false alarms on stable pairs than B0 (the synthetic part of H1).
- S2: P raises fewer false alarms on stable pairs than B2 (added after version 1, where B2 was
  the best method on clean pairs).

Recall and coverage are reported next to both: abstaining always lowers false alarms.

Checks printed first: the level-0 render must reproduce the stored cover of every degraded visit
within ``level0_max_cover_diff_pp``; P's probabilities on the clean pairs must equal the final
evaluation's.

Run:  python -m reefwatch.evaluation.stress_eval --root /content/drive/MyDrive/reefwatch
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from reefwatch.change.pair_features import FEATURES, GROUPS, pair_table, usable_photos
from reefwatch.change.pair_model import nested_loso
from reefwatch.decision.baselines import significance, subtract
from reefwatch.decision.conformal import LIKELY_CHANGE, NO_CLEAR_CHANGE, REVIEW
from reefwatch.evaluation.pair_eval import TO_OUTPUT, ci, holm, outcomes

log = logging.getLogger(__name__)
LEVEL0 = "L0"
SEP = "|"
REALISM = ["d_cast", "d_haze", "d_lapvar", "d_lum", "max_clip"]
STATS = ["is_stable", "false_alarm", "is_change", "caught", "wrong_way", "accepted", "n"]


def tag(values, cond: str) -> list[str]:
    return [f"{v}{SEP}{cond}" for v in values]


def stress_frames(pred_s: pd.DataFrame, quality_s: pd.DataFrame, reg_s: pd.DataFrame) -> tuple:
    """Degraded predictions, quality and registration with every copy as its own visit."""
    p = pred_s.copy()
    p["Image_name"] = [f"{n}{SEP}{c}" for n, c in zip(p["Image_name"], p["condition"],
                                                       strict=True)]  # fmt: skip
    p["SITEVISITID"] = [f"{v}{SEP}{c}" for v, c in zip(p["SITEVISITID"].astype(str),
                                                        p["condition"], strict=True)]  # fmt: skip
    q = quality_s.copy()
    q["Image_name"] = [f"{n}{SEP}{c}" for n, c in zip(q["Image_name"], q["condition"],
                                                       strict=True)]  # fmt: skip
    r = reg_s.copy()
    if len(r):
        r["image_b"] = [f"{n}{SEP}{c}" for n, c in zip(r["image_b"], r["condition"], strict=True)]
        r["visit_b"] = [f"{v}{SEP}{c}" for v, c in zip(r["visit_b"].astype(str), r["condition"],
                                                       strict=True)]  # fmt: skip
        r["visit_a"] = r["visit_a"].astype(str)
    return p, q, r


def parse_condition(cond: str) -> tuple[str, int]:
    if cond == LEVEL0:
        return "none", 0
    fam, level = cond.split("@")
    return fam, int(level)


def stress_labels(ev: pd.DataFrame, conds: list[str]) -> pd.DataFrame:
    """Pair rows to build: real (earlier visit, degraded later visit) for every condition and
    null (later visit at level 0, the same visit degraded) for every degraded condition."""
    base = ev[["site", "visit_t0", "visit_t1", "label", "delta_pp"]].copy()
    base["visit_t0"], base["visit_t1"] = base["visit_t0"].astype(str), base["visit_t1"].astype(str)
    base["pair_id"] = base["visit_t0"] + "->" + base["visit_t1"]
    rows = []
    for c in conds:
        fam, level = parse_condition(c)
        real = base.assign(visit_t1=tag(base["visit_t1"], c), kind="real", condition=c,
                           family=fam, level=level)  # fmt: skip
        rows.append(real)
        if c != LEVEL0:
            null = base.assign(visit_t0=tag(base["visit_t1"], LEVEL0),
                               visit_t1=tag(base["visit_t1"], c), label="NO_CHANGE",
                               delta_pp=0.0, kind="null", condition=c, family=fam,
                               level=level)  # fmt: skip
            rows.append(null)
    return pd.concat(rows, ignore_index=True)


def decide_all(st: pd.DataFrame, gated_clean: pd.DataFrame, cfg, n_jobs: int = 1) -> pd.DataFrame:
    """``out_<method>`` for every stress row (and ``p_P``, ``p_A1``)."""
    st = st.copy()
    ok = st["scored"].to_numpy(bool)
    b0 = np.array([TO_OUTPUT[c] for c in subtract(st["count_delta_pp"], cfg.naive_threshold_pp)])
    st["out_B0"] = np.where(ok, b0, REVIEW)
    st["out_B1"] = np.where(ok & st["gate_ok"].to_numpy(bool), st["out_B0"], REVIEW)
    b2 = significance(st["prob_delta_pp"], st["prob_se_delta_pp"], cfg.change_min_pp, cfg.alpha)
    st["out_B2"] = np.where(ok, [TO_OUTPUT[c] for c in b2], REVIEW)
    real = (st["kind"] == "real").to_numpy()
    model_rows = real & ok & st["gate_ok"].to_numpy(bool)
    a0, a1 = float(cfg.conformal.alpha0), float(cfg.conformal.alpha1)
    variants = {"P": FEATURES, "A1": [f for f in FEATURES if f not in GROUPS["quality"]]}
    for name, feats in variants.items():
        st[f"out_{name}"] = np.where(real, REVIEW, "")
        st[f"p_{name}"] = np.nan
        if model_rows.any() and len(gated_clean):
            extra = st.loc[model_rows]
            _, _, ex = nested_loso(gated_clean, feats, cfg.model.kind, a0, a1, (0,),
                                   n_jobs=n_jobs, extra=extra)  # fmt: skip
            st.loc[ex.index, f"out_{name}"] = ex["decision"]
            st.loc[ex.index, f"p_{name}"] = ex["p_change"]
    a4 = np.where(st["p_P"] >= 0.5, LIKELY_CHANGE, NO_CLEAR_CHANGE)
    st["out_A4"] = np.where(model_rows, a4, np.where(real, REVIEW, ""))
    return st


def outcome_table(st: pd.DataFrame, methods: list[str], null_methods: list[str]) -> pd.DataFrame:
    """Long table: one row per stress row and method, with the outcome flags of ``outcomes``."""
    frames = []
    for kind, ms in (("real", methods), ("null", null_methods)):
        sub = st[st["kind"] == kind]
        for m in ms:
            o = outcomes(sub, m)
            o["n"] = True
            frames.append(o.assign(method=m, kind=kind, condition=sub["condition"].to_numpy(),
                                   family=sub["family"].to_numpy(),
                                   level=sub["level"].to_numpy(),
                                   site=sub["site"].to_numpy()))  # fmt: skip
    return pd.concat(frames, ignore_index=True)


def site_weights(sites, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(sorted sites, n x n_sites draw counts): the resamples of ``pair_eval.site_resamples``
    (same seed, same draws), as how often each site is drawn."""
    uniq = np.unique(np.asarray(sites))
    rng = np.random.default_rng(seed)
    w = np.zeros((n, len(uniq)))
    for i in range(n):
        draw = rng.choice(uniq, len(uniq))
        w[i] = np.bincount(np.searchsorted(uniq, draw), minlength=len(uniq))
    return uniq, w


def per_site(o: pd.DataFrame, uniq: np.ndarray) -> np.ndarray:
    """n_sites x len(STATS) counts of one group of outcome rows."""
    g = o.groupby("site")[STATS].sum().reindex(uniq, fill_value=0)
    return g.to_numpy(dtype=float)


def _rates(c: np.ndarray) -> dict[str, np.ndarray]:
    """Rates from counts (..., len(STATS))."""
    s = {k: c[..., i] for i, k in enumerate(STATS)}
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"false_change_rate": s["false_alarm"] / s["is_stable"],
                "recall": s["caught"] / s["is_change"],
                "wrong_way_rate": s["wrong_way"] / s["is_change"],
                "coverage": s["accepted"] / s["n"]}  # fmt: skip


def rate_table(long: pd.DataFrame, uniq: np.ndarray, w: np.ndarray) -> list[dict]:
    rows = []
    for (kind, cond, method), o in long.groupby(["kind", "condition", "method"], sort=False):
        c = per_site(o, uniq)
        point, draws = _rates(c.sum(0)), _rates(w @ c)
        fam, level = parse_condition(cond)
        row = {"kind": kind, "condition": cond, "family": fam, "level": level, "method": method,
               "counts": {k: int(v) for k, v in zip(STATS, c.sum(0), strict=True)}}  # fmt: skip
        for k, v in point.items():
            row[k] = {"value": float(v), "ci95": ci(list(draws[k]))}
        rows.append(row)
    return rows


def pooled_test(long: pd.DataFrame, uniq: np.ndarray, w: np.ndarray, a: str, b: str) -> dict:
    """Pooled over every degraded condition, real stable pairs: false-change rate of ``a``
    minus ``b`` (positive = ``b`` raises fewer false alarms). One-sided bootstrap p = share of
    resamples where the difference is not above 0."""
    sub = long[(long["kind"] == "real") & (long["level"] > 0)]
    ca = per_site(sub[sub["method"] == a], uniq)
    cb = per_site(sub[sub["method"] == b], uniq)
    fa, fb = _rates(ca.sum(0))["false_change_rate"], _rates(cb.sum(0))["false_change_rate"]
    da = _rates(w @ ca)["false_change_rate"] - _rates(w @ cb)["false_change_rate"]
    da = da[~np.isnan(da)]
    ra, rb = _rates(ca.sum(0))["recall"], _rates(cb.sum(0))["recall"]
    return {"comparison": f"{a} - {b}", "false_change_rate": {a: float(fa), b: float(fb)},
            "difference": float(fa - fb), "ci95": ci(list(da)),
            "p_value": float(np.mean(da <= 0)) if len(da) else 1.0,
            "recall": {a: float(ra), b: float(rb)},
            "coverage": {a: float(_rates(ca.sum(0))["coverage"]),
                         b: float(_rates(cb.sum(0))["coverage"])}}  # fmt: skip


def level0_check(st: pd.DataFrame, ev: pd.DataFrame, quality: pd.DataFrame,
                 quality_s: pd.DataFrame, max_diff: float) -> dict:  # fmt: skip
    """How closely the undegraded render reproduces the stored data of the degraded visits."""
    l0 = st[(st["kind"] == "real") & (st["condition"] == LEVEL0)].set_index("pair_id")
    clean = ev.assign(pair_id=ev["visit_t0"].astype(str) + "->" + ev["visit_t1"].astype(str))
    clean = clean.set_index("pair_id").reindex(l0.index)
    out = {"pairs": int(len(l0))}
    for est in ("prob", "count"):
        d = (l0[f"{est}_cover_t1_pp"] - clean[f"{est}_cover_t1_pp"]).abs().dropna()
        out[f"{est}_cover_abs_diff_pp"] = {"median": float(d.median()) if len(d) else np.nan,
                                           "max": float(d.max()) if len(d) else np.nan}  # fmt: skip
    q0 = quality_s[quality_s["condition"] == LEVEL0].set_index("Image_name")
    qc = quality.set_index("Image_name").reindex(q0.index)
    out["quality_median_abs_diff"] = {c: float((q0[c] - qc[c]).abs().median())
                                      for c in ("log_lapvar", "cast_lab", "haze_gb", "lum_mean",
                                                "clip_frac") if c in q0 and c in qc}  # fmt: skip
    agree = {}
    for m in ("B0", "B1", "B2", "P", "A1", "A4"):
        if f"out_{m}" in l0 and f"out_{m}" in clean:
            agree[m] = float((l0[f"out_{m}"] == clean[f"out_{m}"]).mean())
    out["same_decision_as_final_evaluation"] = agree
    out["max_allowed_cover_diff_pp"] = float(max_diff)
    out["passed"] = bool(out["prob_cover_abs_diff_pp"]["max"] <= max_diff)
    return out


def quality_gaps(pairs: pd.DataFrame, quality: pd.DataFrame, visit_of: pd.Series) -> pd.DataFrame:
    """Per pair, from every photo (usable or not): the gap between the visits' median cast,
    haze, sharpness and light, and the larger clipping (the pair features, before the gates)."""
    q = quality.assign(visit=quality["Image_name"].map(visit_of)).dropna(subset=["visit"])
    cols = {"cast_lab": "d_cast", "haze_gb": "d_haze", "log_lapvar": "d_lapvar",
            "lum_mean": "d_lum", "clip_frac": "max_clip"}  # fmt: skip
    med = q.groupby("visit")[list(cols)].median()
    a, b = med.reindex(pairs["visit_t0"].astype(str)), med.reindex(pairs["visit_t1"].astype(str))
    out = pd.DataFrame(index=pairs.index)
    for c, f in cols.items():
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        out[f] = np.fmax(x, y) if f == "max_clip" else np.abs(y - x)
    return out


def realism(st: pd.DataFrame, ev: pd.DataFrame, quality: pd.DataFrame,
            visit_of: pd.Series) -> list[dict]:  # fmt: skip
    """For each condition: where the degraded pairs' median quality gap falls among the real
    pairs' gaps (share of real pairs with a smaller value; 1.0 = beyond every real pair). Gaps
    use every photo, so a degradation that the gates reject is still measured."""
    real = st[st["kind"] == "real"]
    gs, ref = quality_gaps(real, quality, visit_of), quality_gaps(ev, quality, visit_of)
    rows = []
    for cond, idx in real.groupby("condition", sort=False).groups.items():
        row = {"condition": cond}
        for f in REALISM:
            med = float(gs.loc[idx, f].median())
            r = ref[f].dropna().to_numpy(float)
            row[f] = {"median": med, "share_of_real_pairs_below": float(np.mean(r < med))
                      if len(r) else np.nan}  # fmt: skip
        rows.append(row)
    return rows


def cover_shift(st: pd.DataFrame) -> list[dict]:
    """Null pairs: the fake cover change a degradation alone creates (pp)."""
    rows = []
    for cond, g in st[st["kind"] == "null"].groupby("condition", sort=False):
        rows.append({"condition": cond,
                     **{f"{e}_abs_delta_pp": {"median": float(g[f"{e}_delta_pp"].abs().median()),
                                              "max": float(g[f"{e}_delta_pp"].abs().max())}
                        for e in ("prob", "count")},
                     "mean_signed_prob_delta_pp": float(g["prob_delta_pp"].mean())})  # fmt: skip
    return rows


def evaluate(st: pd.DataFrame, ev: pd.DataFrame, gated_clean: pd.DataFrame, cfg, scfg,
             quality: pd.DataFrame, visit_of: pd.Series) -> tuple[dict, pd.DataFrame]:  # fmt: skip
    """All stress results from the stress pair table ``st`` (rows of ``stress_labels`` through
    ``pair_table``), the final evaluation's rows ``ev``, its gated clean pairs, and the quality
    of every photo (clean and degraded copies) with each photo's visit."""
    st = decide_all(st, gated_clean, cfg, int(cfg.get("n_jobs", 1)))
    long = outcome_table(st, list(scfg.methods), list(scfg.null_methods))
    uniq, w = site_weights(ev["site"].to_numpy(), int(scfg.bootstrap), int(scfg.seed))
    res = {"counts": {"pairs": int(ev.shape[0]), "sites": int(len(uniq)),
                      "stable": int((ev["label"] == "NO_CHANGE").sum()),
                      "changed": int((ev["label"] == "CHANGE").sum()),
                      "conditions": sorted(set(st["condition"]) - {LEVEL0}),
                      "stress_rows_not_scored": int((~st["scored"].astype(bool)).sum()),
                      "stress_rows_gate_failed": int((~st["gate_ok"].astype(bool)).sum())},
           "rates": rate_table(long, uniq, w)}  # fmt: skip
    tests = {"S1": pooled_test(long, uniq, w, "B0", "P"),
             "S2": pooled_test(long, uniq, w, "B2", "P")}  # fmt: skip
    res["hypotheses"] = tests
    res["holm"] = holm({k: v["p_value"] for k, v in tests.items()})
    res["realism"] = realism(st, ev, quality, visit_of)
    res["cover_shift_null"] = cover_shift(st)
    return res, st


def lookup(res: dict, kind: str, cond: str, method: str) -> dict | None:
    for r in res["rates"]:
        if (r["kind"], r["condition"], r["method"]) == (kind, cond, method):
            return r
    return None


def summary_lines(res: dict, families: list[str], levels: list[int]) -> list[str]:
    c = res["counts"]
    lines = [f"stress test (synthetic): {c['pairs']} real pairs ({c['changed']} changed, "
             f"{c['stable']} stable, {c['sites']} sites), later visit degraded; "
             f"{len(c['conditions'])} conditions"]  # fmt: skip
    ch = res.get("checks", {})
    l0 = ch.get("level0")
    if l0:
        d = l0["prob_cover_abs_diff_pp"]
        lines.append(
            f"check, level 0 vs stored: cover diff median {d['median']:.2f} pp, max "
            f"{d['max']:.2f} pp -> {'ok' if l0['passed'] else 'NOT OK'}; same decision: "
            + ", ".join(
                f"{m} {100 * v:.0f}%" for m, v in l0["same_decision_as_final_evaluation"].items()
            )
        )
    if "clean_p_max_abs_diff" in ch:
        lines.append(
            f"check, P on clean pairs vs final evaluation: max |p diff| "
            f"{ch['clean_p_max_abs_diff']:.2e}"
        )
    lines.append("false alarms on stable pairs (P answered) | changes caught: B0 B2 P")
    for fam in ["none", *families]:
        for lv in [0] if fam == "none" else levels:
            cond = LEVEL0 if fam == "none" else f"{fam}@{lv}"
            vals = [lookup(res, "real", cond, m) for m in ("B0", "B2", "P")]
            if any(v is None for v in vals):
                continue
            fa = " ".join(f"{100 * v['false_change_rate']['value']:5.1f}" for v in vals)
            rc = " ".join(f"{100 * v['recall']['value']:5.1f}" for v in vals)
            cov = 100 * vals[2]["coverage"]["value"]
            lines.append(f"  {cond:18s} {fa} ({cov:3.0f}%) | {rc}")
    for k, v in res["hypotheses"].items():
        h = res["holm"].get(k, {})
        lines.append(f"  {k} {v['comparison']}: false alarms {100 * v['difference']:+.1f} pp "
                     f"[{100 * v['ci95'][0]:.1f}, {100 * v['ci95'][1]:.1f}], p = "
                     f"{v['p_value']:.4f}, Holm {h.get('p_holm', np.nan):.4f} -> "
                     f"{'supported' if h.get('supported') else 'not supported'}")  # fmt: skip
    return lines


def read_dir(folder: Path) -> pd.DataFrame:
    """All Parquet files of a folder as one table (empty if there are none)."""
    files = sorted(folder.glob("*.parquet")) if folder.exists() else []
    return (
        pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        if files
        else (pd.DataFrame())
    )


def load_inputs(root: Path, args) -> dict:
    """Everything the final evaluation used, plus the stress test's outputs, ids as strings."""
    from reefwatch.evaluation.test_eval import run_name
    from reefwatch.evaluation.versions import overlap_name, version_of, versioned

    cfg = OmegaConf.load(args.config)
    scfg = OmegaConf.load(args.stress_config)
    dcfg, ccfg = OmegaConf.load(args.data_config), OmegaConf.load(args.change_config)
    rcfg, kcfg = OmegaConf.load(args.results_config), OmegaConf.load(args.comparability_config)
    interim = root / dcfg.paths.interim
    pred_dir = root / rcfg.noaa.predictions
    run = Path(rcfg.runs.main)
    version = version_of(rcfg)
    pred = pd.read_parquet(pred_dir / f"{run.name}.parquet")
    pred["SITEVISITID"] = pred["SITEVISITID"].astype(str)
    ov = pd.read_csv(pred_dir / overlap_name(version))
    seen = set(ov.loc[ov["seen"].astype(bool), "Image_name"])
    quality = pd.read_parquet(interim / kcfg.noaa.quality_file)
    reg = pd.read_parquet(interim / kcfg.noaa.registration_file)
    reg["visit_a"], reg["visit_b"] = reg["visit_a"].astype(str), reg["visit_b"].astype(str)
    threshold = json.loads((interim / kcfg.noaa.summary_file).read_text())["inlier_ratio_threshold"]
    labels = pd.read_parquet(interim / ccfg.labels_file)
    for col in ("visit_t0", "visit_t1"):
        labels[col] = labels[col].astype(str)
    final = pd.read_csv(root / versioned(cfg.out, version) / "pairs.csv",
                        dtype={"visit_t0": str, "visit_t1": str, "site": str})  # fmt: skip
    work = root / scfg.paths.work
    name = run_name(run if run.is_absolute() else root / run)
    pred_s = read_dir(work / f"predictions_{name}")
    if pred_s.empty:
        raise FileNotFoundError(f"{work / f'predictions_{name}'}: run the score step first")
    return {"cfg": cfg, "scfg": scfg, "pred": pred, "seen": seen, "quality": quality, "reg": reg,
            "threshold": float(threshold), "labels": labels, "final": final,
            "pred_s": pred_s, "quality_s": read_dir(work / "quality"),
            "reg_s": read_dir(work / "registration"), "version": version,
            "calibration": json.loads((work / "calibration.json").read_text())}  # fmt: skip


def run(d: dict) -> tuple[dict, pd.DataFrame]:
    cfg, scfg = d["cfg"], d["scfg"]
    # The final evaluation's pairs, rebuilt by its own code (gives its features and folds).
    pairs, _ = pair_table(d["labels"], d["pred"], d["quality"], d["reg"], d["threshold"],
                          d["seen"], cfg.gates)  # fmt: skip
    ev = pairs[pairs["scored"] & pairs["label"].isin(["CHANGE", "NO_CHANGE"])].copy()
    gated = ev[ev["gate_ok"]]
    _, gate_info = usable_photos(d["quality"], float(cfg.gates.clip_max),
                                 float(cfg.gates.lapvar_quantile))  # fmt: skip
    lap_min = float(gate_info["lapvar_min"])
    # The degraded visits, each copy a visit of its own.
    p_s, q_s, r_s = stress_frames(d["pred_s"], d["quality_s"], d["reg_s"])
    done = set(d["pred_s"]["SITEVISITID"].astype(str))
    ev_s = ev[ev["visit_t1"].astype(str).isin(done)]
    conds = sorted(set(d["pred_s"]["condition"]), key=lambda c: (c != LEVEL0, c))
    seen_all = set(d["seen"]) | {f"{n}{SEP}{c}" for n in d["seen"] for c in conds}
    labels_s = stress_labels(ev_s, conds)
    pred_all = pd.concat([d["pred"], p_s], ignore_index=True)
    quality_all = pd.concat([d["quality"], q_s], ignore_index=True)
    st, _ = pair_table(labels_s, pred_all, quality_all,
                       pd.concat([d["reg"], r_s], ignore_index=True), d["threshold"], seen_all,
                       cfg.gates, lap_min=lap_min)  # fmt: skip
    visit_of = pred_all.groupby("Image_name")["SITEVISITID"].first().astype(str)
    # Check: P on the clean pairs, refitted here, equals the final evaluation's probabilities.
    clean, _ = nested_loso(gated, FEATURES, cfg.model.kind, float(cfg.conformal.alpha0),
                           float(cfg.conformal.alpha1), (0,),
                           n_jobs=int(cfg.get("n_jobs", 1)))  # fmt: skip
    fin = d["final"].assign(pair_id=lambda x: x["visit_t0"] + "->" + x["visit_t1"])
    fin = fin.set_index("pair_id")
    cid = clean["visit_t0"].astype(str) + "->" + clean["visit_t1"].astype(str)
    p_diff = np.abs(clean["p_change"].to_numpy() - fin["p_P"].reindex(cid).to_numpy(float))
    ev_out = ev_s.merge(d["final"][["visit_t0", "visit_t1", *[c for c in d["final"]
                                                              if c.startswith("out_")]]],
                        on=["visit_t0", "visit_t1"], how="left")  # fmt: skip
    res, st = evaluate(st, ev_s, gated, cfg, scfg, quality_all, visit_of)
    checks = {"level0": level0_check(st, ev_out, d["quality"], d["quality_s"],
                                     float(scfg.level0_max_cover_diff_pp)),
              "clean_p_max_abs_diff": float(np.nanmax(p_diff)) if len(p_diff) else np.nan,
              "lapvar_min": lap_min, "degraded_visits": int(len(done)),
              "pairs_in_final_evaluation": int(len(ev)),
              "pairs_degraded": int(len(ev_s))}  # fmt: skip
    res["checks"] = checks
    res["calibration"] = d["calibration"]
    return res, st


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/pair_model.yaml")
    parser.add_argument("--stress-config", default="configs/stress.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--change-config", default="configs/change.yaml")
    parser.add_argument("--results-config", default="configs/results.yaml")
    parser.add_argument("--comparability-config", default="configs/comparability.yaml")
    parser.add_argument("--root", default=None, help="data root, e.g. a Google Drive folder")
    args = parser.parse_args(argv)
    from reefwatch.evaluation.versions import versioned

    dcfg = OmegaConf.load(args.data_config)
    root = Path(args.root or dcfg.paths.root)
    d = load_inputs(root, args)
    res, st = run(d)
    out = root / versioned(d["scfg"].paths.out, d["version"])
    out.mkdir(parents=True, exist_ok=True)
    st.to_csv(out / "stress_pairs.csv", index=False)
    (out / "stress_results.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(summary_lines(res, list(d["scfg"].families), list(d["scfg"].levels))))
    from reefwatch.evaluation.figures import stress_figures

    for f in stress_figures(res, list(d["scfg"].families), out / "figures"):
        log.info("figure: %s", f)
    log.info("wrote %s", out / "stress_results.json")


if __name__ == "__main__":
    main()
