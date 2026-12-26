"""NOAA results: model cover against expert cover, and change calls against expert labels.

Input: the point predictions of ``reefwatch.evaluation.noaa_predict`` (one file per run), its
overlap check, and the expert change labels (``reefwatch.change.pairs``).

1. **Points.** Functional-group macro recall on the NOAA expert points ("other" left out), and
   hard-coral recall and precision. NOAA is a different survey program from the training data,
   so this is an out-of-distribution score.
2. **Cover per visit** (``reefwatch.change.cover``): expert, probability-averaged and counted
   hard-coral cover on the same expert points. Agreement: mean absolute error, bias (model minus
   expert), RMSE, Pearson r and Lin's concordance. 95% intervals from a bootstrap over sites
   (visits of one site are related).
3. **Change calls** on the scored CHANGE and NO_CHANGE pairs for the no-learning baselines
   (``reefwatch.decision.baselines``), with Wilson intervals, and an exact McNemar test of the
   false alarms of plain subtraction against the significance rule.

Photos flagged ``seen`` by the overlap check are left out everywhere. Writes, per run,
``visit_covers.csv`` and ``pairs.csv``, plus ``noaa_results.json`` and figures in ``figures/``.

Run:  python -m reefwatch.evaluation.noaa_results --root /content/drive/MyDrive/reefwatch
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from reefwatch.change.cover import pair_deltas, scored_points, visit_covers
from reefwatch.decision.baselines import (
    METHOD_DELTA,
    baseline_calls,
    mcnemar_false_alarms,
    score_calls,
)
from reefwatch.evaluation.versions import overlap_name, version_of, versioned

log = logging.getLogger(__name__)


def point_scores(pts: pd.DataFrame, group: str = "hard_coral") -> dict:
    from sklearn.metrics import balanced_accuracy_score

    keep = pts["l1"] != "other"
    y, p = pts.loc[keep, "l1"].astype(str), pts.loc[keep, "pred_group"].astype(str)
    is_g, said_g = pts["l1"] == group, pts["pred_group"] == group
    return {
        "n_points": int(len(pts)),
        "macro_recall_l1": float(balanced_accuracy_score(y, p)) if len(y) else float("nan"),
        f"{group}_recall": float((is_g & said_g).sum() / max(1, is_g.sum())),
        f"{group}_precision": float((is_g & said_g).sum() / max(1, said_g.sum())),
        "groups_present": sorted(set(y)),
    }


def concordance(x: np.ndarray, y: np.ndarray) -> float:
    """Lin's concordance correlation: 1 only if y = x exactly (penalises bias and scale)."""
    mx, my = x.mean(), y.mean()
    cov = ((x - mx) * (y - my)).mean()
    return float(2 * cov / (x.var() + y.var() + (mx - my) ** 2))


def agreement_stats(x: np.ndarray, y: np.ndarray) -> dict:
    d = y - x
    with np.errstate(invalid="ignore", divide="ignore"):  # r is NaN if one side is constant
        r = float(np.corrcoef(x, y)[0, 1])
    return {"mae_pp": float(np.abs(d).mean()), "bias_pp": float(d.mean()),
            "rmse_pp": float(np.sqrt((d**2).mean())), "pearson_r": r,
            "concordance": concordance(x, y)}  # fmt: skip


def agreement(covers: pd.DataFrame, est: str, site: pd.Series, n_boot: int = 1000,
              seed: int = 0) -> dict:  # fmt: skip
    """Agreement of ``cover_<est>_pp`` with expert cover, 95% intervals by site bootstrap."""
    x, y = covers["cover_expert_pp"].to_numpy(), covers[f"cover_{est}_pp"].to_numpy()
    out = {"n_visits": int(len(x)), "n_sites": int(site.nunique())}
    out |= {k: {"value": v} for k, v in agreement_stats(x, y).items()}
    codes, uniq = pd.factorize(site)
    rows = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        if np.ptp(x[idx]) > 0 and np.ptp(y[idx]) > 0:
            draws.append(agreement_stats(x[idx], y[idx]))
    for k in out:
        if isinstance(out[k], dict) and draws:
            vals = np.array([d[k] for d in draws])
            out[k]["ci95"] = [float(v) for v in np.percentile(vals, [2.5, 97.5])]
    return out


def by_orientation(pts: pd.DataFrame, orientation: pd.Series, group: str) -> dict:
    """Point scores split by the photo's EXIF orientation tag. Points are cut on the stored
    pixel grid; if that were wrong for rotated photos, their scores would fall towards chance."""
    tag = pts["Image_name"].map(orientation).fillna(1).astype(int)
    out = {}
    for name, m in (("tag_1", tag == 1), ("tag_3_6_8", tag.isin([3, 6, 8]))):
        if m.sum():
            s = point_scores(pts[m], group)
            out[name] = {k: s[k] for k in ("n_points", "macro_recall_l1", f"{group}_recall")}
    return out


def evaluate_run(pred: pd.DataFrame, labels: pd.DataFrame, points: pd.DataFrame, seen: set[str],
                 ncfg, dcfg, orientation: pd.Series | None = None,
                 ) -> tuple[dict, pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Results dict, per-visit covers and per-pair calls for one run's predictions."""
    group = ncfg.group
    pts = scored_points(pred, seen)
    covers = visit_covers(pred, group, seen)
    site = points.groupby("SITEVISITID")["SITE"].first()
    covers["site"] = covers["SITEVISITID"].map(site)
    res = {"points": point_scores(pts, group), "cover": {}}
    if orientation is not None:
        res["points_by_exif_orientation"] = by_orientation(pts, orientation, group)
    for est in ("prob", "count"):
        res["cover"][est] = agreement(covers, est, covers["site"], int(ncfg.bootstrap),
                                      int(ncfg.seed))  # fmt: skip
    pairs = baseline_calls(pair_deltas(labels, covers, ncfg.min_photos, ncfg.min_points), dcfg)
    decided = pairs["label"].isin(["CHANGE", "NO_CHANGE"])
    res["pairs"] = {
        "labelled": int(decided.sum()),
        "scored": int((decided & pairs["scored"]).sum()),
    }
    res["calls"] = {m: score_calls(pairs, f"call_{m}", METHOD_DELTA[m]) for m in METHOD_DELTA}
    res["false_alarms_subtract_vs_significance"] = mcnemar_false_alarms(
        pairs, "call_subtract_count", "call_significance"
    )
    ch = pairs[decided & pairs["scored"]]
    if len(ch) > 2:
        res["delta_agreement"] = agreement_stats(ch["delta_pp"].to_numpy(),
                                                 ch["prob_delta_pp"].to_numpy())  # fmt: skip
    return res, covers, pairs


def summary_lines(name: str, res: dict) -> list[str]:
    p, c = res["points"], res["cover"]["prob"]
    lines = [f"== {name} ==",
             f"points: {p['n_points']:,} expert points, functional-group macro recall "
             f"{p['macro_recall_l1']:.3f}, hard coral recall {p['hard_coral_recall']:.3f} / "
             f"precision {p['hard_coral_precision']:.3f}",
             f"cover ({c['n_visits']} visits, {c['n_sites']} sites), probability-averaged: "
             f"MAE {c['mae_pp']['value']:.1f} pp {_ci(c['mae_pp'])}, "
             f"bias {c['bias_pp']['value']:+.1f} pp {_ci(c['bias_pp'])}, "
             f"r {c['pearson_r']['value']:.3f}, concordance {c['concordance']['value']:.3f}",
             f"pairs: {res['pairs']['scored']} of {res['pairs']['labelled']} labelled pairs "
             "scored"]  # fmt: skip
    lines[2:2] = [f"  photos with EXIF {tag}: {s['n_points']:,} points, macro recall "
                  f"{s['macro_recall_l1']:.3f}, hard coral recall {s['hard_coral_recall']:.3f}"
                  for tag, s in res.get("points_by_exif_orientation", {}).items()]  # fmt: skip
    for m, s in res["calls"].items():
        lines.append(
            f"  {m:15s} change pairs: caught {s['caught']}/{s['n_change_pairs']}, review "
            f"{s['change_review']}, missed {s['missed']}, wrong way {s['wrong_direction']} | "
            f"stable pairs: false alarms {s['false_alarms']}/{s['n_stable_pairs']} "
            f"({100 * s['false_alarm_rate']:.0f}%), review {s['stable_review']}"
        )
    return lines


def _ci(d: dict) -> str:
    return f"[{d['ci95'][0]:.1f}, {d['ci95'][1]:.1f}]" if "ci95" in d else ""


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--change-config", default="configs/change.yaml")
    parser.add_argument("--results-config", default="configs/results.yaml")
    parser.add_argument("--photos-config", default="configs/noaa_photos.yaml")
    parser.add_argument("--root", default=None, help="data root, e.g. a Google Drive folder")
    args = parser.parse_args(argv)

    cfg = OmegaConf.load(args.config)
    ccfg = OmegaConf.load(args.change_config)
    rcfg = OmegaConf.load(args.results_config)
    pcfg = OmegaConf.load(args.photos_config)
    root = Path(args.root or cfg.paths.root)
    interim = root / cfg.paths.interim
    labels = pd.read_parquet(interim / ccfg.labels_file)
    points = pd.read_parquet(interim / ccfg.points_file)
    pred_dir = root / rcfg.noaa.predictions
    version = version_of(rcfg)
    ov = pd.read_csv(pred_dir / overlap_name(version))
    seen = set(ov.loc[ov["seen"].astype(bool), "Image_name"])
    out = root / versioned(rcfg.noaa.out, version)
    out.mkdir(parents=True, exist_ok=True)
    photo_log = root / pcfg.paths.log
    orientation = None
    if photo_log.exists():
        plog = pd.read_csv(photo_log)
        if "exif_orientation" in plog:
            ok = plog[plog["status"] == "ok"].drop_duplicates("Image_name", keep="last")
            orientation = ok.set_index("Image_name")["exif_orientation"]

    results = {"overlap_seen_photos": len(seen)}
    runs = [Path(r).name for r in (rcfg.runs.main, rcfg.runs.baseline)]
    tables = {}
    for name in runs:
        path = pred_dir / f"{name}.parquet"
        if not path.exists():
            log.warning("%s: no predictions at %s, skipped", name, path)
            continue
        res, covers, pairs = evaluate_run(pd.read_parquet(path), labels, points, seen,
                                          rcfg.noaa, rcfg.decision, orientation)  # fmt: skip
        (out / name).mkdir(exist_ok=True)
        covers.to_csv(out / name / "visit_covers.csv", index=False)
        pairs.to_csv(out / name / "pairs.csv", index=False)
        results[name] = res
        tables[name] = (covers, pairs)
        print("\n".join(summary_lines(name, res)))
    (out / "noaa_results.json").write_text(json.dumps(results, indent=1))
    if runs[0] in tables:
        from reefwatch.evaluation.figures import noaa_figures

        for f in noaa_figures(*tables[runs[0]], results[runs[0]], out / "figures"):
            log.info("figure: %s", f)
    log.info("wrote %s", out / "noaa_results.json")


if __name__ == "__main__":
    main()
