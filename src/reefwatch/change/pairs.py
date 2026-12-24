"""Ground-truth change labels for real repeat surveys, from expert points only.

A label never comes from model predictions (that would make the evaluation circular): this module
reads only expert point annotations, and its output does not change if any model column is
added, removed or shuffled.

Unit of comparison: one site visit (NOAA: about 30 photos of 10 points along a permanent
transect). A pair is two consecutive visits to the same site, in different years. Photos are
re-taken from a permanent stake each visit, so single photos do not line up exactly, and 10
points per photo are far too few for a per-photo label; the visit is the unit.

Label rule (guide 1.5, pre-registered; hard-coral cover, percentage points):

- ``CHANGE``: abs(delta) >= 10 pp and a two-sided z-test gives p < 0.05
- ``NO_CHANGE``: abs(delta) <= 3 pp
- ``AMBIGUOUS``: everything else, and every pair where a visit has too few expert points or
  photos to judge (excluded from alert metrics, kept for cover error)

Uncertainty: points in one photo are not independent (they share the photo's patch of reef), so
the plain binomial standard error, which treats every point as a separate draw, is too small.
Cover is the ratio of coral points to all points over the visit's photos, and its standard error
is the cluster-robust (linearised) one with photos as clusters:

    p = sum(k_i) / sum(n_i),   Var(p) = m / (m - 1) * sum((k_i - p n_i)^2) / (sum n_i)^2

for m photos with k_i coral points out of n_i expert points. With one point per photo this is
the binomial variance (times m / (m - 1)); with photos that are all coral or all not, it is
much larger, as it should be.

Run:  python -m reefwatch.change.pairs --root /content/drive/MyDrive/reefwatch
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

log = logging.getLogger(__name__)
LABELS = ("CHANGE", "NO_CHANGE", "AMBIGUOUS")


def visit_cover(
    points: pd.DataFrame,
    visit_col: str = "SITEVISITID",
    photo_col: str = "Image_name",
    group: str = "hard_coral",
) -> pd.DataFrame:
    """Expert cover of ``group`` per visit, in percentage points (0-100).

    Input: one row per expert point, with ``visit_col``, ``photo_col`` and ``l1`` (points with
    empty ``l1`` are not counted). Output columns: n_points, n_photos, k, cover_pp, se_pp
    (cluster-robust, photos as clusters) and se_binom_pp (plain binomial, for reference).
    """
    pts = points.dropna(subset=["l1"])
    per_photo = (
        pts.assign(hit=(pts["l1"] == group).astype(int))
        .groupby([visit_col, photo_col])["hit"]
        .agg(k="sum", n="size")
        .reset_index()
    )
    rows = []
    for visit, g in per_photo.groupby(visit_col):
        k, n, m = g["k"].to_numpy(float), g["n"].to_numpy(float), len(g)
        p = k.sum() / n.sum()
        var = m / (m - 1) * ((k - p * n) ** 2).sum() / n.sum() ** 2 if m > 1 else np.nan
        rows.append({visit_col: visit, "n_points": int(n.sum()), "n_photos": m, "k": int(k.sum()),
                     "cover_pp": 100 * p, "se_pp": 100 * math.sqrt(var) if m > 1 else np.nan,
                     "se_binom_pp": 100 * math.sqrt(p * (1 - p) / n.sum())})  # fmt: skip
    return pd.DataFrame(rows)


def two_sided_p(z: float) -> float:
    """Two-sided p-value of a standard normal z."""
    return math.erfc(abs(z) / math.sqrt(2))


def label_change(
    delta_pp: float,
    se_delta_pp: float,
    min_points_ok: bool,
    change_min_pp: float = 10.0,
    no_change_max_pp: float = 3.0,
    alpha: float = 0.05,
) -> tuple[str, str]:
    """(label, reason) for one pair from the expert cover difference and its standard error."""
    if not min_points_ok:
        return "AMBIGUOUS", "too few expert points or photos"
    if abs(delta_pp) <= no_change_max_pp:
        return "NO_CHANGE", f"|delta| <= {no_change_max_pp:g} pp"
    if abs(delta_pp) >= change_min_pp:
        if se_delta_pp == 0:
            return "CHANGE", "no sampling spread at all"
        p = two_sided_p(delta_pp / se_delta_pp)
        if p < alpha:
            return "CHANGE", f"|delta| >= {change_min_pp:g} pp and p < {alpha:g}"
        return "AMBIGUOUS", f"|delta| >= {change_min_pp:g} pp but p >= {alpha:g}"
    return "AMBIGUOUS", f"{no_change_max_pp:g} pp < |delta| < {change_min_pp:g} pp"


def change_labels(points: pd.DataFrame, cfg) -> pd.DataFrame:
    """Expert change labels for consecutive visits to the same site.

    Input: the ingested points table (columns SITE, SITEVISITID, survey_year, Image_name, l1,
    expert). Only rows with ``expert`` True are used. Two visits in the same year have no clear
    order and are not paired. Raises ValueError if a point has no site or visit id: a pair is
    never formed from file order or names.
    """
    site, visit, photo = cfg.site_col, cfg.visit_col, cfg.photo_col
    if (
        points[[site, visit]].isna().any().any()
        or (points[site].astype(str).str.strip() == "").any()
    ):
        raise ValueError(f"points without {site} or {visit}: refusing to pair them")
    pts = points[points["expert"].astype(bool)] if "expert" in points else points
    cov = visit_cover(pts, visit, photo, cfg.group)
    meta = pts.groupby(visit).agg(site=(site, "first"), year=("survey_year", "first"),
                                  n_sites=(site, "nunique"))  # fmt: skip
    if (meta["n_sites"] > 1).any():
        raise ValueError(f"a {visit} spans several sites")
    cov = cov.merge(meta.drop(columns="n_sites"), left_on=visit, right_index=True)
    cov = cov.sort_values(["site", "year", visit])
    rows = []
    for s, g in cov.groupby("site"):
        g = g.reset_index(drop=True)
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            if b["year"] <= a["year"]:
                continue
            delta = b["cover_pp"] - a["cover_pp"]
            se = math.hypot(a["se_pp"], b["se_pp"])
            enough = all(v["n_points"] >= cfg.min_expert_points and v["n_photos"] >= cfg.min_photos
                         for v in (a, b))  # fmt: skip
            enough = enough and not np.isnan(se)
            label, reason = label_change(delta, se, enough, cfg.change_min_pp,
                                         cfg.no_change_max_pp, cfg.alpha)  # fmt: skip
            rows.append({
                "site": s, "visit_t0": a[visit], "visit_t1": b[visit],
                "year_t0": int(a["year"]), "year_t1": int(b["year"]),
                "n_points_t0": int(a["n_points"]), "n_points_t1": int(b["n_points"]),
                "n_photos_t0": int(a["n_photos"]), "n_photos_t1": int(b["n_photos"]),
                "cover_t0_pp": a["cover_pp"], "cover_t1_pp": b["cover_pp"], "delta_pp": delta,
                "se_delta_pp": se, "se_delta_binom_pp": math.hypot(a["se_binom_pp"],
                                                                   b["se_binom_pp"]),
                "z": delta / se if se > 0 else np.nan, "label": label, "reason": reason,
            })  # fmt: skip
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/change.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--root", default=None, help="data root, e.g. a Google Drive folder")
    args = parser.parse_args(argv)
    cfg = OmegaConf.load(args.config)
    dcfg = OmegaConf.load(args.data_config)
    interim = Path(args.root or dcfg.paths.root) / dcfg.paths.interim
    points = pd.read_parquet(interim / cfg.points_file)
    labels = change_labels(points, cfg.labels)
    out = interim / cfg.labels_file
    labels.to_parquet(out, index=False)
    counts = labels["label"].value_counts().reindex(LABELS, fill_value=0)
    log.info("%d site pairs -> %s", len(labels), counts.to_dict())
    log.info("reasons: %s", labels["reason"].value_counts().to_dict())
    se, se_binom = labels["se_delta_pp"].median(), labels["se_delta_binom_pp"].median()
    log.info("median SE of delta: %.1f pp (plain binomial would say %.1f pp)", se, se_binom)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
