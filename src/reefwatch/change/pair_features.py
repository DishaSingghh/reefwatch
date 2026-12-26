"""Hard gates and pair features for the NOAA site pairs (test plan, "Fixed settings").

Inputs: the main classifier's point predictions (``reefwatch.evaluation.noaa_predict``), the
photo quality and registration tables (``reefwatch.comparability.noaa_pairs``), the expert
change labels and the overlap check.

**Hard gates** (they only ever add REVIEW). A photo is unusable if it has no quality features
(unreadable), more than ``clip_max`` of its pixels are clipped, or its log Laplacian variance is
below the ``lapvar_quantile`` quantile of all photos (no labels used). A pair passes
(``gate_ok``) only if both visits keep at least ``min_photos`` usable photos and ``min_points``
usable expert points.

**Features** (13, computed on usable photos only):

| Feature | Meaning |
|---|---|
| abs_z, abs_delta | abs(change in averaged hard-coral cover) / its cluster-robust SE, and in pp |
| delta_algae | change in averaged other-algae cover, pp |
| d_cast, d_haze, d_lapvar, d_lum | gap between the visits' median cast, haze, sharpness, light |
| min_lapvar, max_clip | the worse visit's median sharpness and clipping |
| inlier_ratio, n_inliers | median over same-quadrat photo pairs of the two visits |
| reg_ok_frac | share of them that register (ratio above the negative-control threshold, not FAIL) |
| mean_entropy, ood_knn | visit means over expert points, the larger of the two visits |

Also carried along for the baselines: the ungated counted and averaged cover changes (all photos
except those flagged by the overlap check), exactly as in ``reefwatch.change.cover``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from reefwatch.change.cover import pair_deltas, ratio_cover, scored_points, visit_covers

FEATURES = ["abs_z", "abs_delta", "delta_algae", "d_cast", "d_haze", "d_lapvar", "d_lum",
            "min_lapvar", "max_clip", "inlier_ratio", "n_inliers", "reg_ok_frac",
            "mean_entropy", "ood_knn"]  # fmt: skip
GROUPS = {
    "quality": ["d_cast", "d_haze", "d_lapvar", "d_lum", "min_lapvar", "max_clip"],
    "registration": ["inlier_ratio", "n_inliers", "reg_ok_frac"],
    "uncertainty": ["mean_entropy", "ood_knn"],
}
QUALITY_COLS = {"cast_lab": "cast", "haze_gb": "haze", "log_lapvar": "lapvar", "lum_mean": "lum",
                "clip_frac": "clip"}  # fmt: skip


def usable_photos(quality: pd.DataFrame, clip_max: float = 0.25, lapvar_quantile: float = 0.02,
                  lap_min: float | None = None) -> tuple[set[str], dict]:  # fmt: skip
    """Photos passing the hard gates, and the gate values used. ``lap_min`` fixes the sharpness
    threshold (the stress test reuses the one from the real photos) instead of taking the
    ``lapvar_quantile`` quantile of ``quality``."""
    q = quality[quality["error"].isna()] if "error" in quality else quality
    q = q.dropna(subset=["log_lapvar", "clip_frac"])
    if lap_min is None:
        lap_min = float(q["log_lapvar"].quantile(lapvar_quantile)) if len(q) else float("nan")
    ok = q[(q["clip_frac"] <= clip_max) & (q["log_lapvar"] >= lap_min)]
    info = {"photos_with_quality": int(len(q)), "lapvar_min": lap_min,
            "unusable_clipped": int((q["clip_frac"] > clip_max).sum()),
            "unusable_blurred": int((q["log_lapvar"] < lap_min).sum()),
            "usable": int(len(ok))}  # fmt: skip
    return set(ok["Image_name"]), info


def visit_table(pred: pd.DataFrame, quality: pd.DataFrame, usable: set[str],
                seen: set[str], group: str = "hard_coral") -> pd.DataFrame:  # fmt: skip
    """Per visit, on usable photos: averaged cover and SE of ``group`` and of other algae,
    median quality values, mean entropy and ood_knn of the expert points."""
    drop = (set(pred["Image_name"]) - usable) | seen
    pts = scored_points(pred, drop)
    if "ood_knn" not in pts:
        pts = pts.assign(ood_knn=np.nan)
    cov = ratio_cover(pts.assign(h=pts[f"p_{group}"].astype(float)), "h")
    alg = ratio_cover(pts.assign(h=pts["p_other_algae"].astype(float)), "h")
    cov["algae_pp"] = cov["SITEVISITID"].map(alg.set_index("SITEVISITID")["cover_pp"])
    unc = pts.groupby("SITEVISITID").agg(mean_entropy=("entropy", "mean"),
                                         ood_knn=("ood_knn", "mean"))  # fmt: skip
    q = quality[quality["Image_name"].isin(usable - seen)]
    visit_of = pred.groupby("Image_name")["SITEVISITID"].first()
    q = q.assign(SITEVISITID=q["Image_name"].map(visit_of)).dropna(subset=["SITEVISITID"])
    med = q.groupby("SITEVISITID")[list(QUALITY_COLS)].median().rename(columns=QUALITY_COLS)
    out = cov.set_index("SITEVISITID").join(unc).join(med)
    return out.reset_index()


def registration_table(reg: pd.DataFrame, usable: set[str], threshold: float) -> pd.DataFrame:
    """Per visit pair (visit_a, visit_b): median inlier ratio and inliers, and reg_ok_frac."""
    r = reg[(reg["kind"] == "same_quadrat") & (reg["status"] != "ERROR")]
    r = r[r["image_a"].isin(usable) & r["image_b"].isin(usable)]
    r = r.assign(ok=(r["inlier_ratio"] > threshold) & (r["status"] != "FAIL"))
    return (r.groupby(["visit_a", "visit_b"])
            .agg(inlier_ratio=("inlier_ratio", "median"), n_inliers=("n_inliers", "median"),
                 reg_ok_frac=("ok", "mean"), n_photo_pairs=("ok", "size"))
            .reset_index())  # fmt: skip


def pair_table(labels: pd.DataFrame, pred: pd.DataFrame, quality: pd.DataFrame,
               reg: pd.DataFrame, reg_threshold: float, seen: set[str], cfg,
               lap_min: float | None = None) -> tuple:  # fmt: skip
    """(one row per site pair with label, y, gate_ok, features and baseline deltas; gate info).
    ``lap_min``: fixed sharpness threshold of the hard gate (see ``usable_photos``)."""
    usable, info = usable_photos(quality, float(cfg.clip_max), float(cfg.lapvar_quantile),
                                 lap_min)  # fmt: skip
    vt = visit_table(pred, quality, usable, seen, cfg.group).set_index("SITEVISITID")
    rt = registration_table(reg, usable, reg_threshold).set_index(["visit_a", "visit_b"])
    # Baselines: ungated covers, as in reefwatch.change.cover (overlap check only).
    base = pair_deltas(labels, visit_covers(pred, cfg.group, seen), int(cfg.min_photos),
                       int(cfg.min_points))  # fmt: skip
    out = base.copy()
    out["y"] = out["label"].map({"CHANGE": 1, "NO_CHANGE": 0})
    a, b = vt.reindex(out["visit_t0"]), vt.reindex(out["visit_t1"])
    av = lambda col: a[col].to_numpy(dtype=float)  # noqa: E731
    bv = lambda col: b[col].to_numpy(dtype=float)  # noqa: E731
    out["gated_photos_t0"] = np.nan_to_num(av("n_photos")).astype(int)
    out["gated_photos_t1"] = np.nan_to_num(bv("n_photos")).astype(int)
    out["gated_points_t0"] = np.nan_to_num(av("n_points")).astype(int)
    out["gated_points_t1"] = np.nan_to_num(bv("n_points")).astype(int)
    photos_ok = (out[["gated_photos_t0", "gated_photos_t1"]] >= int(cfg.min_photos)).all(1)
    points_ok = (out[["gated_points_t0", "gated_points_t1"]] >= int(cfg.min_points)).all(1)
    out["gate_ok"] = photos_ok & points_ok
    delta = bv("cover_pp") - av("cover_pp")
    se = np.hypot(av("se_pp"), bv("se_pp"))
    out["gated_delta_pp"] = delta
    out["abs_delta"] = np.abs(delta)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["abs_z"] = np.where(se > 0, np.abs(delta) / se, np.nan)
    out["delta_algae"] = bv("algae_pp") - av("algae_pp")
    for f in ("cast", "haze", "lapvar", "lum"):
        out[f"d_{f}"] = np.abs(bv(f) - av(f))
    out["min_lapvar"] = np.fmin(av("lapvar"), bv("lapvar"))
    out["max_clip"] = np.fmax(av("clip"), bv("clip"))
    keys = pd.MultiIndex.from_arrays([out["visit_t0"], out["visit_t1"]])
    r = rt.reindex(keys)
    for f in ("inlier_ratio", "n_inliers", "reg_ok_frac", "n_photo_pairs"):
        out[f] = r[f].to_numpy(dtype=float)
    out["mean_entropy"] = np.fmax(av("mean_entropy"), bv("mean_entropy"))
    out["ood_knn"] = np.fmax(av("ood_knn"), bv("ood_knn"))
    info["reg_threshold"] = float(reg_threshold)
    return out, info
