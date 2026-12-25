"""Cover per site visit, from expert labels and from a model, on the same points.

Three estimates of a group's cover (default hard coral), each in percentage points (0-100) with
a cluster-robust standard error (photos as clusters, see ``reefwatch.change.pairs``):

- ``expert``: share of expert points labelled with the group (the reference);
- ``prob``: mean of the model's calibrated probability of the group over the same points.
  Averaging probabilities instead of counting decisions keeps a model that is unsure between
  two groups from rounding every such point the same way, which biases counted cover;
- ``count``: share of points whose most likely group is the group (classify, then count).

The ratio-estimator variance works unchanged for fractional "hits" (probabilities):

    p = sum(h_i) / sum(n_i),   Var(p) = m / (m - 1) * sum((h_i - p n_i)^2) / (sum n_i)^2

where h_i is the summed hits of photo i (counts or probabilities) and n_i its points.

Only expert points are used, so the model is scored on exactly the points the labels come from
(robot-labelled points are skipped). Photos flagged ``seen`` by the overlap check are left out.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

ESTIMATES = ("expert", "prob", "count")


def ratio_cover(df: pd.DataFrame, hit: str, by: str = "SITEVISITID",
                photo: str = "Image_name") -> pd.DataFrame:  # fmt: skip
    """Cover (pp) and cluster-robust SE (pp) of column ``hit`` per ``by``, photos as clusters."""
    per_photo = df.groupby([by, photo])[hit].agg(h="sum", n="size").reset_index()
    rows = []
    for key, g in per_photo.groupby(by):
        h, n, m = g["h"].to_numpy(float), g["n"].to_numpy(float), len(g)
        p = h.sum() / n.sum()
        var = m / (m - 1) * ((h - p * n) ** 2).sum() / n.sum() ** 2 if m > 1 else np.nan
        rows.append({by: key, "n_points": int(n.sum()), "n_photos": m, "cover_pp": 100 * p,
                     "se_pp": 100 * math.sqrt(var) if m > 1 else np.nan})  # fmt: skip
    return pd.DataFrame(rows, columns=[by, "n_points", "n_photos", "cover_pp", "se_pp"])


def scored_points(pred: pd.DataFrame, seen: set[str] | None = None) -> pd.DataFrame:
    """Expert points with a model prediction and an L1 label, minus photos seen in training."""
    ok = pred["expert"].astype(bool) & (pred["pred_group"] != "") & pred["l1"].notna()
    if seen:
        ok &= ~pred["Image_name"].isin(seen)
    return pred[ok]


def visit_covers(pred: pd.DataFrame, group: str = "hard_coral",
                 seen: set[str] | None = None) -> pd.DataFrame:  # fmt: skip
    """One row per visit: n_points, n_photos, and cover_pp / se_pp for each estimate."""
    pts = scored_points(pred, seen).assign(
        expert_hit=lambda d: (d["l1"] == group).astype(float),
        prob_hit=lambda d: d[f"p_{group}"].astype(float),
        count_hit=lambda d: (d["pred_group"] == group).astype(float),
    )
    out = None
    for est in ESTIMATES:
        c = ratio_cover(pts, f"{est}_hit").rename(
            columns={"cover_pp": f"cover_{est}_pp", "se_pp": f"se_{est}_pp"}
        )
        out = c if out is None else out.merge(c.drop(columns=["n_points", "n_photos"]),
                                              on="SITEVISITID")  # fmt: skip
    return out


def pair_deltas(labels: pd.DataFrame, covers: pd.DataFrame, min_photos: int = 10,
                min_points: int = 100) -> pd.DataFrame:  # fmt: skip
    """Expert labels with the model's cover change per estimate, for every site pair.

    ``scored`` is False when either visit has fewer scored photos or points than required
    (missing photos, photos left out by the overlap check); such pairs get no decision.
    """
    c = covers.set_index("SITEVISITID")
    out = labels.copy()
    for t in ("t0", "t1"):
        v = c.reindex(out[f"visit_{t}"])
        out[f"scored_photos_{t}"] = v["n_photos"].fillna(0).astype(int).to_numpy()
        out[f"scored_points_{t}"] = v["n_points"].fillna(0).astype(int).to_numpy()
        for est in ESTIMATES:
            out[f"{est}_cover_{t}_pp"] = v[f"cover_{est}_pp"].to_numpy()
            out[f"{est}_se_{t}_pp"] = v[f"se_{est}_pp"].to_numpy()
    for est in ESTIMATES:
        out[f"{est}_delta_pp"] = out[f"{est}_cover_t1_pp"] - out[f"{est}_cover_t0_pp"]
        out[f"{est}_se_delta_pp"] = np.hypot(out[f"{est}_se_t0_pp"], out[f"{est}_se_t1_pp"])
    out["scored"] = (
        (out["scored_photos_t0"] >= min_photos) & (out["scored_photos_t1"] >= min_photos)
        & (out["scored_points_t0"] >= min_points) & (out["scored_points_t1"] >= min_points)
    )  # fmt: skip
    return out
