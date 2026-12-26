"""Set the strength of the stress test's colour families from real NOAA surveys (no labels).

The water presets in ``configs/perturb.yaml`` are illustrative design values, so their levels
are calibrated before the stress test runs (DECISIONS 2026-12-23): levels 1, 3 and 5 move a
survey's colour as far as the 60th, 80th and 95th percentile of how far real NOAA surveys lie
from the typical one.

Colour of a photo: ``(ln r_rg, ln r_bg)``, the log red/green and blue/green ratios of mean
linear light (the quality features ``r_rg``, ``r_bg``). Colour of a visit: the median over its
photos. Logs make the distance scale-free: a water slab multiplies each channel.

1. Real spread: distance of every visit's colour from the median visit colour (all NOAA visits
   with at least ``min_photos`` photos). Targets = its percentiles.
2. Shift of a family at strength s: for each visit, the distance between its colour after and
   before the change; the median over the visits that the stress test degrades.
3. Strength per level: the smallest s whose median shift reaches the target.

Water acts on mean linear light as on each pixel (``m' = m exp(-beta_D dz) + B_inf (1 -
exp(-beta_B dz))``; the rare clipping of the brightest pixels and 8-bit rounding are ignored), so
the shift is computed from each photo's mean linear RGB.
The light-spectrum family scales red and blue by fixed gains, which moves the colour by exactly
``(ln g_r, ln g_b)``; its gains keep the configured direction (less red, more blue) and get the
target length. Levels 2 and 4, which this stress test does not run, are filled in between.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WATER = ("water_clear", "water_turbid")


def photo_colour(r_rg, r_bg) -> np.ndarray:
    """(n, 2) colour coordinates ln r_rg, ln r_bg."""
    return np.c_[np.log(np.asarray(r_rg, float)), np.log(np.asarray(r_bg, float))]


def visit_medians(colour: np.ndarray, visits) -> tuple[np.ndarray, np.ndarray]:
    """(visit ids, (n_visits, 2) median colour of each visit's photos)."""
    v = np.asarray(visits)
    ids = np.unique(v)
    return ids, np.array([np.median(colour[v == i], axis=0) for i in ids])


def spread_targets(quality: pd.DataFrame, visit_of: pd.Series, quantiles=(0.6, 0.8, 0.95),
                   min_photos: int = 10) -> dict:  # fmt: skip
    """Distances of real visit colours from the median visit colour, and their percentiles."""
    q = quality.dropna(subset=["r_rg", "r_bg"])
    q = q[(q["r_rg"] > 0) & (q["r_bg"] > 0)]
    q = q.assign(visit=q["Image_name"].map(visit_of)).dropna(subset=["visit"])
    counts = q["visit"].value_counts()
    q = q[q["visit"].isin(counts.index[counts >= min_photos])]
    _, med = visit_medians(photo_colour(q["r_rg"], q["r_bg"]), q["visit"].to_numpy())
    centre = np.median(med, axis=0)
    dist = np.linalg.norm(med - centre, axis=1)
    return {"visits": int(len(med)), "photos": int(len(q)), "centre": centre.tolist(),
            "quantiles": [float(x) for x in quantiles],
            "targets": [float(np.quantile(dist, x)) for x in quantiles],
            "distance_median": float(np.median(dist)) if len(dist) else float("nan"),
            "distance_max": float(dist.max()) if len(dist) else float("nan")}  # fmt: skip


def water_means(means: np.ndarray, dz: float, preset: dict) -> np.ndarray:
    """Mean linear RGB of each photo (n, 3) after ``dz`` metres of extra water."""
    t_d = np.exp(-np.asarray(preset["beta_d"], float) * dz)
    t_b = np.exp(-np.asarray(preset["beta_b"], float) * dz)
    return means * t_d + np.asarray(preset["b_inf"], float) * (1.0 - t_b)


def colour_of_means(means: np.ndarray) -> np.ndarray:
    g = np.maximum(means[:, 1], 1e-9)
    return photo_colour(np.maximum(means[:, 0], 1e-9) / g, np.maximum(means[:, 2], 1e-9) / g)


def median_shift(means: np.ndarray, visits, change) -> float:
    """Median over visits of how far ``change`` (means -> means) moves the visit's colour."""
    ids, before = visit_medians(colour_of_means(means), visits)
    _, after = visit_medians(colour_of_means(change(means)), visits)
    return float(np.median(np.linalg.norm(after - before, axis=1)))


def solve_dz(means: np.ndarray, visits, preset: dict, target: float, max_dz: float = 30.0,
             tol: float = 1e-4) -> tuple[float, bool]:  # fmt: skip
    """Smallest water thickness (m) whose median shift reaches ``target``, and whether it does
    within ``max_dz`` (backscatter makes the colour saturate)."""

    def shift(dz):
        return median_shift(means, visits, lambda m: water_means(m, dz, preset))

    grid = np.linspace(0.0, max_dz, 121)
    vals = np.array([shift(d) for d in grid])
    above = np.flatnonzero(vals >= target)
    if not len(above):
        return float(max_dz), False
    hi = grid[above[0]]
    lo = grid[above[0] - 1] if above[0] > 0 else 0.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if shift(mid) < target else (lo, mid)
    return float(hi), True


def _fill(levels135: list[float], geometric: bool) -> list[float]:
    """Five levels from levels 1, 3 and 5 (2 and 4 in between, not run by the stress test)."""
    a, c, e = levels135
    mid = (lambda x, y: float(np.sqrt(x * y))) if geometric else (lambda x, y: (x + y) / 2)
    return [a, mid(a, c), c, mid(c, e), e]


def calibrate(means: np.ndarray, visits, targets: list[float], pcfg: dict,
              max_dz: float = 30.0) -> dict:  # fmt: skip
    """Calibrated levels: ``{"water_clear": {"dz_m": [...5], "reached": [...3]}, ...,
    "illum_spectrum": {"gain_rb": [[g_r, g_b] x 5]}}`` for targets of levels 1, 3, 5."""
    out = {}
    for fam in WATER:
        preset = pcfg["water"][pcfg["families"][fam]["preset"]]
        solved = [solve_dz(means, visits, preset, t, max_dz) for t in targets]
        shifts = [median_shift(means, visits, lambda m, d=d, w=preset: water_means(m, d, w))
                  for d, _ in solved]  # fmt: skip
        out[fam] = {"dz_m": _fill([d for d, _ in solved], geometric=True),
                    "reached": [ok for _, ok in solved], "shift": shifts}  # fmt: skip
    g5 = np.log(np.asarray(pcfg["families"]["illum_spectrum"]["gain_rb"][-1], float))
    u = g5 / np.linalg.norm(g5)
    lengths = _fill(list(targets), geometric=False)
    out["illum_spectrum"] = {"gain_rb": [[float(x) for x in np.exp(t * u)] for t in lengths],
                             "direction": u.tolist()}  # fmt: skip
    return out


def apply(pcfg: dict, levels: dict) -> dict:
    """A copy of the perturbation config with the calibrated levels in place."""
    import copy

    cfg = copy.deepcopy(pcfg)
    for fam in WATER:
        cfg["families"][fam]["dz_m"] = list(levels[fam]["dz_m"])
    gains = levels["illum_spectrum"]["gain_rb"]
    cfg["families"]["illum_spectrum"]["gain_rb"] = [list(g) for g in gains]
    return cfg
