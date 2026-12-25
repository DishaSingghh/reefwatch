"""Change calls that need no learning, as the yardstick for the ReefWatch pair model.

All three work on one site pair at a time from the model's cover at both visits (hard coral,
percentage points; ``reefwatch.change.cover``) and use the same 10 pp effect size as the expert
labels. They were fixed before any model output on NOAA pairs was seen.

- ``subtract_count``: classify every point, count cover at both visits, subtract.
  CHANGE if |delta| >= 10 pp, else NO_CHANGE. What a survey team gets today by running a point
  classifier on both surveys.
- ``subtract_prob``: the same on probability-averaged cover.
- ``significance``: the expert label rule applied to the model's points: probability-averaged
  cover with its cluster-robust standard error, CHANGE if |delta| >= 10 pp and the two-sided
  test gives p < alpha, else NO_CHANGE. Accounts for how few photos a visit has, but not for the
  classifier behaving differently at the two visits (other camera, water, light), which is what
  the pair model is for.

All three always decide. Sending a pair to review (REVIEW) is the ReefWatch rule's option; it is
scored here too, so every method fills the same table.

Scoring (``score_calls``) counts, on expert CHANGE pairs: caught (CHANGE call in the expert's
direction), wrong direction, missed (NO_CHANGE call) and sent to review; on expert NO_CHANGE pairs:
false alarms (CHANGE call), correct and sent to review. Rates come with Wilson 95% intervals,
which behave well for the small counts here.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from reefwatch.change.pairs import two_sided_p

CALLS = ("CHANGE", "NO_CHANGE", "REVIEW")


def subtract(delta_pp: np.ndarray, threshold_pp: float = 10.0) -> np.ndarray:
    d = np.asarray(delta_pp, dtype=float)
    return np.where(np.isnan(d), "", np.where(np.abs(d) >= threshold_pp, "CHANGE", "NO_CHANGE"))


def significance(delta_pp: np.ndarray, se_pp: np.ndarray, change_min_pp: float = 10.0,
                 alpha: float = 0.05) -> np.ndarray:  # fmt: skip
    """CHANGE / NO_CHANGE per pair ("" when delta or its SE is missing)."""
    out = []
    for d, se in zip(np.asarray(delta_pp, float), np.asarray(se_pp, float), strict=True):
        if np.isnan(d) or np.isnan(se):
            out.append("")
        elif abs(d) >= change_min_pp and (se == 0 or two_sided_p(d / se) < alpha):
            out.append("CHANGE")
        else:
            out.append("NO_CHANGE")
    return np.array(out, dtype=object)


def baseline_calls(pairs: pd.DataFrame, cfg) -> pd.DataFrame:
    """Columns call_<method> for the three baselines (only for pairs with ``scored``)."""
    out = pairs.copy()
    calls = {
        "subtract_count": subtract(out["count_delta_pp"], cfg.naive_threshold_pp),
        "subtract_prob": subtract(out["prob_delta_pp"], cfg.naive_threshold_pp),
        "significance": significance(
            out["prob_delta_pp"], out["prob_se_delta_pp"], cfg.change_min_pp, cfg.alpha
        ),  # fmt: skip
    }
    for name, c in calls.items():
        out[f"call_{name}"] = np.where(out["scored"], c, "")
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    """Wilson score 95% interval of a proportion k / n."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def score_calls(pairs: pd.DataFrame, call_col: str, model_delta_col: str,
                delta_col: str = "delta_pp") -> dict:  # fmt: skip
    """Outcome counts and rates of one method on the scored CHANGE and NO_CHANGE pairs.

    ``model_delta_col`` is the cover change the method's calls are based on; a CHANGE call on an
    expert CHANGE pair counts as caught only if it points the same way as the expert change.
    """
    p = pairs[pairs["scored"] & pairs["label"].isin(["CHANGE", "NO_CHANGE"])]
    ch, st = p[p["label"] == "CHANGE"], p[p["label"] == "NO_CHANGE"]
    is_change = ch[call_col] == "CHANGE"
    same_dir = np.sign(ch[model_delta_col]) == np.sign(ch[delta_col])
    out = {"n_change_pairs": int(len(ch)), "n_stable_pairs": int(len(st)),
           "caught": int((is_change & same_dir).sum()),
           "wrong_direction": int((is_change & ~same_dir).sum()),
           "missed": int((ch[call_col] == "NO_CHANGE").sum()),
           "change_review": int((ch[call_col] == "REVIEW").sum()),
           "false_alarms": int((st[call_col] == "CHANGE").sum()),
           "stable_correct": int((st[call_col] == "NO_CHANGE").sum()),
           "stable_review": int((st[call_col] == "REVIEW").sum())}  # fmt: skip
    n_ch, n_st = len(ch), len(st)
    out["detection_rate"] = out["caught"] / n_ch if n_ch else float("nan")
    out["detection_rate_ci95"] = wilson(out["caught"], n_ch)
    out["false_alarm_rate"] = out["false_alarms"] / n_st if n_st else float("nan")
    out["false_alarm_rate_ci95"] = wilson(out["false_alarms"], n_st)
    n = n_ch + n_st
    out["review_rate"] = (out["change_review"] + out["stable_review"]) / n if n else float("nan")
    return out


def mcnemar_false_alarms(pairs: pd.DataFrame, call_a: str, call_b: str) -> dict:
    """Exact McNemar test on the stable pairs: do methods a and b raise false alarms on
    different pairs more often than chance would? Only pairs where exactly one of them raised
    an alarm carry information."""
    from scipy.stats import binomtest

    st = pairs[pairs["scored"] & (pairs["label"] == "NO_CHANGE")]
    fa_a, fa_b = st[call_a] == "CHANGE", st[call_b] == "CHANGE"
    only_a, only_b = int((fa_a & ~fa_b).sum()), int((~fa_a & fa_b).sum())
    n = only_a + only_b
    p = binomtest(only_a, n, 0.5).pvalue if n else 1.0
    return {"only_a": only_a, "only_b": only_b, "p_value": float(p)}


METHOD_DELTA = {"subtract_count": "count_delta_pp", "subtract_prob": "prob_delta_pp",
                "significance": "prob_delta_pp"}  # fmt: skip
