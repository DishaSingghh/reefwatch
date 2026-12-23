"""Turn a trained classifier's logits into honest probabilities and a balanced decision rule.

One model, two uses (guide Part 3.4 and Part 6.2):

- **Cover estimates** need calibrated probabilities. The model was trained with a square-root
  sampler, so it saw class k with probability pi_s(k) ~ sqrt(n_k) instead of the real
  pi(k) ~ n_k. Adding log(pi(k) / pi_s(k)) to each logit undoes that shift. Then one temperature
  T (fitted on **cal** by minimising negative log-likelihood) softens or sharpens the
  probabilities without changing any prediction.
- **Macro recall** (the benchmark) rewards predicting rare classes more often. Logit adjustment
  subtracts tau * log pi(k) from the logits; tau is chosen on **val**.

Nothing here reads the test split.

Run:  python -m reefwatch.models.calibrate --run results/convnext_s_official_seed0
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from reefwatch.models.train import macro_recalls

log = logging.getLogger(__name__)


def priors(train_counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(true prior pi ~ n_k, sampler prior pi_s ~ sqrt(n_k)). Classes with no training points
    get a tiny share so their log stays finite."""
    n = np.asarray(train_counts, dtype=float)
    n = np.where(n > 0, n, 0.5)
    pi, pi_s = n / n.sum(), np.sqrt(n) / np.sqrt(n).sum()
    return pi, pi_s


def prior_correct(logits: np.ndarray, pi: np.ndarray, pi_s: np.ndarray) -> np.ndarray:
    """Logits as if trained under the true prior: z_k + log(pi_k / pi_s_k)."""
    return logits + np.log(pi / pi_s)


def nll(logits: np.ndarray, y: np.ndarray, t: float = 1.0) -> float:
    """Mean negative log-likelihood of the true class at temperature t."""
    return float(-log_softmax(logits / t, axis=1)[np.arange(len(y)), y].mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature T > 0 minimising NLL. Searched over log T, so T stays positive."""
    res = minimize_scalar(lambda lt: nll(logits, y, float(np.exp(lt))), bounds=(-3, 3),
                          method="bounded")  # fmt: skip
    return float(np.exp(res.x))


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: average |confidence - accuracy| over equal-width confidence
    bins, weighted by how many points fall in each bin."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def choose_tau(
    logits, y, pi, names, grid=None, metric: str = "macro_recall_l2"
) -> tuple[float, dict]:
    """tau from ``grid`` with the best ``metric`` on these (val) logits. Returns (tau, scores)."""
    grid = np.round(np.arange(-0.5, 2.01, 0.25), 2) if grid is None else grid
    scores = {}
    for tau in grid:
        pred = (logits - tau * np.log(pi)).argmax(1)
        scores[float(tau)] = macro_recalls(y, pred, names).get(metric, float("nan"))
    best = max(scores, key=lambda t: (scores[t], -abs(t)))  # ties: the smaller adjustment
    return best, scores


def calibrate_run(run: Path) -> dict:
    """Fit T on cal and tau on val for one training run; write calibration.json."""
    summary = json.loads((run / "summary.json").read_text())
    names = summary["classes"]
    pi, pi_s = priors(np.array(summary["train_class_counts"]))
    if summary.get("sampler") == "none":  # trained on the real class shares: nothing to undo
        pi_s = pi
    val, cal = np.load(run / "logits_val.npz"), np.load(run / "logits_cal.npz")

    z_cal = prior_correct(cal["logits"], pi, pi_s)
    t = fit_temperature(z_cal, cal["labels"])
    out = {"temperature": t}
    for name, d in (("cal", cal), ("val", val)):
        z = prior_correct(d["logits"], pi, pi_s)
        y = d["labels"]
        out[name] = {
            "n": int(len(y)),
            "nll_raw": nll(d["logits"], y),
            "nll_calibrated": nll(z, y, t),
            "ece_raw": ece(softmax(d["logits"], axis=1), y),
            "ece_calibrated": ece(softmax(z / t, axis=1), y),
        }
    tau, scores = choose_tau(val["logits"], val["labels"], pi, names)
    adjusted = val["logits"] - tau * np.log(pi)
    out["logit_adjustment"] = {
        "tau": tau,
        "val_macro_recall_l2_by_tau": scores,
        "val_metrics_raw": macro_recalls(
            val["labels"], val["logits"].argmax(1), names, val["logits"]
        ),
        "val_metrics_adjusted": macro_recalls(val["labels"], adjusted.argmax(1), names, adjusted),
    }
    (run / "calibration.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="training output folder")
    args = parser.parse_args(argv)
    out = calibrate_run(Path(args.run))
    log.info("temperature %.3f, tau %.2f", out["temperature"], out["logit_adjustment"]["tau"])
    for name in ("cal", "val"):
        log.info("%s: %s", name, {k: round(v, 4) for k, v in out[name].items()})
    log.info("val raw:      %s", out["logit_adjustment"]["val_metrics_raw"])
    log.info("val adjusted: %s", out["logit_adjustment"]["val_metrics_adjusted"])


if __name__ == "__main__":
    main()
