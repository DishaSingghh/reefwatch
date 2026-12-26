"""Final score of the trained classifiers on the frozen test split. Meant to run once.

Every choice (model, epochs, probe C, temperature, tau) was made on train / val / cal before
this runs; nothing here is tuned.

1. **Frozen set check.** The SHA-256 of the sorted test image ids must equal the line for the
   protocol in ``data/splits/TEST_HASH.txt``, otherwise the script stops.
2. **Logits.** The test patches are copied to local disk once, then each run's test logits are
   computed and cached in ``<out>/test_logits_<run>.npz`` (a Colab disconnect does not cost a
   second GPU pass).
3. **Scores**, raw and with the run's own calibration:
   - macro recall over coral genera, ReefNet's task (``within``: best genus among genera only)
     and strict (best of all classes, so "coral called algae" is wrong);
   - macro recall over functional groups (L1, "other" left out);
   - NLL and ECE of the probabilities before and after calibration.
4. **Uncertainty.** Points of one image are not independent, so 95% intervals come from a
   bootstrap over test images (2,000 resamples). The two runs are resampled together, so the
   interval of their difference is paired.
5. Writes ``test_results.json`` and ``per_class_recall.csv``. If ``test_results.json`` exists,
   it is printed and nothing is recomputed, unless ``--force`` (logged as a warning).

Run:  python -m reefwatch.evaluation.test_eval --root DIR --patches /content/patches \
          --runs results/convnext_s_official_seed0 results/dinov2_probe_s_official
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from reefwatch.data.datasets import class_names, class_to_l1, export_patches, training_table
from reefwatch.data.splits import hash_ids
from reefwatch.data.taxonomy import load_taxonomy

log = logging.getLogger(__name__)


def check_frozen(splits: pd.DataFrame, protocol: str, hash_file: Path) -> str:
    """Hash of the test image ids; raises if it differs from the frozen one."""
    lines = dict(line.split() for line in hash_file.read_text().splitlines() if line.strip())
    uids = splits.loc[splits[f"split_{protocol}"] == "test", "image_uid"]
    h = hash_ids(uids)
    if lines.get(protocol) != h:
        raise ValueError(f"test set of '{protocol}' does not match {hash_file}: refusing to score")
    return h


def per_image_counts(image: np.ndarray, y: np.ndarray, correct: np.ndarray, n_images: int,
                     n_classes: int) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(points, correct points) per image and class, as (n_images, n_classes) arrays."""
    n = np.zeros((n_images, n_classes))
    c = np.zeros((n_images, n_classes))
    np.add.at(n, (image, y), 1.0)
    np.add.at(c, (image, y), correct.astype(float))
    return n, c


def macro_from_counts(n: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Mean recall over the classes present (n > 0), along the last axis. Same as
    scikit-learn's balanced_accuracy_score on the underlying points."""
    present = n > 0
    recall = np.divide(c, n, out=np.zeros_like(c), where=present)
    with np.errstate(invalid="ignore", divide="ignore"):  # a resample with no such points: NaN
        return recall.sum(-1) / present.sum(-1)


def score_points(y: np.ndarray, decision: np.ndarray, names: list[str]) -> dict:
    """Per-point outcomes of one run for the three macro recalls.

    ``decision`` is the (n, n_classes) score used for the point's decision. Returns for each
    metric: mask of points it uses, class index of each point, and whether each was right.
    """
    names_arr = np.array(names)
    l1 = np.array(class_to_l1(names))
    groups = [g for g in dict.fromkeys(l1) if g != "other"]
    gidx = {g: i for i, g in enumerate(groups)}
    is_l2 = np.char.startswith(names_arr[y].astype(str), "L2:")
    genus_cols = np.flatnonzero(np.char.startswith(names_arr.astype(str), "L2:"))
    pred = decision.argmax(1)
    within = genus_cols[decision[:, genus_cols].argmax(1)]
    keep_l1 = l1[y] != "other"
    return {
        "macro_recall_l2_within": (is_l2, y, within == y),
        "macro_recall_l2": (is_l2, y, pred == y),
        "macro_recall_l1": (
            keep_l1,
            np.array([gidx.get(g, -1) for g in l1[y]]),
            l1[pred] == l1[y],
        ),
    }


def bootstrap_weights(n_images: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_images) counts: how often each image is drawn in each resample."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_images, np.full(n_images, 1.0 / n_images), size=n_boot)


def metric_draws(outcomes: dict, image: np.ndarray, n_images: int, w: np.ndarray) -> dict:
    """Point value and bootstrap draws of every metric in ``outcomes``."""
    out = {}
    for name, (mask, cls, correct) in outcomes.items():
        k = int(cls[mask].max()) + 1 if mask.any() else 1
        n, c = per_image_counts(image[mask], cls[mask], correct[mask], n_images, k)
        point = float(macro_from_counts(n.sum(0), c.sum(0)))
        draws = macro_from_counts(w @ n, w @ c)
        out[name] = (point, draws)
    return out


def interval(draws: np.ndarray) -> list[float]:
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return [float(lo), float(hi)]


def evaluate(logits: dict[str, np.ndarray], calibrators: dict, y: np.ndarray,
             image: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:  # fmt: skip
    """Scores with 95% bootstrap intervals for every run, and paired differences (first run
    minus each other run) on the same resamples."""
    from scipy.special import softmax

    from reefwatch.models.calibrate import ece, nll, prior_correct

    n_images = int(image.max()) + 1
    w = bootstrap_weights(n_images, n_boot, seed)
    results, draws = {}, {}
    for run, z in logits.items():
        cal = calibrators[run]
        res = {"n_points": int(len(y)), "n_images": n_images}
        for variant, decision in (("raw", z), ("adjusted", cal.adjusted(z))):
            d = metric_draws(score_points(y, decision, cal.names), image, n_images, w)
            for metric, (point, dr) in d.items():
                res[f"{metric}_{variant}"] = {"value": point, "ci95": interval(dr)}
                draws[(run, f"{metric}_{variant}")] = dr
        zc = prior_correct(z, cal.pi, cal.pi_s)
        res["nll_raw"], res["nll_calibrated"] = nll(z, y), nll(zc, y, cal.temperature)
        res["ece_raw"] = ece(softmax(z, axis=1), y)
        res["ece_calibrated"] = ece(softmax(zc / cal.temperature, axis=1), y)
        results[run] = res
    runs = list(logits)
    diffs = {}
    for other in runs[1:]:
        key = f"{runs[0]} - {other}"
        diffs[key] = {}
        for (run, metric), dr in draws.items():
            if run != runs[0]:
                continue
            point = results[runs[0]][metric]["value"] - results[other][metric]["value"]
            d = dr - draws[(other, metric)]
            diffs[key][metric] = {"value": point, "ci95": interval(d),
                                  "share_of_resamples_above_0": float(np.mean(d > 0))}  # fmt: skip
    return {"runs": results, "differences": diffs, "bootstrap": {"n": n_boot, "seed": seed,
                                                                 "unit": "image"}}  # fmt: skip


def per_class_recall(
    logits: dict, calibrators: dict, y: np.ndarray, names: list[str]
) -> pd.DataFrame:
    """Recall per class (adjusted decision) for every run, with the class's test count."""
    rows = []
    for run, z in logits.items():
        pred = calibrators[run].adjusted(z).argmax(1)
        for k, name in enumerate(names):
            m = y == k
            if m.any():
                rows.append({"run": run, "class": name, "n_test": int(m.sum()),
                             "recall": float((pred[m] == k).mean())})  # fmt: skip
    return pd.DataFrame(rows)


def run_name(run: str | Path) -> str:
    return Path(run).name


def main(argv: list[str] | None = None) -> None:
    from reefwatch.evaluation.predict import Calibrator, load_predictor
    from reefwatch.evaluation.versions import version_of, versioned

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--results-config", default="configs/results.yaml")
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml")
    parser.add_argument("--root", default=None, help="data root, e.g. a Google Drive folder")
    parser.add_argument("--patches", required=True, help="local folder for the test JPEGs")
    parser.add_argument("--runs", nargs="*", default=None, help="run folders (default: config)")
    parser.add_argument("--hash-file", default="data/splits/TEST_HASH.txt")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--force", action="store_true", help="score again although done before")
    args = parser.parse_args(argv)

    cfg = OmegaConf.load(args.config)
    rcfg = OmegaConf.load(args.results_config)
    root = Path(args.root or cfg.paths.root)
    out = root / versioned(rcfg.test.out, version_of(rcfg))
    result_file = out / "test_results.json"
    if result_file.exists() and not args.force:
        log.info("test set already scored; stored result (use --force to score again):")
        print(result_file.read_text())
        return
    if result_file.exists():
        log.warning("--force: scoring the test set AGAIN. Record why in docs/DECISIONS.md.")
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(r) if Path(r).is_absolute() else root / r
            for r in (args.runs or [rcfg.runs.main, rcfg.runs.baseline])]  # fmt: skip

    protocol = rcfg.test.protocol
    # A later version reads its own manifests; its test set must still match version 1's frozen
    # hash (--hash-file defaults to the committed data/splits/TEST_HASH.txt).
    man = root / versioned(cfg.paths.manifests, version_of(rcfg))
    splits = pd.read_parquet(man / "splits.parquet")
    h = check_frozen(splits, protocol, Path(args.hash_file))
    log.info("test set matches the frozen hash %s...", h[:12])
    names = class_names(load_taxonomy(args.taxonomy))
    table = training_table(pd.read_parquet(man / "points.parquet"), splits, protocol, names)
    table = table[table["split"] == "test"].reset_index(drop=True)
    log.info("test: %d points in %d images", len(table),
             table[["source_id", "image_id"]].drop_duplicates().shape[0])  # fmt: skip
    n = export_patches(table, root / cfg.coralnet.parts, Path(args.patches), workers=16)
    log.info("copied %d test patch files to %s", n, args.patches)
    paths = [str(Path(args.patches) / p) for p in table["path"]]
    y = table["label"].to_numpy()
    image = table.groupby(["source_id", "image_id"], sort=False).ngroup().to_numpy()

    logits, calibrators = {}, {}
    for run in runs:
        name = run_name(run)
        cache = out / f"test_logits_{name}.npz"
        ids = table["patch_id"].to_numpy().astype(str)
        z = None
        if cache.exists():
            with np.load(cache) as f:
                if np.array_equal(f["patch_id"], ids):
                    z = f["logits"]
                    log.info("%s: reusing cached test logits", name)
        if z is None:
            log.info("%s: computing test logits", name)
            z = load_predictor(run).logits(paths, workers=args.workers)
            np.savez_compressed(cache, logits=z, labels=y, patch_id=ids)
        logits[name], calibrators[name] = z, Calibrator.from_run(run)
        if calibrators[name].names != names:
            raise ValueError(f"{name}: class list differs from configs/taxonomy.yaml")

    res = evaluate(logits, calibrators, y, image, int(rcfg.test.bootstrap), int(rcfg.test.seed))
    res["test_hash"] = h
    res["protocol"] = protocol
    per_class_recall(logits, calibrators, y, names).to_csv(out / "per_class_recall.csv",
                                                           index=False)  # fmt: skip
    result_file.write_text(json.dumps(res, indent=1))
    print(summary_table(res).to_string())
    log.info("wrote %s", result_file)


def summary_table(res: dict) -> pd.DataFrame:
    """One row per run and metric: value and 95% interval, rounded for reading."""
    rows = []
    for run, r in res["runs"].items():
        for metric, v in r.items():
            if isinstance(v, dict):
                rows.append({"run": run, "metric": metric, "value": round(v["value"], 3),
                             "ci95": f"{v['ci95'][0]:.3f}-{v['ci95'][1]:.3f}"})  # fmt: skip
            elif metric.startswith(("nll", "ece")):
                rows.append({"run": run, "metric": metric, "value": round(v, 4), "ci95": ""})
    for key, d in res["differences"].items():
        for metric, v in d.items():
            rows.append({"run": key, "metric": metric, "value": round(v["value"], 3),
                         "ci95": f"{v['ci95'][0]:.3f}-{v['ci95'][1]:.3f}"})  # fmt: skip
    return pd.DataFrame(rows).set_index(["run", "metric"])


if __name__ == "__main__":
    main()
