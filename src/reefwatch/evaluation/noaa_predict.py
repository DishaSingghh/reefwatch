"""Score every point of the fetched NOAA photos with finished runs, and check for overlap.

Input: the photo log of ``reefwatch.data.noaa_photos`` (photos with status ``ok``), each photo's
patch file, ``noaa_points.parquet`` for the expert labels, and the run folders.

Output, in ``data/interim/noaa_predictions/``:

- ``<run>.parquet``: one row per point: Image_name, SITEVISITID, point_index, expert (False for
  robot-labelled points), l1 (the label in the NOAA table), patch_status, ``p_<group>`` (the
  run's calibrated probability of each functional group) and pred_group (the most likely
  group). Points whose patch fell outside the photo have no prediction.
- ``overlap.csv``: the overlap check of every photo (see ``reefwatch.evaluation.overlap``).

Point order: the fetcher numbered the points of each photo in the order of
``noaa_points.parquet``; the same numbering is rebuilt here and checked against the pixel
position stored with every patch, so a label can never be attached to the wrong patch.

Run:  python -m reefwatch.evaluation.noaa_predict --root /content/drive/MyDrive/reefwatch
"""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from reefwatch.evaluation import overlap

log = logging.getLogger(__name__)
PATCH_COLUMNS = ["Image_name", "SITEVISITID", "point_index", "Row", "Column", "expert",
                 "patch_status", "jpeg"]  # fmt: skip


def label_points(points: pd.DataFrame) -> pd.DataFrame:
    """Expert table with the fetcher's point_index (position of the point within its photo)."""
    pts = points[["Image_name", "SITEVISITID", "x_pos", "y_pos", "l1", "expert"]].copy()
    pts["point_index"] = pts.groupby("Image_name", sort=False).cumcount()
    return pts


def attach_labels(patches: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Patches joined to their NOAA label; raises if any position disagrees."""
    lab = labels.drop(columns=["SITEVISITID", "expert"])
    m = patches.merge(lab, on=["Image_name", "point_index"], how="left", validate="one_to_one")
    if m["x_pos"].isna().any():
        raise ValueError(f"{int(m['x_pos'].isna().sum())} patches have no label row")
    off = (m["x_pos"] != m["Column"]) | (m["y_pos"] != m["Row"])
    if off.any():
        raise ValueError(f"{int(off.sum())} patches sit at a different position than their label")
    return m.drop(columns=["x_pos", "y_pos"])


def read_patches(paths: list[Path], workers: int = 16) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        parts = list(pool.map(lambda p: pd.read_parquet(p, columns=PATCH_COLUMNS), paths))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=PATCH_COLUMNS)


def predict_points(patches: pd.DataFrame, predictor, calibrator, batch_size: int = 256,
                   workers: int = 2) -> pd.DataFrame:  # fmt: skip
    """``p_<group>`` and pred_group for every patch with an image; NaN / "" for the rest."""
    has = patches["jpeg"].notna().to_numpy()
    groups = calibrator.groups
    probs = np.full((len(patches), len(groups)), np.nan)
    if has.any():
        z = predictor.logits(list(patches.loc[has, "jpeg"]), batch_size, workers)
        probs[has] = calibrator.group_probs(z)
    out = patches.drop(columns=["jpeg"]).copy()
    for k, g in enumerate(groups):
        out[f"p_{g}"] = probs[:, k]
    best = np.nan_to_num(probs, nan=-1.0).argmax(1)
    out["pred_group"] = np.where(has, np.array(groups)[best], "")
    return out


def main(argv: list[str] | None = None) -> None:
    from reefwatch.evaluation.predict import Calibrator, load_predictor
    from reefwatch.evaluation.test_eval import run_name

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--photos-config", default="configs/noaa_photos.yaml")
    parser.add_argument("--results-config", default="configs/results.yaml")
    parser.add_argument("--root", default=None, help="data root, e.g. a Google Drive folder")
    parser.add_argument("--runs", nargs="*", default=None, help="run folders (default: config)")
    parser.add_argument("--chunk", type=int, default=500, help="photos read at a time")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)

    cfg = OmegaConf.load(args.config)
    pcfg = OmegaConf.load(args.photos_config)
    rcfg = OmegaConf.load(args.results_config)
    root = Path(args.root or cfg.paths.root)
    out_dir = root / rcfg.noaa.predictions
    out_dir.mkdir(parents=True, exist_ok=True)

    points = pd.read_parquet(root / pcfg.paths.interim / pcfg.paths.points)
    labels = label_points(points)
    visit_of = points.groupby("Image_name")["SITEVISITID"].first()
    plog = pd.read_csv(root / pcfg.paths.log, dtype=str)
    photos = plog.loc[plog["status"] == "ok", "Image_name"].drop_duplicates()
    photos = photos[photos.isin(visit_of.index)].reset_index(drop=True)
    visits = photos.map(visit_of).astype(str)
    stems = photos.map(lambda n: Path(n).stem)
    parts = [root / pcfg.paths.parts / v / f"{s}.parquet" for v, s in zip(visits, stems,
                                                                          strict=True)]  # fmt: skip
    log.info("%d photos with status ok", len(photos))

    # Overlap check first: a photo seen in training is flagged before any score is made.
    images = [root / pcfg.paths.images / v / f"{s}.jpg" for v, s in zip(visits, stems, strict=True)]
    hashes = overlap.noaa_phashes(photos, pd.Series(images))
    tab = overlap.overlap_table(hashes, overlap.reefnet_images(root / cfg.paths.manifests),
                                rcfg.test.protocol, int(rcfg.noaa.overlap_max_dist),
                                overlap.reefnet_names(root / cfg.paths.reefnet_csv))  # fmt: skip
    tab.to_csv(out_dir / "overlap.csv", index=False)
    log.info("overlap check: %s", json.dumps(overlap.summarise(tab)))

    runs = [Path(r) if Path(r).is_absolute() else root / r
            for r in (args.runs or [rcfg.runs.main, rcfg.runs.baseline])]  # fmt: skip
    models = [(run_name(r), load_predictor(r), Calibrator.from_run(r)) for r in runs]
    results = {name: [] for name, _, _ in models}
    for s in range(0, len(parts), args.chunk):
        patches = attach_labels(read_patches(parts[s : s + args.chunk]), labels)
        for name, predictor, calibrator in models:
            results[name].append(predict_points(patches, predictor, calibrator,
                                                workers=args.workers))  # fmt: skip
        log.info("%d/%d photos scored", min(s + args.chunk, len(parts)), len(parts))
    for name, frames in results.items():
        df = pd.concat(frames, ignore_index=True)
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        ok = df["pred_group"] != ""
        n_expert = int((ok & df["expert"].astype(bool)).sum())
        log.info("%s: %d points scored (%d expert); wrote %s", name, int(ok.sum()), n_expert,
                 out_dir / f"{name}.parquet")  # fmt: skip


if __name__ == "__main__":
    main()
