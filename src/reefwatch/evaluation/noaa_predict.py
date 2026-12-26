"""Score every point of the fetched NOAA photos with finished runs, and check for overlap.

Input: the photo log of ``reefwatch.data.noaa_photos`` (photos with status ``ok``), each photo's
patch file, ``noaa_points.parquet`` for the expert labels, and the run folders.

Output, in ``data/interim/noaa_predictions/``:

- ``<run>.parquet``: one row per point: Image_name, SITEVISITID, point_index, expert (False for
  robot-labelled points), l1 (the label in the NOAA table), patch_status, ``p_<group>`` (the
  run's calibrated probability of each functional group), pred_group (the most likely group),
  entropy (of the group probabilities, in nats: how unsure the model is) and ood_knn (mean
  cosine distance from the patch's embedding to its nearest training patches: how unlike the
  training data it looks). Points whose patch fell outside the photo have no prediction.
- ``ood_bank_<run>.npz``: the embeddings of a fixed random sample of training patches that
  ood_knn is measured against (whole training images, seed 0), so reruns give the same values.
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


def group_entropy(probs: np.ndarray) -> np.ndarray:
    """Entropy (nats) of each row of group probabilities; 0 = certain, log(6) = no idea."""
    p = np.clip(probs, 1e-12, 1.0)
    return -(p * np.log(p)).sum(1)


def predict_points(patches: pd.DataFrame, predictor, calibrator, batch_size: int = 256,
                   workers: int = 2, bank: np.ndarray | None = None,
                   k: int = 10) -> pd.DataFrame:  # fmt: skip
    """``p_<group>``, pred_group, entropy and (with ``bank``) ood_knn for every patch with an
    image; NaN / "" for the rest."""
    from reefwatch.evaluation.predict import knn_distance

    has = patches["jpeg"].notna().to_numpy()
    groups = calibrator.groups
    probs = np.full((len(patches), len(groups)), np.nan)
    ood = np.full(len(patches), np.nan)
    if has.any():
        items = list(patches.loc[has, "jpeg"])
        if bank is None:
            z = predictor.logits(items, batch_size, workers)
        else:
            z, emb = predictor.logits_and_embeddings(items, batch_size, workers)
            ood[has] = knn_distance(emb, bank, k)
        probs[has] = calibrator.group_probs(z)
    out = patches.drop(columns=["jpeg"]).copy()
    for j, g in enumerate(groups):
        out[f"p_{g}"] = probs[:, j]
    best = np.nan_to_num(probs, nan=-1.0).argmax(1)
    out["pred_group"] = np.where(has, np.array(groups)[best], "")
    out["entropy"] = np.where(has, group_entropy(np.nan_to_num(probs, nan=1.0)), np.nan)
    if bank is not None:
        out["ood_knn"] = ood
    return out


def sample_training_patches(table: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Rows of whole training images, in a fixed random order, until at least ``n`` patches."""
    tr = table[table["split"] == "train"]
    images = tr[["source_id", "image_id"]].drop_duplicates()
    images = images.sample(frac=1.0, random_state=seed)
    sizes = tr.groupby(["source_id", "image_id"]).size().reindex(
        pd.MultiIndex.from_frame(images)).to_numpy()  # fmt: skip
    keep = images.iloc[: int(np.searchsorted(np.cumsum(sizes), n)) + 1]
    return tr.merge(keep, on=["source_id", "image_id"])


def ood_bank(table: pd.DataFrame, parts_dir: Path, predictor, cache: Path, n: int,
             seed: int = 0, workers: int = 2) -> np.ndarray:  # fmt: skip
    """Normalised embeddings of a fixed sample of training patches (cached in ``cache``)."""
    from reefwatch.evaluation.predict import normalise

    sample = sample_training_patches(table, n, seed)
    by_image = list(sample.groupby(["source_id", "image_id"], sort=False))
    order = np.concatenate([g.index.to_numpy() for _, g in by_image])
    ids = sample.loc[order, "patch_id"].to_numpy().astype(str)
    if cache.exists():
        with np.load(cache) as f:
            if np.array_equal(f["patch_id"], ids):
                return f["emb"].astype(np.float32)
    jpegs = []
    for (sid, iid), g in by_image:
        path = parts_dir / str(sid) / f"{iid}.parquet"
        part = pd.read_parquet(path, columns=["point_index", "jpeg"]).set_index("point_index")
        jpegs += list(part.loc[g["point_index"], "jpeg"])
    _, emb = predictor.logits_and_embeddings(jpegs, workers=workers)
    emb = normalise(emb).astype(np.float16)  # stored in half precision; returned the same way
    np.savez_compressed(cache, emb=emb, patch_id=ids)  # so a cached rerun gives equal values
    return emb.astype(np.float32)


def main(argv: list[str] | None = None) -> None:
    from reefwatch.evaluation.predict import Calibrator, load_predictor
    from reefwatch.evaluation.test_eval import run_name
    from reefwatch.evaluation.versions import overlap_name, version_of, versioned

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--photos-config", default="configs/noaa_photos.yaml")
    parser.add_argument("--results-config", default="configs/results.yaml")
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml")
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
    man = root / versioned(cfg.paths.manifests, version_of(rcfg))  # this version's training data
    tab = overlap.overlap_table(hashes, overlap.reefnet_images(man),
                                rcfg.test.protocol, int(rcfg.noaa.overlap_max_dist),
                                overlap.reefnet_names(root / cfg.paths.reefnet_csv))  # fmt: skip
    tab.to_csv(out_dir / overlap_name(version_of(rcfg)), index=False)
    log.info("overlap check: %s", json.dumps(overlap.summarise(tab)))

    runs = [Path(r) if Path(r).is_absolute() else root / r
            for r in (args.runs or [rcfg.runs.main, rcfg.runs.baseline])]  # fmt: skip
    models = [(run_name(r), load_predictor(r), Calibrator.from_run(r)) for r in runs]
    banks = {}
    n_bank, k = int(rcfg.noaa.ood_bank_patches), int(rcfg.noaa.ood_k)
    if n_bank > 0:
        from reefwatch.data.datasets import class_names, training_table
        from reefwatch.data.taxonomy import load_taxonomy

        table = training_table(pd.read_parquet(man / "points.parquet"),
                               pd.read_parquet(man / "splits.parquet"), rcfg.test.protocol,
                               class_names(load_taxonomy(args.taxonomy)))  # fmt: skip
        for name, predictor, _ in models:
            banks[name] = ood_bank(table, root / cfg.coralnet.parts, predictor,
                                   out_dir / f"ood_bank_{name}.npz", n_bank,
                                   workers=args.workers)  # fmt: skip
            log.info("%s: out-of-distribution reference of %d training patches", name,
                     len(banks[name]))  # fmt: skip
    results = {name: [] for name, _, _ in models}
    for s in range(0, len(parts), args.chunk):
        patches = attach_labels(read_patches(parts[s : s + args.chunk]), labels)
        for name, predictor, calibrator in models:
            results[name].append(predict_points(patches, predictor, calibrator,
                                                workers=args.workers, bank=banks.get(name),
                                                k=k))  # fmt: skip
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
