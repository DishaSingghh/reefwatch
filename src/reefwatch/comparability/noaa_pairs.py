"""Image quality and registration for the NOAA photos of the labelled site pairs.

Works on the 1024 px copies kept by ``reefwatch.data.noaa_photos``.

1. ``quality``: the quality features (``reefwatch.comparability.quality``) of every fetched
   photo -> ``data/interim/noaa_quality.parquet``.
2. ``register``: ORB + MAGSAC++ registration (``reefwatch.comparability.registration``) of two
   kinds of photo pairs -> ``data/interim/noaa_registration.parquet``:
   - ``same_quadrat``: the same quadrat (site / replicate / photo number) at the two visits of a
     labelled site pair. NOAA re-lays the tape from a permanent stake each visit, so these frames
     are close but not identical, and real change also changes texture.
   - ``negative``: two different quadrats of the same visit, at least ``neg_min_gap`` photo
     numbers apart (up to ``neg_per_visit`` per visit, seed 0). They never show the same reef,
     so they are the negative control of guide 4.3: the inlier-ratio threshold is the value that
     rejects 95% of them.
3. ``summary``: that threshold, and how the same-quadrat pairs fare under the starting and the
   calibrated thresholds.

Both steps are resumable: finished photos and pairs are skipped on a rerun.

Run:  python -m reefwatch.comparability.noaa_pairs --root DIR --step quality|register|summary
"""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from reefwatch.comparability.registration import inlier_ratio_threshold

log = logging.getLogger(__name__)
REG_FIELDS = ["n_matches", "n_inliers", "inlier_ratio", "scale", "overlap", "status"]


def read_rgb(path: str | Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def photo_table(points: pd.DataFrame, photo_log: pd.DataFrame, images_dir: Path) -> pd.DataFrame:
    """One row per fetched photo: Image_name, SITEVISITID, quadrat_id, PHOTOID, path."""
    ok = set(photo_log.loc[photo_log["status"] == "ok", "Image_name"])
    ph = (points[points["Image_name"].isin(ok)]
          .groupby("Image_name", sort=False)
          .agg(SITEVISITID=("SITEVISITID", "first"), quadrat_id=("quadrat_id", "first"),
               replicate=("replicate", "first"), PHOTOID=("PHOTOID", "first"))
          .reset_index())  # fmt: skip
    ph["path"] = [str(images_dir / str(v) / f"{Path(n).stem}.jpg")
                  for n, v in zip(ph["Image_name"], ph["SITEVISITID"], strict=True)]  # fmt: skip
    return ph


def same_quadrat_pairs(photos: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Photo pairs of the same quadrat at the two visits of every CHANGE / NO_CHANGE pair."""
    lab = labels[labels["label"].isin(["CHANGE", "NO_CHANGE"])]
    ph = photos.dropna(subset=["quadrat_id"])
    rows = []
    for r in lab.itertuples(index=False):
        a = ph[ph["SITEVISITID"] == r.visit_t0].set_index("quadrat_id")
        b = ph[ph["SITEVISITID"] == r.visit_t1].set_index("quadrat_id")
        for q in a.index.intersection(b.index).unique():
            pa, pb = a.loc[[q]].iloc[0], b.loc[[q]].iloc[0]
            rows.append({"kind": "same_quadrat", "visit_a": r.visit_t0, "visit_b": r.visit_t1,
                         "image_a": pa["Image_name"], "image_b": pb["Image_name"],
                         "path_a": pa["path"], "path_b": pb["path"], "quadrat_id": q})  # fmt: skip
    return pd.DataFrame(rows)


def negative_pairs(photos: pd.DataFrame, visits, min_gap: int = 5, per_visit: int = 10,
                   seed: int = 0) -> pd.DataFrame:  # fmt: skip
    """Different quadrats of the same visit: different replicate, or photo numbers at least
    ``min_gap`` apart (neighbouring frames along a tape could overlap)."""
    rng = np.random.default_rng(seed)
    rows = []
    for v in sorted(set(visits)):
        g = photos[photos["SITEVISITID"] == v].reset_index(drop=True)
        rep = g["replicate"].astype("string").fillna("").to_numpy()
        pid = pd.to_numeric(g["PHOTOID"], errors="coerce").to_numpy(dtype=float)
        i, j = np.triu_indices(len(g), k=1)
        other_rep = (rep[i] != rep[j]) & (rep[i] != "") & (rep[j] != "")
        gap = np.abs(pid[i] - pid[j]) >= min_gap  # False where a number is missing
        cand = np.flatnonzero(other_rep | gap)
        for k in rng.permutation(cand)[:per_visit]:
            a, b = g.iloc[i[k]], g.iloc[j[k]]
            rows.append({"kind": "negative", "visit_a": v, "visit_b": v,
                         "image_a": a["Image_name"], "image_b": b["Image_name"],
                         "path_a": a["path"], "path_b": b["path"], "quadrat_id": ""})  # fmt: skip
    return pd.DataFrame(rows)


def _quality_one(args) -> dict:
    from reefwatch.comparability.quality import quality_features

    name, path, qcfg = args
    try:
        return {"Image_name": name, **quality_features(read_rgb(path), **qcfg)}
    except Exception as e:  # unreadable copy: no features, reported
        return {"Image_name": name, "error": repr(e)[:200]}


def _register_one(args) -> dict:
    from reefwatch.comparability.registration import register

    key, path_a, path_b, rcfg = args
    try:
        r = register(read_rgb(path_a), read_rgb(path_b), rcfg)
        return {**key, **{k: r[k] for k in REG_FIELDS}}
    except Exception as e:
        return {**key, "status": "ERROR", "error": repr(e)[:200]}


def run_chunked(jobs: list, fn, out: Path, done: pd.DataFrame, workers: int,
                chunk: int = 200) -> pd.DataFrame:  # fmt: skip
    """Run ``fn`` over ``jobs`` in a process pool; append results to ``out`` after every chunk."""
    frames = [done] if len(done) else []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for s in range(0, len(jobs), chunk):
            frames.append(pd.DataFrame(list(pool.map(fn, jobs[s : s + chunk]))))
            pd.concat(frames, ignore_index=True).to_parquet(out, index=False)
            log.info("%d/%d done", min(s + chunk, len(jobs)), len(jobs))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summary(reg: pd.DataFrame, cfg) -> dict:
    """Threshold from the negatives and the status of the same-quadrat pairs."""
    ok = reg[reg["status"] != "ERROR"]
    neg, pos = ok[ok["kind"] == "negative"], ok[ok["kind"] == "same_quadrat"]
    out = {"negative_pairs": int(len(neg)), "same_quadrat_pairs": int(len(pos)),
           "errors": int((reg["status"] == "ERROR").sum())}  # fmt: skip
    if len(neg):
        t = inlier_ratio_threshold(neg["inlier_ratio"].to_numpy(), float(cfg.reject))
        out["inlier_ratio_threshold"] = t
        out["negative_status_start"] = neg["status"].value_counts().to_dict()
        if len(pos):
            out["same_quadrat_status_start"] = pos["status"].value_counts().to_dict()
            out["same_quadrat_above_threshold"] = float((pos["inlier_ratio"] > t).mean())
            out["same_quadrat_median_inliers"] = float(pos["n_inliers"].median())
    return out


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photos-config", default="configs/noaa_photos.yaml")
    parser.add_argument("--comparability-config", default="configs/comparability.yaml")
    parser.add_argument("--change-config", default="configs/change.yaml")
    parser.add_argument("--root", default=None, help="data root, e.g. a Google Drive folder")
    parser.add_argument("--step", choices=["quality", "register", "summary"], required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)

    pcfg = OmegaConf.load(args.photos_config)
    ccfg = OmegaConf.load(args.comparability_config)
    chcfg = OmegaConf.load(args.change_config)
    root = Path(args.root or ".")
    interim = root / pcfg.paths.interim
    points = pd.read_parquet(interim / pcfg.paths.points)
    photos = photo_table(points, pd.read_csv(root / pcfg.paths.log, dtype=str),
                         root / pcfg.paths.images)  # fmt: skip
    nc = ccfg.noaa

    if args.step == "quality":
        out = interim / nc.quality_file
        done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["Image_name"])
        if "error" in done:
            done = done[done["error"].isna()]
        todo = photos[~photos["Image_name"].isin(set(done["Image_name"]))]
        log.info("quality: %d photos to do (%d done)", len(todo), len(done))
        qcfg = OmegaConf.to_container(ccfg.quality)
        jobs = [(n, p, qcfg) for n, p in zip(todo["Image_name"], todo["path"], strict=True)]
        res = run_chunked(jobs, _quality_one, out, done, args.workers)
        log.info("quality: %d photos, %d errors -> %s", len(res),
                 int(res["error"].notna().sum()) if "error" in res else 0, out)  # fmt: skip
        return

    out = interim / nc.registration_file
    if args.step == "register":
        labels = pd.read_parquet(interim / chcfg.labels_file)
        pairs = pd.concat([
            same_quadrat_pairs(photos, labels),
            negative_pairs(photos, photos["SITEVISITID"].unique(), int(nc.neg_min_gap),
                           int(nc.neg_per_visit), int(nc.seed)),
        ], ignore_index=True)  # fmt: skip
        done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["image_a"])
        if "status" in done:
            done = done[done["status"] != "ERROR"]
        key_cols = ["kind", "image_a", "image_b"]
        have = set(map(tuple, done[key_cols].to_numpy())) if len(done) else set()
        todo = pairs[[tuple(k) not in have for k in pairs[key_cols].to_numpy()]]
        log.info("register: %d pairs (%d same-quadrat, %d negative), %d to do",
                 len(pairs), int((pairs["kind"] == "same_quadrat").sum()),
                 int((pairs["kind"] == "negative").sum()), len(todo))  # fmt: skip
        rcfg = OmegaConf.to_container(ccfg.registration)
        key_fields = ["kind", "visit_a", "visit_b", "image_a", "image_b", "quadrat_id"]
        jobs = [({k: r[k] for k in key_fields}, r["path_a"], r["path_b"], rcfg)
                for r in todo.to_dict("records")]  # fmt: skip
        run_chunked(jobs, _register_one, out, done, args.workers)
    reg = pd.read_parquet(out)
    s = summary(reg, nc)
    (interim / nc.summary_file).write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
