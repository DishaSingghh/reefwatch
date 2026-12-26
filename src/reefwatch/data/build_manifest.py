"""Build the image and patch manifests from the fetch log and the per-image patch files.

The manifests are the single list that later steps (splits, training, evaluation) read, so every
image of every subset tier appears in them, including the ones that failed or were removed,
each with a ``status``.

Outputs in ``data/manifests/``:

- ``images.parquet``: one row per image. ``status`` is ``ok`` (use it), ``duplicate``
  (look-alike of a kept image, see ``reefwatch.data.dedup``), ``missing_part`` (log says ok but
  the patch file is gone), or the fetch status (``source_private``, ``not_found``,
  ``size_mismatch``, ..., or ``not_fetched`` when the image has no log line yet).
- ``points.parquet``: one row per labelled point of every image that has a patch file (``ok`` and
  ``duplicate`` images), without the JPEG bytes: labels, L1 group, L2 class index, patch status,
  and ``usable`` (image kept and patch cut). ``patch_file`` + ``point_index`` find the patch.
- ``dup_pairs.csv``: every pair of fetched images within ``dedup.review_max_dist`` bits, with
  CoralNet links and an empty ``same_photo`` column, for checking the threshold by eye.
- ``dedup_thresholds.csv``: pairs and dropped images per threshold.

Run:  python -m reefwatch.data.build_manifest [--root DIR] [--tiers S test]
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from reefwatch.data.dedup import close_pairs, find_duplicates, phash_to_uint64, threshold_table
from reefwatch.data.fetch_patches import KEY, part_path, read_log
from reefwatch.data.select_subset import point_classes
from reefwatch.data.taxonomy import l2_target, load_condition_map, load_taxonomy, map_l1
from reefwatch.evaluation.versions import FIRST, versioned

log = logging.getLogger(__name__)
LOG_FIELDS = ["source_id", "image_id", "width", "height", "phash", "n_patches"]
PART_COLUMNS = [
    *KEY,
    "source_id",
    "image_id",
    "point_index",
    "Row",
    "Column",
    "Sorted_ReefNet_label",
    "CoralNet_label",
    "Broad_category",
    "Train_or_Test",
    "patch_status",
    "padded",
]


def tier_images(subsets: dict[str, pd.DataFrame], pools: dict[str, str]) -> pd.DataFrame:
    """Union of the tiers' images with ``in_<tier>`` flags, ``pool`` and ``n_points``."""
    frames = []
    for tier, sub in subsets.items():
        frames.append(sub[[*KEY, "n_points"]].assign(pool=pools[tier], **{f"in_{tier}": True}))
    out = pd.concat(frames, ignore_index=True)
    flags = [f"in_{t}" for t in subsets]
    out[flags] = out[flags].astype("boolean").fillna(False).astype(bool)
    agg = {c: "max" for c in flags} | {"n_points": "first", "pool": "first"}
    out = out.groupby(KEY, sort=False, as_index=False).agg(agg)
    return out[[*KEY, "pool", *flags, "n_points"]]


def image_table(
    subsets: dict[str, pd.DataFrame],
    pools: dict[str, str],
    fetch_log: pd.DataFrame,
    parts_dir: Path,
    threshold: int,
    protected: set[str] | None = None,
) -> pd.DataFrame:
    """One row per image with fetch fields, duplicate fields and the final ``status``.

    ``protected``: image ids ("<source_id>/<image_id>") the duplicate check must keep (a later
    version passes version 1's official test images)."""
    img = tier_images(subsets, pools)
    fl = fetch_log[[*KEY, "status", *LOG_FIELDS]].rename(columns={"status": "fetch_status"})
    img = img.merge(fl, on=KEY, how="left")
    img["fetch_status"] = img["fetch_status"].fillna("not_fetched")
    for c in ["source_id", "image_id", "width", "height", "n_patches"]:
        img[c] = pd.to_numeric(img[c], errors="coerce").astype("Int64")
    img["phash"] = img["phash"].fillna("")

    ok = img["fetch_status"] == "ok"
    has_part = pd.Series(False, index=img.index)
    has_part[ok] = [
        part_path(parts_dir, s, i).exists()
        for s, i in img.loc[ok, ["source_id", "image_id"]].itertuples(index=False)
    ]
    img["patch_file"] = ""
    img.loc[has_part, "patch_file"] = [
        f"{s}/{i}.parquet"
        for s, i in img.loc[has_part, ["source_id", "image_id"]].itertuples(False)
    ]

    dup = pd.DataFrame(
        {"dup_group": -1, "dup_keep": True, "dup_of": "", "dup_dist": -1, "dup_reason": ""},
        index=img.index,
    )
    if has_part.any():
        prot = None
        if protected is not None:
            uid = (
                img.loc[has_part, "source_id"].astype(str)
                + "/"
                + img.loc[has_part, "image_id"].astype(str)
            )
            prot = uid.isin(protected).to_numpy()
        dup.loc[has_part] = find_duplicates(img[has_part], threshold, prot)
    img = pd.concat([img, dup], axis=1)
    img["dup_group"] = img["dup_group"].astype(int)
    img["dup_dist"] = img["dup_dist"].astype(int)
    img["dup_keep"] = img["dup_keep"].astype(bool)

    status = img["fetch_status"].copy()
    status[ok & ~has_part] = "missing_part"
    status[has_part & ~img["dup_keep"]] = "duplicate"
    img["status"] = status
    img["keep"] = img["status"] == "ok"
    return img


def read_parts(img: pd.DataFrame, parts_dir: Path, workers: int = 16) -> pd.DataFrame:
    """Point rows (no JPEG bytes) of every image that has a patch file."""
    files = img.loc[img["patch_file"] != "", "patch_file"].tolist()
    if not files:
        return pd.DataFrame(columns=[*PART_COLUMNS, "patch_file"])

    def one(rel: str) -> pd.DataFrame:
        return pd.read_parquet(parts_dir / rel, columns=PART_COLUMNS).assign(patch_file=rel)

    # Reading thousands of small files from Google Drive is slow one at a time; threads overlap
    # the waiting.
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        frames = list(pool.map(one, files))
    return pd.concat(frames, ignore_index=True)


def point_table(
    parts: pd.DataFrame, img: pd.DataFrame, taxonomy: dict, condition_map: dict | None
) -> pd.DataFrame:
    """Add image fields and labels to the point rows."""
    flags = [c for c in img.columns if c.startswith("in_")]
    pts = parts.merge(img[[*KEY, "pool", *flags, "status", "keep"]], on=KEY, how="left")
    pts = pts.rename(columns={"status": "image_status", "keep": "image_keep"})
    condition = None
    if condition_map is not None:
        condition = pts["CoralNet_label"].astype(str).str.strip().map(condition_map)
    pts["l1"], pts["l1_how"] = map_l1(
        pts["Sorted_ReefNet_label"], pts["Broad_category"], taxonomy, "reefnet", condition
    )
    pts["l2"] = l2_target(pts["Sorted_ReefNet_label"], taxonomy, condition)
    pts["class"] = point_classes(pts, taxonomy, condition)
    pts["usable"] = pts["image_keep"].fillna(False).astype(bool) & (pts["patch_status"] == "ok")
    pts.insert(
        0,
        "patch_id",
        pts["source_id"].astype(str)
        + "/"
        + pts["image_id"].astype(str)
        + "/"
        + pts["point_index"].astype(str),
    )
    return pts


def review_pairs(img: pd.DataFrame, max_dist: int, base_url: str) -> pd.DataFrame:
    """Pairs of fetched images within ``max_dist`` bits, closest first, with CoralNet links."""
    have = img[img["patch_file"] != ""].reset_index(drop=True)
    if have.empty:
        return pd.DataFrame()
    pairs = close_pairs(phash_to_uint64(have["phash"]), max_dist)
    a, b = have.loc[pairs["i"]].reset_index(drop=True), have.loc[pairs["j"]].reset_index(drop=True)

    def link(x: pd.DataFrame) -> pd.Series:
        return base_url.rstrip("/") + "/image/" + x["image_id"].astype(str) + "/view/"

    out = pd.DataFrame(
        {
            "dist": pairs["dist"].to_numpy(),
            "source_a": a["CoralNet_source"],
            "image_a": a["Image_name"],
            "pool_a": a["pool"],
            "url_a": link(a),
            "source_b": b["CoralNet_source"],
            "image_b": b["Image_name"],
            "pool_b": b["pool"],
            "url_b": link(b),
            "same_source": a["CoralNet_source"] == b["CoralNet_source"],
            "same_photo": "",  # fill in by eye: yes / no
        }
    )
    return out.sort_values(["dist", "source_a", "image_a"]).reset_index(drop=True)


def summary(img: pd.DataFrame, pts: pd.DataFrame, tiers: list[str]) -> pd.DataFrame:
    """Per tier: images by status, plus usable patches."""
    rows = {}
    for t in tiers:
        sel = img[img[f"in_{t}"]]
        counts = sel["status"].value_counts().to_dict()
        counts["images"] = len(sel)
        counts["usable_patches"] = int(pts.loc[pts[f"in_{t}"].fillna(False), "usable"].sum())
        rows[t] = counts
    return pd.DataFrame(rows).fillna(0).astype(int)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml")
    parser.add_argument("--root", default=None, help="data root, e.g. a Google Drive folder")
    parser.add_argument("--tiers", nargs="+", default=["S", "test"])
    parser.add_argument("--threshold", type=int, default=None, help="pHash bits (default: config)")
    parser.add_argument("--workers", type=int, default=16, help="patch files read at once")
    parser.add_argument("--version", default=FIRST,
                        help="v2 writes data/manifests_v2; version 1's folder stays")  # fmt: skip
    args = parser.parse_args(argv)

    cfg = OmegaConf.load(args.config)
    root = Path(args.root or cfg.paths.root)
    interim = root / cfg.paths.interim
    parts_dir = root / cfg.coralnet.parts
    out_dir = root / versioned(cfg.paths.manifests, args.version)
    out_dir.mkdir(parents=True, exist_ok=True)
    threshold = args.threshold if args.threshold is not None else cfg.dedup.phash_hamming_threshold

    subsets = {t: pd.read_parquet(interim / f"subset_{t}.parquet") for t in args.tiers}
    pools = {t: str(cfg.subset.tiers[t].pool) for t in args.tiers}
    fetch_log = read_log(root / cfg.coralnet.fetch_log)
    protected = None
    if args.version != FIRST:
        # Version 1 was scored on these test images: the duplicate check must keep every one.
        frozen = root / cfg.paths.splits / "official_test.txt"
        if not frozen.exists():
            raise SystemExit(f"{frozen} not found: version 1's official test list is needed")
        protected = set(frozen.read_text().split())
        log.info("%d official test images of version 1 are kept by the duplicate check",
                 len(protected))  # fmt: skip
    img = image_table(subsets, pools, fetch_log, parts_dir, threshold, protected)
    log.info("%d images; %d with patch files", len(img), int((img["patch_file"] != "").sum()))
    if protected is not None:
        uid = img["source_id"].astype(str) + "/" + img["image_id"].astype(str)
        found = int((uid.isin(protected) & (img["status"] == "ok")).sum())
        log.info("version 1 official test images usable again: %d of %d", found, len(protected))
        if found != len(protected):
            log.warning("some version 1 test images are not usable now: the official test set "
                        "would change, and the splits step will refuse it")  # fmt: skip

    have = img[img["patch_file"] != ""]
    if len(have):
        table = threshold_table(phash_to_uint64(have["phash"]), cfg.dedup.review_max_dist)
        table.to_csv(out_dir / "dedup_thresholds.csv", index=False)
        log.info("pHash threshold check (using %d):\n%s", threshold, table.to_string(index=False))
        pairs = review_pairs(img, cfg.dedup.review_max_dist, cfg.coralnet.base_url)
        pairs.to_csv(out_dir / "dup_pairs.csv", index=False)
        cross = pairs[(pairs["dist"] <= threshold) & (pairs["pool_a"] != pairs["pool_b"])]
        log.info("%d look-alike pairs within %d bits, %d of them across train/test",
                 int((pairs["dist"] <= threshold).sum()), threshold, len(cross))  # fmt: skip

    xlsx = root / cfg.subset.label_xlsx
    condition_map = load_condition_map(xlsx) if xlsx.exists() else None
    if condition_map is None:
        log.warning("%s not found: dead coral is not separated from live coral", xlsx)
    log.info("reading %d patch files ...", len(have))
    parts = read_parts(img, parts_dir, args.workers)
    pts = point_table(parts, img, load_taxonomy(args.taxonomy), condition_map)

    img.to_parquet(out_dir / "images.parquet", index=False)
    pts.to_parquet(out_dir / "points.parquet", index=False)
    log.info("wrote %s and %s", out_dir / "images.parquet", out_dir / "points.parquet")
    log.info("summary:\n%s", summary(img, pts, args.tiers).to_string())
    unmapped = int((pts["l1_how"] == "unmapped").sum())
    if unmapped:
        log.warning("%d points have labels missing from taxonomy.yaml", unmapped)
    n_dup_points = int(np.sum(pts["image_status"] == "duplicate"))
    log.info("points in duplicate images (kept in the manifest, not usable): %d", n_dup_points)


if __name__ == "__main__":
    main()
