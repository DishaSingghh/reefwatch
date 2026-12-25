"""Check that no NOAA evaluation photo was seen in training.

Why this is needed: ReefNet includes NOAA's own CoralNet collections (CREP-REA Hawaii, Marianas
and Samoa/PRIA; ``configs/coralnet_sources.yaml``). Those are a different NOAA survey from the
permanent-site photos used for change, but the same program, islands and cameras, so a photo
could be in both. A NOAA photo whose patches the classifier trained on would make the NOAA cover
results look better than they are.

Two independent checks per NOAA photo, against every fetched ReefNet image in the manifest:

1. **Name**: same lower-case file stem (``photo_key``).
2. **Look**: perceptual hash (pHash) of the NOAA photo's kept copy against the pHash of each
   ReefNet image, both on the stored pixel grid. A distance of at most ``max_dist`` bits counts
   as the same photo (8 = the threshold checked by eye for the ReefNet duplicates).

A photo matching a ReefNet image in train, val or cal of the protocol is ``seen``: its points are
left out of every NOAA result. Matches with test images are reported only (no harm to the
model, but worth knowing). If the full ReefNet CSV is present, name matches against all of
ReefNet are counted too (they matter if a larger training tier is fetched later).
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from reefwatch.data.dedup import phash_to_uint64
from reefwatch.data.noaa_photos import photo_key

log = logging.getLogger(__name__)
SEEN_SPLITS = ("train", "val", "cal")


def photo_phash(path: Path) -> str:
    """pHash (16 hex digits) of an image file, without EXIF rotation, like the ReefNet fetch."""
    import imagehash
    from PIL import Image

    with Image.open(path) as im:
        return str(imagehash.phash(im.convert("RGB")))


def nearest(noaa_hashes: np.ndarray, ref_hashes: np.ndarray, chunk: int = 256):
    """(index of the closest reference hash, distance in bits) for every NOAA hash."""
    best_i = np.full(len(noaa_hashes), -1, dtype=np.int64)
    best_d = np.full(len(noaa_hashes), 65, dtype=np.int64)
    if len(ref_hashes) == 0:
        return best_i, best_d
    for s in range(0, len(noaa_hashes), chunk):
        d = np.bitwise_count(noaa_hashes[s : s + chunk, None] ^ ref_hashes[None, :])
        best_i[s : s + chunk] = d.argmin(1)
        best_d[s : s + chunk] = d.min(1)
    return best_i, best_d


def overlap_table(
    noaa: pd.DataFrame,
    reefnet: pd.DataFrame,
    protocol: str = "official",
    max_dist: int = 8,
    all_reefnet_names: set[str] | None = None,
) -> pd.DataFrame:
    """One row per NOAA photo with the name and pHash matches and ``seen``.

    ``noaa``: Image_name, phash (may be empty when the copy is missing).
    ``reefnet``: Image_name, phash, ``split_<protocol>`` for every fetched ReefNet image.
    """
    split_col = f"split_{protocol}"
    ref = reefnet.assign(key=reefnet["Image_name"].map(photo_key))
    ref[split_col] = ref[split_col].fillna("")
    by_name = ref.groupby("key")[split_col].agg(lambda s: ",".join(sorted(set(s) - {""})))
    out = noaa[["Image_name"]].copy()
    keys = noaa["Image_name"].map(photo_key)
    out["name_match"] = keys.isin(by_name.index)
    out["name_match_split"] = keys.map(by_name).fillna("")

    has_ref = ref["phash"].fillna("").str.len() == 16
    has_noaa = noaa["phash"].fillna("").str.len() == 16
    ref_h = phash_to_uint64(ref.loc[has_ref, "phash"])
    ref_split = ref.loc[has_ref, split_col].to_numpy()
    out["phash_dist"] = 65
    out["phash_match_split"] = ""
    if has_noaa.any():
        i, d = nearest(phash_to_uint64(noaa.loc[has_noaa, "phash"]), ref_h)
        out.loc[has_noaa, "phash_dist"] = d
        close = d <= max_dist
        out.loc[has_noaa, "phash_match_split"] = np.where(
            close & (i >= 0), ref_split[np.maximum(i, 0)], ""
        )
    out["phash_match"] = out["phash_dist"] <= max_dist

    def in_seen(splits: pd.Series) -> pd.Series:
        return splits.str.split(",").map(lambda s: bool(set(s) & set(SEEN_SPLITS)))

    out["seen"] = in_seen(out["name_match_split"]) | in_seen(out["phash_match_split"])
    if all_reefnet_names is not None:
        out["in_reefnet"] = keys.isin(all_reefnet_names)
    return out


def noaa_phashes(names: pd.Series, image_paths: pd.Series, workers: int = 16) -> pd.DataFrame:
    """pHash of each NOAA photo's kept copy ("" if the file is missing or unreadable)."""

    def one(p) -> str:
        try:
            return photo_phash(Path(p))
        except Exception:  # missing or corrupt copy: no look check for this photo
            return ""

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        hashes = list(pool.map(one, image_paths))
    return pd.DataFrame({"Image_name": names.to_numpy(), "phash": hashes})


def reefnet_images(manifests: Path) -> pd.DataFrame:
    """Every fetched ReefNet image with its pHash and split columns."""
    img = pd.read_parquet(manifests / "images.parquet")
    splits = pd.read_parquet(manifests / "splits.parquet")
    keep = [c for c in splits.columns if c.startswith("split_")]
    img = img.merge(splits[["CoralNet_source", "Image_name", *keep]],
                    on=["CoralNet_source", "Image_name"], how="left")  # fmt: skip
    return img[img["phash"].fillna("") != ""]


def reefnet_names(csv_path: Path) -> set[str] | None:
    """Lower-case stems of every ReefNet image name, or None if the CSV is not there."""
    if not csv_path.exists():
        return None
    names = set()
    for chunk in pd.read_csv(csv_path, usecols=["Image_name"], dtype=str, chunksize=1_000_000):
        names |= set(chunk["Image_name"].dropna().map(photo_key))
    return names


def summarise(tab: pd.DataFrame) -> dict:
    out = {"photos": int(len(tab)), "name_matches": int(tab["name_match"].sum()),
           "phash_matches": int(tab["phash_match"].sum()), "seen": int(tab["seen"].sum()),
           "no_phash": int((tab["phash_dist"] > 64).sum())}  # fmt: skip
    if "in_reefnet" in tab:
        out["name_in_any_reefnet"] = int(tab["in_reefnet"].sum())
    return out
