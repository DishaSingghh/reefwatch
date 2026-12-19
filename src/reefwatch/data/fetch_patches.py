"""Download the subset images from CoralNet and cut a patch around every labelled point.

For each image in ``data/interim/subset_<tier>.parquet``:

1. Find it on CoralNet by name (source IDs come from ``configs/coralnet_sources.yaml``).
2. Download the original, check its size against ReefNet's ``Resolution`` (= width x height),
   record a perceptual hash for de-duplication.
3. Cut a ``crop_px`` square centred on each point (Row = y, Column = x, full-resolution pixels),
   shrink it to ``store_px`` and store it as JPEG bytes in one Parquet file per image
   (``data/patches/parts/<source_id>/<image_id>.parquet``). The original is then discarded
   unless ``coralnet.keep_images`` is true.
4. Append one line per image to the fetch log (CSV). Every image gets a line, failures included.

Reruns skip images already finished, so the run can be stopped (Ctrl+C) and started again.
``--step pack`` then writes each tier's patches into Parquet shards of ``patches.shard_size``.

Run:  python -m reefwatch.data.fetch_patches --tiers S test [--limit 20]
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
import yaml
from omegaconf import OmegaConf
from PIL import Image

from reefwatch.data.coralnet import CoralNetClient, FetchError, SourcePrivate, load_env

log = logging.getLogger(__name__)
KEY = ["CoralNet_source", "Image_name"]
LOG_COLUMNS = [
    *KEY,
    "source_id",
    "image_id",
    "coralnet_name",
    "status",
    "width",
    "height",
    "phash",
    "n_points",
    "n_patches",
    "error",
    "fetched_at",
]
# Statuses that a rerun does not try again (unless --retry). Anything else (network errors) is
# retried on the next run.
FINAL = {"ok", "not_found", "ambiguous", "source_private", "no_source_id", "size_mismatch"}
POINT_COLUMNS = [
    "Row",
    "Column",
    "Sorted_ReefNet_label",
    "CoralNet_label",
    "Broad_category",
    "Train_or_Test",
]


def crop_patch(img: np.ndarray, row: int, col: int, crop_px: int, store_px: int) -> np.ndarray:
    """Square crop of side ``crop_px`` centred on (row, col), resized to ``store_px``.

    Near the edge the missing part is filled by mirroring the image, so every patch has the
    point in its centre. ``img`` is H x W x 3 uint8; returns store_px x store_px x 3 uint8.
    """
    half = crop_px // 2
    top, left = row - half, col - half
    h, w = img.shape[:2]
    pad = max(0, -top, -left, top + crop_px - h, left + crop_px - w)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        top, left = top + pad, left + pad
    crop = img[top : top + crop_px, left : left + crop_px]
    # INTER_AREA averages pixels when shrinking, which avoids aliasing.
    return cv2.resize(crop, (store_px, store_px), interpolation=cv2.INTER_AREA)


def encode_jpeg(arr: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def cut_patches(
    img: np.ndarray, points: pd.DataFrame, crop_px: int, store_px: int, quality: int
) -> pd.DataFrame:
    """One row per point with the patch as JPEG bytes.

    Points outside the image keep their row with ``patch_status = "outside_image"`` and no bytes.
    ``padded`` is True when part of the crop was mirrored in from beyond the edge.
    """
    h, w = img.shape[:2]
    half = crop_px // 2
    jpegs, status, padded = [], [], []
    for r, c in zip(points["Row"].astype(int), points["Column"].astype(int), strict=True):
        if not (0 <= r < h and 0 <= c < w):
            jpegs.append(None)
            status.append("outside_image")
            padded.append(False)
            continue
        jpegs.append(encode_jpeg(crop_patch(img, r, c, crop_px, store_px), quality))
        status.append("ok")
        padded.append(r < half or c < half or r + half > h or c + half > w)
    out = points.reset_index(drop=True).copy()
    out["point_index"] = np.arange(len(out), dtype=np.int32)
    out["patch_status"] = status
    out["padded"] = padded
    out["jpeg"] = jpegs
    return out


def load_source_ids(path: str | Path) -> dict[str, int]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {name: int(v["id"]) for name, v in data["sources"].items()}


def read_log(path: Path) -> pd.DataFrame:
    """Latest log line per image (empty frame when there is no log yet)."""
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df.drop_duplicates(KEY, keep="last")


def append_log(path: Path, row: dict) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_COLUMNS})


def part_path(parts_dir: Path, source_id: int | str, image_id: int | str) -> Path:
    return parts_dir / str(source_id) / f"{image_id}.parquet"


def write_atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write to a temp file, then rename, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def process_image(
    client: CoralNetClient,
    source: str,
    image_name: str,
    source_id: int | None,
    points: pd.DataFrame,
    resolution: int | None,
    cfg,
    parts_dir: Path,
    images_dir: Path | None,
) -> dict:
    """Fetch one image and write its patch file. Returns the log row (never raises on data)."""
    row = {"CoralNet_source": source, "Image_name": image_name, "n_points": len(points)}
    if source_id is None:
        return row | {"status": "no_source_id"}
    row["source_id"] = source_id
    try:
        found = client.find_image(source_id, image_name)
        if not found:
            return row | {"status": "not_found"}
        if len(found) > 1:
            return row | {"status": "ambiguous", "error": ";".join(n for _, n in found)}
        image_id, cn_name = found[0]
        row |= {"image_id": image_id, "coralnet_name": cn_name}
        data = client.download(client.original_url(image_id))
    except SourcePrivate:
        return row | {"status": "source_private"}
    except FetchError as e:
        return row | {"status": "download_error", "error": str(e)[:300]}

    try:
        pil = Image.open(io.BytesIO(data))
        pil.load()
    except Exception as e:  # corrupt or unsupported file
        return row | {"status": "decode_error", "error": repr(e)[:300]}
    # No EXIF rotation: CoralNet point coordinates refer to the stored pixel grid.
    pil = pil.convert("RGB")
    w, h = pil.size
    row |= {"width": w, "height": h, "phash": str(imagehash.phash(pil))}
    if resolution and w * h != resolution:
        return row | {"status": "size_mismatch", "error": f"ReefNet Resolution {resolution}"}

    if images_dir is not None:
        ext = Path(cn_name).suffix or ".jpg"
        out = images_dir / str(source_id) / f"{image_id}{ext.lower()}"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)

    patches = cut_patches(
        np.asarray(pil),
        points,
        cfg.patches.crop_px,
        cfg.patches.store_px,
        cfg.patches.jpeg_quality,
    )
    patches.insert(0, "Image_name", image_name)
    patches.insert(0, "CoralNet_source", source)
    patches.insert(2, "source_id", np.int32(source_id))
    patches.insert(3, "image_id", np.int64(image_id))
    write_atomic_parquet(patches, part_path(parts_dir, source_id, image_id))
    return row | {"status": "ok", "n_patches": int((patches["patch_status"] == "ok").sum())}


def fetch_tier(
    subset: pd.DataFrame,
    points: pd.DataFrame,
    source_ids: dict[str, int],
    client: CoralNetClient,
    cfg,
    log_path: Path,
    parts_dir: Path,
    images_dir: Path | None = None,
    limit: int | None = None,
    retry: bool = False,
    workers: int = 1,
    progress_every: int = 10,
) -> pd.Series:
    """Fetch every image of ``subset`` not yet finished. Returns status counts for this call."""
    done = read_log(log_path)
    done = done[done["status"].isin(FINAL)]
    if retry:
        done = done[done["status"] == "ok"]
    done_keys = set(zip(done["CoralNet_source"], done["Image_name"], strict=True))
    # An "ok" image whose patch file has gone missing is fetched again.
    ok = done[done["status"] == "ok"]
    for s, n, sid, iid in ok[[*KEY, "source_id", "image_id"]].itertuples(index=False):
        if not part_path(parts_dir, sid, iid).exists():
            done_keys.discard((s, n))

    todo = [k for k in zip(subset[KEY[0]], subset[KEY[1]], strict=True) if k not in done_keys]
    if limit is not None:
        todo = todo[:limit]
    log.info("%d images in subset, %d to fetch", len(subset), len(todo))
    groups = points.groupby(KEY, sort=False)
    private: set[int] = set()
    counts: dict[str, int] = {}

    def job(source: str, name: str) -> dict:
        group = groups.get_group((source, name))
        pts = group[POINT_COLUMNS]
        res = pd.to_numeric(group["Resolution"], errors="coerce").dropna()
        resolution = int(res.iloc[0]) if len(res) else None
        sid = source_ids.get(source)
        if sid in private:  # don't ask again for a source we already know is closed
            return {"CoralNet_source": source, "Image_name": name, "source_id": sid,
                    "n_points": len(pts), "status": "source_private"}  # fmt: skip
        return process_image(client, source, name, sid, pts, resolution, cfg, parts_dir, images_dir)

    # Downloads from CoralNet's storage are the slow part, so several run at once. CoralNet page
    # requests stay one at a time (the client's lock). Log lines are written here, in one thread.
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(job, s, n) for s, n in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            if row["status"] == "source_private":
                private.add(row["source_id"])
            row["fetched_at"] = datetime.now(UTC).isoformat(timespec="seconds")
            append_log(log_path, row)
            counts[row["status"]] = counts.get(row["status"], 0) + 1
            if k % progress_every == 0 or k == len(todo):
                per_image = (time.monotonic() - start) / k
                left_h = per_image * (len(todo) - k) / 3600
                log.info("%d/%d  %.0f s/image, ~%.1f h left  %s",
                         k, len(todo), per_image, left_h, counts)  # fmt: skip
    return pd.Series(counts, dtype=int)


def pack_tier(
    subset: pd.DataFrame, log_path: Path, parts_dir: Path, out_dir: Path, shard_size: int
) -> int:
    """Write the tier's patches (subset order) into shards ``patches_00000.parquet`` ...

    A shard is closed once it holds at least ``shard_size`` rows; an image is never split.

    Old shards in ``out_dir`` are removed first, so packing again gives a clean result.
    Returns the number of patch rows written.
    """
    status = read_log(log_path)
    status = status[status["status"] == "ok"].set_index(KEY)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("patches_*.parquet"):
        old.unlink()
    buf: list[pd.DataFrame] = []
    n_buf = n_total = shard = 0

    def flush() -> None:
        nonlocal buf, n_buf, shard
        if buf:
            write_atomic_parquet(
                pd.concat(buf, ignore_index=True), out_dir / f"patches_{shard:05d}.parquet"
            )
            shard += 1
        buf, n_buf = [], 0

    for key in zip(subset[KEY[0]], subset[KEY[1]], strict=True):
        if key not in status.index:
            continue
        r = status.loc[key]
        part = pd.read_parquet(part_path(parts_dir, r["source_id"], r["image_id"]))
        buf.append(part)
        n_buf += len(part)
        n_total += len(part)
        if n_buf >= shard_size:
            flush()
    flush()
    return n_total


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--root", default=None, help="data root, e.g. a Google Drive folder")
    parser.add_argument("--tiers", nargs="+", default=["S"])
    parser.add_argument("--step", choices=["fetch", "pack", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="fetch at most N images (trial)")
    parser.add_argument("--retry", action="store_true", help="also retry not_found/private/...")
    parser.add_argument("--workers", type=int, default=None, help="parallel downloads")
    args = parser.parse_args(argv)

    cfg = OmegaConf.load(args.config)
    root = Path(args.root or cfg.paths.root)
    cn = cfg.coralnet
    log_path = root / cn.fetch_log
    parts_dir = root / cn.parts
    images_dir = root / cn.images if cn.keep_images else None
    interim = root / cfg.paths.interim

    client = None
    if args.step in ("fetch", "all"):
        client = CoralNetClient(
            base_url=cn.base_url,
            min_interval_s=cn.min_interval_s,
            timeout_s=cn.timeout_s,
            max_retries=cn.max_retries,
            max_search_pages=cn.max_search_pages,
            user_agent=cn.user_agent,
        )
        env = load_env(root / ".env")
        user, password = env.get("CORALNET_USERNAME"), env.get("CORALNET_PASSWORD")
        if user and password:
            ok = client.login(user, password)
            log.info("CoralNet sign-in as %s: %s", user, "ok" if ok else "FAILED (continuing)")
        else:
            log.info("No CoralNet login in .env; public sources only")
        source_ids = load_source_ids(cn.sources)
        points = pd.read_parquet(
            interim / "reefnet_points.parquet", columns=[*KEY, *POINT_COLUMNS, "Resolution"]
        )

    for tier in args.tiers:
        subset = pd.read_parquet(interim / f"subset_{tier}.parquet", columns=KEY)
        if client is not None:
            keys = pd.MultiIndex.from_frame(subset)
            tier_points = points[pd.MultiIndex.from_frame(points[KEY]).isin(keys)]
            counts = fetch_tier(
                subset,
                tier_points,
                source_ids,
                client,
                cfg,
                log_path,
                parts_dir,
                images_dir,
                args.limit,
                args.retry,
                workers=args.workers or cn.download_workers,
            )
            log.info("tier %s fetch: %s", tier, counts.to_dict())
        if args.step in ("pack", "all"):
            n = pack_tier(
                subset, log_path, parts_dir, root / cfg.paths.patches / tier, cfg.patches.shard_size
            )
            status = read_log(log_path).merge(subset, on=KEY)["status"].value_counts()
            log.info("tier %s: %d patches packed; image status %s", tier, n, status.to_dict())


if __name__ == "__main__":
    main()
