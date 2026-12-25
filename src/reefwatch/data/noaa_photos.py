"""Fetch the NOAA photos that the site pairs need, without storing NOAA's huge archives.

NOAA ships the permanent-site photos per region and survey year, one NCEI accession each
(``configs/noaa_photos.yaml``). Recent years are a single zip of 3 to 24 GB, so nothing is
downloaded whole:

1. ``list``: crawl the accession's archive folder (plain "Index of" pages). For each zip, read
   only its table of contents (a few HTTP range requests at the end of the file).
2. ``fetch``: for every needed photo, read just that photo's bytes (HTTP range requests into the
   zip, or the loose JPEG), then write

   - a copy shrunk to ``image_long_side`` px (for quality, registration and the stress test),
   - one patch per point, cut exactly like the training patches (``crop_px`` square at full
     resolution, stored at ``store_px``), in one Parquet file per photo,

   and log one row per photo, failures included (status ok / no_accession / not_found /
   download_error / decode_error). Reruns skip photos already done.

Point positions (X_POS = column, Y_POS = row) are full-resolution pixels. No EXIF rotation is
applied, as for CoralNet: the points refer to the stored pixel grid.

Run:  python -m reefwatch.data.noaa_photos --root ROOT --step list
      python -m reefwatch.data.noaa_photos --root ROOT --step fetch [--limit 20]
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import cv2
import numpy as np
import pandas as pd
import requests
from omegaconf import OmegaConf
from PIL import Image

from reefwatch.data.fetch_patches import cut_patches, encode_jpeg, write_atomic_parquet

log = logging.getLogger(__name__)
JPEG_EXT = (".jpg", ".jpeg")
LOG_FIELDS = ["Image_name", "region", "survey_year", "accession", "status", "width", "height",
              "n_points", "n_patches", "n_outside", "exif_orientation", "source",
              "error"]  # fmt: skip


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file through HTTP range requests, so that
    ``zipfile`` can read one member of a 20 GB zip without downloading the rest."""

    def __init__(self, url: str, session: requests.Session, block: int = 1 << 20,
                 timeout: float = 120, retries: int = 4):  # fmt: skip
        self.url, self.session, self.block = url, session, block
        self.timeout, self.retries = timeout, retries
        self.pos, self._buf_start, self._buf = 0, 0, b""
        r = self._get(0, 0)
        total = r.headers.get("Content-Range", "").rsplit("/", 1)[-1]
        if r.status_code != 206 or not total.isdigit():
            raise OSError(f"{url}: server does not answer range requests")
        self.size = int(total)

    def _get(self, start: int, end: int) -> requests.Response:
        for attempt in range(self.retries + 1):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"},
                                     timeout=self.timeout)  # fmt: skip
                if r.status_code in (200, 206):
                    return r
                if r.status_code < 500 and r.status_code != 429:
                    r.raise_for_status()
            except (requests.ConnectionError, requests.Timeout):
                if attempt == self.retries:
                    raise
            time.sleep(2**attempt)
        r.raise_for_status()
        return r

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        end = self.pos + n
        if not (self._buf_start <= self.pos and end <= self._buf_start + len(self._buf)):
            # Read at least one block: zipfile reads headers in small pieces.
            fetch_end = min(self.size, max(end, self.pos + self.block)) - 1
            self._buf = self._get(self.pos, fetch_end).content
            self._buf_start = self.pos
        off = self.pos - self._buf_start
        chunk = self._buf[off : off + n]
        b[: len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)


def list_index(url: str, session: requests.Session, max_depth: int = 6) -> list[dict]:
    """Files under an "Index of" folder page, recursively: dicts with url and name."""
    if not url.endswith("/"):
        url += "/"
    out, base = [], urlparse(url).path
    r = session.get(url, timeout=60)
    r.raise_for_status()
    for href in re.findall(r'href="([^"?#]+)"', r.text):
        target = urljoin(url, href)
        path = urlparse(target).path
        if not path.startswith(base) or path == base:  # parent folder, sorting links, elsewhere
            continue
        if target.endswith("/"):
            if max_depth > 0:
                out += list_index(target, session, max_depth - 1)
        else:
            out.append({"url": target, "name": unquote(path.rsplit("/", 1)[-1])})
    return out


def photo_key(name: str) -> str:
    """Match key for a photo file name: lower-case stem, so .JPG and .jpg match."""
    return Path(name).stem.lower()


def index_accession(url: str, session: requests.Session) -> dict[str, tuple]:
    """photo key -> ("file", url) or ("zip", zip url, member name), for all JPEGs in the
    accession folder, inside zips included (only the zips' tables of contents are read)."""
    found: dict[str, tuple] = {}
    # Newest version folder first (e.g. 2.1/ before 1.1/), so its copy wins.
    for f in sorted(list_index(url, session), key=lambda f: f["url"], reverse=True):
        low = f["name"].lower()
        if low.endswith(JPEG_EXT):
            found.setdefault(photo_key(f["name"]), ("file", f["url"]))
        elif low.endswith(".zip"):
            with zipfile.ZipFile(HttpRangeFile(f["url"], session)) as z:
                for m in z.namelist():
                    if m.lower().endswith(JPEG_EXT):
                        found.setdefault(photo_key(m), ("zip", f["url"], m))
    return found


def read_photo(loc: tuple, session: requests.Session) -> bytes:
    if loc[0] == "file":
        r = session.get(loc[1], timeout=300)
        r.raise_for_status()
        return r.content
    with zipfile.ZipFile(HttpRangeFile(loc[1], session)) as z:
        return z.read(loc[2])


def needed_photos(
    points: pd.DataFrame, labels: pd.DataFrame, which: str = "labelled"
) -> pd.DataFrame:
    """Points (all of them, robot ones too: the model scores every point) of the photos in the
    visits of the chosen pairs. ``which``: "labelled" = CHANGE and NO_CHANGE pairs, "all" = every
    site pair (AMBIGUOUS too, for cover error)."""
    pairs = labels if which == "all" else labels[labels["label"].isin(["CHANGE", "NO_CHANGE"])]
    visits = set(pairs["visit_t0"]) | set(pairs["visit_t1"])
    return points[points["SITEVISITID"].isin(visits)].copy()


def shrink(img: np.ndarray, long_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def process_photo(data: bytes, pts: pd.DataFrame, cfg, image_path: Path, part_path: Path) -> dict:
    """Decode one photo, write its shrunk copy and its patch file. Returns log fields."""
    try:
        pil = Image.open(io.BytesIO(data))
        orientation = pil.getexif().get(0x0112, 1)
        pil = pil.convert("RGB")
    except Exception as e:
        return {"status": "decode_error", "error": repr(e)[:300]}
    img = np.asarray(pil)
    h, w = img.shape[:2]
    p = pts.rename(columns={"y_pos": "Row", "x_pos": "Column"})
    patches = cut_patches(
        img, p, cfg.patches.crop_px, cfg.patches.store_px, cfg.patches.jpeg_quality
    )
    keep = ["Image_name", "SITEVISITID", "point_index", "Row", "Column", "expert", "patch_status",
            "padded", "jpeg"]  # fmt: skip
    image_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = image_path.with_suffix(".tmp")
    tmp.write_bytes(encode_jpeg(shrink(img, cfg.photos.image_long_side), cfg.photos.image_quality))
    tmp.replace(image_path)
    write_atomic_parquet(patches[keep], part_path)
    ok = int((patches["patch_status"] == "ok").sum())
    return {"status": "ok", "width": w, "height": h, "n_patches": ok,
            "n_outside": len(patches) - ok, "exif_orientation": orientation}  # fmt: skip


def read_log(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=LOG_FIELDS)
    return pd.read_csv(path, dtype=str)


_lock = threading.Lock()


def append_log(path: Path, row: dict) -> None:
    with _lock:
        new = not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


def accession_of(region: str, year: int, cfg) -> str | None:
    """Image accession number (7 digits) for a region and survey year, or None."""
    acc = cfg.accessions.get(cfg.regions.get(region, ""), {}).get(int(year))
    return None if acc is None else f"{int(acc):07d}"


def find_archive_folders(
    wanted: set[str], session: requests.Session, archive_root: str, cache: Path | None = None
) -> dict[str, str]:
    """Archive folder URL of each wanted accession.

    NCEI keeps accession NNNNNNN under ``<archive_root>/arcXXXX/NNNNNNN/``, and the arc number
    cannot be derived from the accession number, so the "arc" folder pages are scanned (newest
    first) until every wanted accession is found. The answer is cached in ``cache``.
    """
    import json

    found = json.loads(cache.read_text()) if cache and cache.exists() else {}
    missing = set(wanted) - set(found)
    if missing:
        root = archive_root if archive_root.endswith("/") else archive_root + "/"
        r = session.get(root, timeout=60)
        r.raise_for_status()
        arcs = sorted(set(re.findall(r'href="(arc\d+)/"', r.text)), reverse=True)
        for arc in arcs:
            page = session.get(f"{root}{arc}/", timeout=60)
            if page.status_code != 200:
                continue
            for acc in set(re.findall(r'href="(\d{7})/"', page.text)) & missing:
                found[acc] = f"{root}{arc}/{acc}/"
                missing.discard(acc)
            if not missing:
                break
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(found, indent=1, sort_keys=True))
    return {a: found[a] for a in wanted if a in found}


def run(root: Path, cfg, step: str, limit: int | None = None, workers: int = 8) -> pd.DataFrame:
    interim = root / cfg.paths.interim
    points = pd.read_parquet(interim / cfg.paths.points)
    labels = pd.read_parquet(interim / cfg.paths.labels)
    pts = needed_photos(points, labels, cfg.photos.which)
    photos = pts.groupby("Image_name").agg(region=("REGION_NAME", "first"),
                                           year=("survey_year", "first"),
                                           visit=("SITEVISITID", "first"))  # fmt: skip
    photos["accession"] = [accession_of(r, y, cfg)
                           for r, y in zip(photos.region, photos.year, strict=True)]  # fmt: skip
    summary = (photos.groupby(["region", "year"], dropna=False)
               .agg(photos=("visit", "size"), accession=("accession", "first"))
               .reset_index())  # fmt: skip
    log.info("photos needed (%s pairs): %d\n%s", cfg.photos.which, len(photos),
             summary.to_string(index=False))  # fmt: skip
    local = threading.local()

    def session() -> requests.Session:
        if not hasattr(local, "s"):
            local.s = requests.Session()
            local.s.headers["User-Agent"] = cfg.user_agent
        return local.s

    wanted = set(photos["accession"].dropna())
    folders = {a: f for a, f in (cfg.get("archive_folders") or {}).items() if a in wanted}
    try:
        folders |= find_archive_folders(wanted - set(folders), session(), cfg.archive_root,
                                        root / cfg.paths.archive_cache)  # fmt: skip
    except Exception as e:
        log.warning("could not scan %s: %r", cfg.archive_root, e)
    indexes = {}
    for acc in sorted(wanted):
        if acc not in folders:
            log.warning("accession %s: archive folder not found under %s", acc, cfg.archive_root)
            indexes[acc] = None
            continue
        try:
            indexes[acc] = index_accession(folders[acc], session())
            log.info("accession %s: %s -> %d JPEGs", acc, folders[acc], len(indexes[acc]))
        except Exception as e:  # report and carry on with the other accessions
            log.warning("accession %s (%s): %r", acc, folders[acc], e)
            indexes[acc] = None
    if step == "list":
        for acc, idx in indexes.items():
            want = photos[photos.accession == acc].index
            hit = sum(photo_key(n) in (idx or {}) for n in want)
            log.info("accession %s: %d of %d needed photos found", acc, hit, len(want))
        return summary

    log_path = root / cfg.paths.log
    done = set(read_log(log_path).query("status == 'ok'")["Image_name"])
    todo = [n for n in photos.index if n not in done][:limit]
    log.info("%d photos to fetch (%d already done)", len(todo), len(done))
    by_photo = dict(tuple(pts.groupby("Image_name")))

    def one(name: str) -> dict:
        ph = photos.loc[name]
        row = {"Image_name": name, "region": ph.region, "survey_year": ph.year,
               "accession": ph.accession, "n_points": len(by_photo[name])}  # fmt: skip
        if pd.isna(ph.accession):
            return row | {"status": "no_accession"}
        idx = indexes.get(ph.accession)
        if idx is None:
            return row | {"status": "download_error", "error": "accession folder not readable"}
        loc = idx.get(photo_key(name))
        if loc is None:
            return row | {"status": "not_found"}
        row["source"] = loc[1] if loc[0] == "file" else f"{loc[1]}#{loc[2]}"
        try:
            data = read_photo(loc, session())
        except Exception as e:
            return row | {"status": "download_error", "error": repr(e)[:300]}
        stem = Path(name).stem
        image_path = root / cfg.paths.images / str(ph.visit) / f"{stem}.jpg"
        part = root / cfg.paths.parts / str(ph.visit) / f"{stem}.parquet"
        p = by_photo[name].reset_index(drop=True).assign(point_index=lambda d: np.arange(len(d)))
        return row | process_photo(data, p, cfg, image_path, part)

    t0, n_ok = time.monotonic(), 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(one, n) for n in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            append_log(log_path, row)
            n_ok += row["status"] == "ok"
            if k % 25 == 0 or k == len(todo):
                log.info("%d/%d photos (%d ok), %.1f s per photo", k, len(todo), n_ok,
                         (time.monotonic() - t0) / k)  # fmt: skip
    result = read_log(log_path)
    log.info("log: %s", result["status"].value_counts().to_dict())
    return result


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/noaa_photos.yaml")
    parser.add_argument("--root", default=".", help="data root, e.g. a Google Drive folder")
    parser.add_argument("--step", choices=["list", "fetch"], default="list")
    parser.add_argument("--limit", type=int, default=None, help="fetch at most this many photos")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    run(Path(args.root), OmegaConf.load(args.config), args.step, args.limit, args.workers)


if __name__ == "__main__":
    main()
