"""NOAA photo fetcher against a local web server that mimics an NCEI archive folder (an
"Index of" listing, a zip of photos and a loose JPEG), with HTTP range requests."""

import io
import json
import os
import re
import threading
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from PIL import Image

from reefwatch.data.noaa_photos import HttpRangeFile, list_index, run


class RangeHandler(SimpleHTTPRequestHandler):
    """Static files with Range support (the standard handler ignores Range)."""

    ranges = []  # every range request seen, to check that zips are not downloaded whole

    def log_message(self, *args):
        pass

    def do_GET(self):
        m = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        path = self.translate_path(self.path)
        if m and os.path.isfile(path):
            data = open(path, "rb").read()
            start, end = int(m[1]), min(int(m[2]), len(data) - 1)
            RangeHandler.ranges.append((self.path, start, end))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            self.wfile.write(data[start : end + 1])
            return
        super().do_GET()


def jpeg(w=2000, h=1500, seed=0):
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


@pytest.fixture
def server(tmp_path):
    site = tmp_path / "www"
    archive = site / "data" / "oceans" / "archive"
    for arc in ("arc0001", "arc0003"):
        (archive / arc / "0000009").mkdir(parents=True)  # other accessions
    data = archive / "arc0002" / "0000001" / "1.1" / "data" / "0-data"
    (data / "loose").mkdir(parents=True)
    with zipfile.ZipFile(data / "IMAGES_2015.zip", "w") as z:
        z.writestr("IMAGES/A_2015_A_1.JPG", jpeg(seed=1))
        z.writestr("IMAGES/A_2015_A_2.JPG", jpeg(seed=2))
        z.writestr("IMAGES/OTHER_2015_A_1.JPG", b"x" * 30_000_000)  # big, never needed
    (data / "loose" / "A_2019_A_1.jpg").write_bytes(jpeg(seed=3))
    (data / "loose" / "A_2019_A_2.jpg").write_bytes(b"not a jpeg")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeHandler, directory=str(site)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def tables(root):
    rows = []
    for visit, year, photo in [(1, 2015, 1), (1, 2015, 2), (1, 2015, 3), (2, 2019, 1),
                               (2, 2019, 2), (3, 2016, 1)]:  # fmt: skip
        for i in range(3):
            rows.append({"REGION_NAME": "Test Region", "SITE": "A", "SITEVISITID": visit,
                         "survey_year": year, "Image_name": f"A_{year}_A_{photo}.JPG",
                         "x_pos": 100 + 500 * i, "y_pos": 700, "expert": i != 2,
                         "l1": "hard_coral"})  # fmt: skip
    pts = pd.DataFrame(rows)
    pts.loc[0, "x_pos"] = 5000  # outside a 2000 px wide photo
    labels = pd.DataFrame({"site": ["A", "A"], "visit_t0": [1, 2], "visit_t1": [2, 3],
                           "label": ["CHANGE", "NO_CHANGE"]})  # fmt: skip
    interim = root / "data" / "interim"
    interim.mkdir(parents=True)
    pts.to_parquet(interim / "noaa_points.parquet")
    labels.to_parquet(interim / "noaa_change_labels.parquet")


def config(url):
    cfg = OmegaConf.load("configs/noaa_photos.yaml")
    cfg.regions = {"Test Region": "test"}
    cfg.accessions = {"test": {2015: 1, 2019: 1}}  # 2016 has no accession
    cfg.archive_root = f"{url}/data/oceans/archive/"
    return cfg


def test_range_file_reads_like_a_local_file(server):
    import requests

    url = f"{server}/data/oceans/archive/arc0002/0000001/1.1/data/0-data/loose/A_2019_A_1.jpg"
    f = HttpRangeFile(url, requests.Session(), block=1000)
    whole = requests.get(url).content
    assert f.size == len(whole)
    f.seek(1234)
    assert f.read(5000) == whole[1234:6234]
    f.seek(-10, io.SEEK_END)
    assert f.read() == whole[-10:]


def test_list_index_recurses_and_stays_inside(server):
    import requests

    folder = f"{server}/data/oceans/archive/arc0002/0000001/"
    names = sorted(f["name"] for f in list_index(folder, requests.Session()))
    assert names == ["A_2019_A_1.jpg", "A_2019_A_2.jpg", "IMAGES_2015.zip"]


def test_list_and_fetch(server, tmp_path):
    root = tmp_path / "drive"
    tables(root)
    cfg = config(server)
    summary = run(root, cfg, "list")
    assert set(summary["photos"]) == {3, 2, 1}
    # The accession's arc folder was found by scanning the arc pages, and cached.
    cache = json.loads((root / "data/interim/noaa_archive_folders.json").read_text())
    assert cache == {"0000001": f"{server}/data/oceans/archive/arc0002/0000001/"}

    RangeHandler.ranges.clear()
    logged = run(root, cfg, "fetch", workers=2).set_index("Image_name")
    st = logged["status"].to_dict()
    assert st == {"A_2015_A_1.JPG": "ok", "A_2015_A_2.JPG": "ok", "A_2015_A_3.JPG": "not_found",
                  "A_2019_A_1.JPG": "ok", "A_2019_A_2.JPG": "decode_error",
                  "A_2016_A_1.JPG": "no_accession"}  # fmt: skip
    # The 30 MB member nobody needs is never read: only the two needed photos (about 2.5 MB of
    # noise each) plus a few 1 MB read-ahead blocks come over the wire.
    zip_bytes = sum(e - s + 1 for p, s, e in RangeHandler.ranges if p.endswith(".zip"))
    assert zip_bytes < 15_000_000

    one = logged.loc["A_2015_A_1.JPG"]
    assert (int(one.width), int(one.height)) == (2000, 1500)
    assert int(one.n_patches) == 2 and int(one.n_outside) == 1
    small = Image.open(root / "data/raw/noaa/images/1/A_2015_A_1.jpg")
    assert max(small.size) == 1024
    part = pd.read_parquet(root / "data/patches/noaa/1/A_2015_A_1.parquet")
    assert list(part["patch_status"]) == ["outside_image", "ok", "ok"]
    assert list(part["expert"]) == [True, True, False]
    assert Image.open(io.BytesIO(part["jpeg"][1])).size == (256, 256)

    # A rerun only retries what failed.
    again = run(root, cfg, "fetch", workers=2)
    assert (again["status"] == "ok").sum() == 3 and len(again) == 9


def test_find_archive_folders_uses_the_cache(server, tmp_path):
    import requests

    from reefwatch.data.noaa_photos import find_archive_folders

    cache = tmp_path / "folders.json"
    cache.write_text(json.dumps({"0000005": "https://example.org/arc9/0000005/"}))
    root = f"{server}/data/oceans/archive/"
    got = find_archive_folders({"0000001", "0000005", "0000404"}, requests.Session(), root, cache)
    assert got == {"0000001": f"{root}arc0002/0000001/",
                   "0000005": "https://example.org/arc9/0000005/"}  # fmt: skip
