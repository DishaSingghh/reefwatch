"""Patch cutting and the fetch/resume/pack loop, with a fake CoralNet client and tiny images."""

import io

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from PIL import Image

from reefwatch.data.coralnet import FetchError, SourcePrivate
from reefwatch.data.fetch_patches import (
    crop_patch,
    cut_patches,
    fetch_tier,
    pack_tier,
    read_log,
)

CFG = OmegaConf.create({"patches": {"crop_px": 16, "store_px": 8, "jpeg_quality": 90}})


def gradient(h=40, w=60):
    """Image whose red channel encodes x and green encodes y, so crops are easy to check."""
    y, x = np.mgrid[0:h, 0:w]
    return np.dstack([x * 4, y * 4, np.zeros_like(x)]).astype(np.uint8)


def test_crop_is_centred_on_point():
    img = gradient()
    patch = crop_patch(img, row=20, col=30, crop_px=16, store_px=16)
    assert patch.shape == (16, 16, 3)
    # Row 20 / column 30 sits at index 8 (= crop_px // 2) of the crop.
    assert patch[8, 8, 0] == 30 * 4 and patch[8, 8, 1] == 20 * 4


def test_edge_point_is_mirrored_not_shifted():
    img = gradient()
    patch = crop_patch(img, row=0, col=0, crop_px=16, store_px=16)
    assert patch.shape == (16, 16, 3)
    assert patch[8, 8, 0] == 0 and patch[8, 8, 1] == 0  # point still in the centre
    assert patch[8, 7, 0] == patch[8, 9, 0]  # mirror image around the point


def test_cut_patches_keeps_every_point():
    pts = pd.DataFrame({"Row": [20, 0, 999], "Column": [30, 0, 5], "Sorted_ReefNet_label": "x"})
    out = cut_patches(gradient(), pts, crop_px=16, store_px=8, quality=90)
    assert len(out) == 3  # outside-image point is kept with a status, not dropped
    assert out["patch_status"].tolist() == ["ok", "ok", "outside_image"]
    assert out["padded"].tolist() == [False, True, False]
    assert out["jpeg"].iloc[2] is None
    assert Image.open(io.BytesIO(out["jpeg"].iloc[0])).size == (8, 8)


class FakeClient:
    """Stands in for CoralNetClient: a dict of source_id -> {stem: (image_id, name, bytes)}."""

    def __init__(self, sources, private=(), flaky=()):
        self.sources, self.private, self.flaky = sources, set(private), set(flaky)
        self.urls = {}
        self.searches = 0

    def find_image(self, source_id, image_name):
        self.searches += 1
        if source_id in self.private:
            raise SourcePrivate(str(source_id))
        stem = image_name.rsplit(".", 1)[0].lower()
        if stem in self.flaky:
            raise FetchError("HTTP 503")
        hit = self.sources.get(source_id, {}).get(stem)
        if hit is None:
            return []
        self.urls[hit[0]] = hit[2]
        return [(hit[0], hit[1])]

    def original_url(self, image_id):
        return image_id

    def download(self, url):
        return self.urls[url]


def png_bytes(h=40, w=60):
    buf = io.BytesIO()
    Image.fromarray(gradient(h, w)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def world(tmp_path):
    subset = pd.DataFrame(
        {
            "CoralNet_source": ["A", "A", "B", "C", "A"],
            "Image_name": ["a1.png", "a2.png", "b1.png", "c1.png", "a3.png"],
        }
    )
    rows = []
    for s, n in subset.itertuples(index=False):
        for r, c in [(10, 10), (20, 30)]:
            rows.append((s, n, r, c, "Porites", "PORI", "Hard coral", "Train", "2400"))
    points = pd.DataFrame(
        rows,
        columns=[
            "CoralNet_source",
            "Image_name",
            "Row",
            "Column",
            "Sorted_ReefNet_label",
            "CoralNet_label",
            "Broad_category",
            "Train_or_Test",
            "Resolution",
        ],
    )
    points.loc[points["Image_name"] == "a3.png", "Resolution"] = "999"  # wrong size on record
    client = FakeClient(
        {
            1: {
                "a1": (11, "a1.JPG", png_bytes()),
                "a2": (12, "a2.JPG", png_bytes()),
                "a3": (13, "a3.JPG", png_bytes()),
            }
        },
        private={2},
        flaky={"a2"},
    )
    return {
        "subset": subset,
        "points": points,
        "ids": {"A": 1, "B": 2},  # C has no source ID
        "client": client,
        "log": tmp_path / "log.csv",
        "parts": tmp_path / "parts",
        "out": tmp_path / "shards",
    }


def run(w, **kw):
    return fetch_tier(
        w["subset"], w["points"], w["ids"], w["client"], CFG, w["log"], w["parts"], **kw
    )


def test_every_image_gets_a_status(world):
    counts = run(world)
    log = read_log(world["log"]).set_index("Image_name")["status"]
    assert log.to_dict() == {
        "a1.png": "ok",
        "a2.png": "download_error",
        "b1.png": "source_private",
        "c1.png": "no_source_id",
        "a3.png": "size_mismatch",
    }
    assert counts.sum() == 5
    assert (world["parts"] / "1" / "11.parquet").exists()


def test_rerun_skips_finished_and_retries_errors(world):
    run(world)
    world["client"].flaky.clear()
    before = world["client"].searches
    counts = run(world)
    assert counts.to_dict() == {"ok": 1}  # only a2 (the network error) is tried again
    assert world["client"].searches == before + 1
    assert read_log(world["log"]).set_index("Image_name").loc["a2.png", "status"] == "ok"


def test_missing_patch_file_is_refetched(world):
    run(world)
    (world["parts"] / "1" / "11.parquet").unlink()
    assert run(world).get("ok") == 1


def test_limit_caps_the_run(world):
    assert run(world, limit=2).sum() == 2


def test_pack_writes_shards_in_subset_order(world):
    world["client"].flaky.clear()
    run(world)
    n = pack_tier(world["subset"], world["log"], world["parts"], world["out"], shard_size=2)
    assert n == 4  # two ok images x two points
    shards = sorted(world["out"].glob("patches_*.parquet"))
    assert len(shards) == 2  # an image is never split across shards
    df = pd.concat(pd.read_parquet(s) for s in shards)
    assert df["Image_name"].tolist() == ["a1.png", "a1.png", "a2.png", "a2.png"]
    assert {"jpeg", "patch_status", "source_id", "image_id", "Sorted_ReefNet_label"} <= set(df)
    # Packing again replaces the old shards instead of adding to them.
    assert pack_tier(world["subset"], world["log"], world["parts"], world["out"], 100) == 4
    assert len(list(world["out"].glob("patches_*.parquet"))) == 1


def test_parallel_downloads_give_the_same_log(world):
    # Several download threads must still give one log line per image with the same statuses.
    counts = run(world, workers=3)
    assert counts.sum() == 5
    log = read_log(world["log"]).set_index("Image_name")["status"]
    assert log["a1.png"] == "ok" and log["b1.png"] == "source_private"
    assert len(read_log(world["log"])) == 5
