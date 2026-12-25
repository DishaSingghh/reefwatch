"""NOAA quality and registration step on a tiny fake visit set (real ORB, small images)."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from reefwatch.comparability.noaa_pairs import (
    main,
    negative_pairs,
    photo_table,
    same_quadrat_pairs,
    summary,
)
from tests.test_quality import texture
from tests.test_registration import warp


@pytest.fixture
def root(tmp_path):
    """Site S, visits 1 (2015) and 2 (2018), 8 quadrats each. Quadrat k shows the same reef at
    both visits (moved a little); different quadrats show different reef."""
    rows, log = [], []
    for visit, year in ((1, 2015), (2, 2018)):
        folder = tmp_path / "data/raw/noaa/images" / str(visit)
        folder.mkdir(parents=True)
        for k in range(8):
            name = f"S_{year}_A_{k + 1}.JPG"
            img = texture(300, 400, seed=k)
            if visit == 2:
                img = warp(img, angle=2.0, shift=(8, -5))[0]
            cv2.imwrite(
                str(folder / f"S_{year}_A_{k + 1}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            )
            row = {"SITE": "S", "SITEVISITID": visit, "survey_year": year, "Image_name": name,
                   "replicate": "A", "PHOTOID": k + 1, "quadrat_id": f"S/A/{k + 1}",
                   "l1": "hard_coral", "expert": True}  # fmt: skip
            rows += [row] * 3
            log.append(
                {"Image_name": name, "status": "ok" if (visit, k) != (2, 7) else "not_found"}
            )
    interim = tmp_path / "data/interim"
    interim.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(interim / "noaa_points.parquet")
    pd.DataFrame(log).to_csv(interim / "noaa_photo_log.csv", index=False)
    labels = {"site": ["S"], "visit_t0": [1], "visit_t1": [2], "label": ["NO_CHANGE"]}
    pd.DataFrame(labels).to_parquet(interim / "noaa_change_labels.parquet")
    return tmp_path


def test_pair_tables(root):
    points = pd.read_parquet(root / "data/interim/noaa_points.parquet")
    log = pd.read_csv(root / "data/interim/noaa_photo_log.csv")
    photos = photo_table(points, log, root / "data/raw/noaa/images")
    assert len(photos) == 15  # one photo was not fetched
    labels = pd.read_parquet(root / "data/interim/noaa_change_labels.parquet")
    same = same_quadrat_pairs(photos, labels)
    assert len(same) == 7 and (same["image_a"].str[:6] == "S_2015").all()
    neg = negative_pairs(photos, [1, 2], min_gap=5, per_visit=4)
    # Gaps of 5+ among photos 1-8: 6 candidates (4 drawn); among 1-7 at visit 2: only 3.
    assert len(neg) == 7 and (neg["visit_a"] == neg["visit_b"]).all()
    pid = lambda s: s.str.extract(r"_(\d+)\.JPG")[0].astype(int)  # noqa: E731
    assert (abs(pid(neg["image_a"]) - pid(neg["image_b"])) >= 5).all()
    again = negative_pairs(photos, [1, 2], min_gap=5, per_visit=4)
    assert again["image_b"].tolist() == neg["image_b"].tolist()  # fixed seed


def test_quality_register_and_summary(root, monkeypatch, tmp_path):
    cfg = tmp_path / "comparability.yaml"
    text = open("configs/comparability.yaml").read().replace("long_side: 1024", "long_side: 400")
    cfg.write_text(text.replace("neg_per_visit: 10", "neg_per_visit: 6"))
    common = ["--root", str(root), "--comparability-config", str(cfg), "--workers", "1"]
    main([*common, "--step", "quality"])
    q = pd.read_parquet(root / "data/interim/noaa_quality.parquet")
    assert len(q) == 15 and q["log_lapvar"].notna().all()
    main([*common, "--step", "quality"])  # nothing left to do: same file
    assert len(pd.read_parquet(root / "data/interim/noaa_quality.parquet")) == 15

    main([*common, "--step", "register"])
    reg = pd.read_parquet(root / "data/interim/noaa_registration.parquet")
    same, neg = reg[reg["kind"] == "same_quadrat"], reg[reg["kind"] == "negative"]
    assert len(same) == 7 and len(neg) == 9
    assert (same["status"] == "OK").all() and (neg["status"] == "FAIL").all()
    s = json.loads((root / "data/interim/noaa_registration_summary.json").read_text())
    assert s["same_quadrat_above_threshold"] == 1.0
    assert s["inlier_ratio_threshold"] < same["inlier_ratio"].min()


def test_summary_without_pairs():
    reg = pd.DataFrame({"kind": ["negative"], "status": ["ERROR"], "inlier_ratio": [np.nan]})
    assert summary(reg, type("C", (), {"reject": 0.95})())["errors"] == 1
