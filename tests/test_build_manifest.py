"""Manifest building on a tiny fake data root: statuses, duplicates and point rows."""

import pandas as pd
import pytest
from omegaconf import OmegaConf

from reefwatch.data.build_manifest import main
from reefwatch.data.fetch_patches import LOG_COLUMNS

KEY = ["CoralNet_source", "Image_name"]


def write_part(parts, sid, iid, source, name, labels):
    n = len(labels)
    df = pd.DataFrame(
        {
            "CoralNet_source": source,
            "Image_name": name,
            "source_id": sid,
            "image_id": iid,
            "Row": range(n),
            "Column": range(n),
            "Sorted_ReefNet_label": labels,
            "CoralNet_label": "x",
            "Broad_category": "Hard corals",
            "Train_or_Test": "Train",
            "point_index": range(n),
            "patch_status": ["ok"] * (n - 1) + ["outside_image"],
            "padded": False,
            "jpeg": [b"jpg"] * n,
        }
    )
    path = parts / str(sid) / f"{iid}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


@pytest.fixture
def root(tmp_path):
    interim, parts = tmp_path / "interim", tmp_path / "parts"
    interim.mkdir()
    pd.DataFrame({"CoralNet_source": ["A", "A", "B"], "Image_name": ["a1.png", "a2.png", "b1.png"],
                  "n_points": [3, 3, 2]}).to_parquet(interim / "subset_S.parquet")  # fmt: skip
    pd.DataFrame({"CoralNet_source": ["A", "C"], "Image_name": ["t1.png", "c1.png"],
                  "n_points": [3, 2]}).to_parquet(interim / "subset_test.parquet")  # fmt: skip
    log = pd.DataFrame(
        [
            # a1 and t1 are the same photo (1 bit apart): the training copy a1 goes.
            {"CoralNet_source": "A", "Image_name": "a1.png", "source_id": 1, "image_id": 11,
             "status": "ok", "phash": "0000000000000000", "n_patches": 2},
            {"CoralNet_source": "A", "Image_name": "a2.png", "source_id": 1, "image_id": 12,
             "status": "ok", "phash": "ffffffff00000000", "n_patches": 2},
            {"CoralNet_source": "A", "Image_name": "t1.png", "source_id": 1, "image_id": 13,
             "status": "ok", "phash": "0000000000000001", "n_patches": 2},
            {"CoralNet_source": "B", "Image_name": "b1.png", "source_id": 2,
             "status": "source_private"},
            # c1 is ok in the log, but its patch file is missing.
            {"CoralNet_source": "C", "Image_name": "c1.png", "source_id": 3, "image_id": 31,
             "status": "ok", "phash": "00000000ffffffff", "n_patches": 1},
        ]
    )  # fmt: skip
    log.reindex(columns=LOG_COLUMNS).to_csv(interim / "log.csv", index=False)
    write_part(parts, 1, 11, "A", "a1.png", ["Porites", "Porites", "Porites"])
    write_part(parts, 1, 12, "A", "a2.png", ["Porites", "Sediment", "Porites"])
    write_part(parts, 1, 13, "A", "t1.png", ["Porites", "Porites", "Porites"])
    cfg = OmegaConf.load("configs/data.yaml")
    cfg.paths.interim = "interim"
    cfg.paths.manifests = "manifests"
    cfg.coralnet.parts = "parts"
    cfg.coralnet.fetch_log = "interim/log.csv"
    cfg.subset.label_xlsx = "missing.xlsx"
    OmegaConf.save(cfg, tmp_path / "data.yaml")
    return tmp_path


def run(root, *extra):
    main(["--config", str(root / "data.yaml"), "--root", str(root), "--tiers", "S", "test",
          "--threshold", "2", *extra])  # fmt: skip
    m = root / "manifests"
    return pd.read_parquet(m / "images.parquet"), pd.read_parquet(m / "points.parquet")


def test_every_image_has_a_status(root):
    img, _ = run(root)
    status = img.set_index("Image_name")["status"].to_dict()
    assert status == {
        "a1.png": "duplicate",
        "a2.png": "ok",
        "b1.png": "source_private",
        "t1.png": "ok",
        "c1.png": "missing_part",
    }
    a1 = img.set_index("Image_name").loc["a1.png"]
    assert a1["dup_of"] == "A/t1.png" and not a1["keep"]
    assert img.set_index("Image_name").loc["t1.png", "pool"] == "test"
    assert img["in_S"].sum() == 3 and img["in_test"].sum() == 2


def test_points_keep_duplicates_but_mark_them_unusable(root):
    _, pts = run(root)
    assert len(pts) == 9  # three images with patch files, three points each
    usable = pts.groupby("Image_name")["usable"].sum().to_dict()
    assert usable == {"a1.png": 0, "a2.png": 2, "t1.png": 2}  # outside_image never usable
    assert pts["patch_id"].iloc[0] == "1/11/0"
    sand = pts[pts["Sorted_ReefNet_label"] == "Sediment"].iloc[0]
    assert sand["l1"] == "sand_rubble" and sand["l2"] == -1
    assert set(pts.loc[pts["Sorted_ReefNet_label"] == "Porites", "class"]) == {"L2:Porites"}
    assert "jpeg" not in pts


def test_review_files(root):
    run(root)
    pairs = pd.read_csv(root / "manifests" / "dup_pairs.csv")
    first = pairs.iloc[0]
    assert first["dist"] == 1 and {first["pool_a"], first["pool_b"]} == {"train", "test"}
    assert first["url_a"].endswith("/image/11/view/")
    table = pd.read_csv(root / "manifests" / "dedup_thresholds.csv")
    assert table.loc[table["threshold"] == 1, "images_dropped"].item() == 1


def test_version_2_writes_its_own_folder_and_keeps_version_1_test_images(root):
    img1, _ = run(root)
    cfg = OmegaConf.load(root / "data.yaml")
    cfg.paths.splits = "splits"
    OmegaConf.save(cfg, root / "data.yaml")
    with pytest.raises(SystemExit, match="official_test.txt"):
        run(root, "--version", "v2")
    (root / "splits").mkdir()
    # Version 1's official test list: t1. Version 2 keeps it, and drops its training copy a1.
    (root / "splits" / "official_test.txt").write_text("1/13\n")
    main(["--config", str(root / "data.yaml"), "--root", str(root), "--tiers", "S", "test",
          "--threshold", "2", "--version", "v2"])  # fmt: skip
    img2 = pd.read_parquet(root / "manifests_v2" / "images.parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(root / "manifests" / "images.parquet"), img1)
    assert (
        img2.set_index("Image_name")["status"].to_dict()
        == img1.set_index("Image_name")["status"].to_dict()
    )
