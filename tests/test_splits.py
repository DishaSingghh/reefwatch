"""Split assignment and the leakage checks (including a planted leak the checks must catch)."""

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from reefwatch.data.splits import (
    assign_splits,
    check_splits,
    class_counts,
    read_hashes,
    source_groups,
    write_lists,
)

CFG = OmegaConf.create({"seed": 42, "test_folds": 7, "holdout_folds": 5})


def manifest(n_sources=14, per_source=10, seed=0):
    rng = np.random.default_rng(seed)
    rows, pts = [], []
    iid = 0
    for s in range(n_sources):
        for k in range(per_source):
            iid += 1
            pool = "test" if k >= 8 else "train"  # 2 test-pool images per source
            rows.append({"CoralNet_source": f"src{s}", "Image_name": f"{iid}.png",
                         "source_id": 100 + s, "image_id": iid, "pool": pool,
                         "status": "ok", "dup_group": -1})  # fmt: skip
            cls = f"L2:G{rng.integers(0, 4)}"
            for p in range(3):
                pts.append({"source_id": 100 + s, "image_id": iid, "point_index": p,
                            "class": cls, "usable": True})  # fmt: skip
    img = pd.DataFrame(rows)
    img.loc[5, "status"] = "duplicate"
    img["image_id"] = img["image_id"].astype("Int64")
    pts = pd.DataFrame(pts)
    pts.loc[pts["image_id"] == 6, "usable"] = False  # points of a duplicate image are not usable
    return img, pts


def test_every_ok_image_gets_one_split_and_others_none():
    img, pts = manifest()
    sp = assign_splits(img, pts, CFG)
    assert sp.loc[5, "split_official"] == "" and sp.loc[5, "split_group"] == ""
    ok = sp.drop(index=5)
    assert set(ok["split_official"]) == {"train", "val", "cal", "test"}
    assert set(ok["split_group"]) == {"train", "val", "cal", "test"}
    assert check_splits(sp, pts) == []


def test_official_test_is_reefnet_test_pool():
    img, pts = manifest()
    sp = assign_splits(img, pts, CFG)
    used = sp[sp["split_official"] != ""]
    assert ((used["pool"] == "test") == (used["split_official"] == "test")).all()


def test_group_protocol_keeps_sources_whole():
    img, pts = manifest()
    sp = assign_splits(img, pts, CFG)
    used = sp[sp["split_group"] != ""]
    assert (used.groupby("CoralNet_source")["split_group"].nunique() == 1).all()
    assert 1 <= used.loc[used["split_group"] == "test", "CoralNet_source"].nunique() <= 3


def test_duplicate_group_merges_two_sources():
    img, _ = manifest(n_sources=3, per_source=2)
    img.loc[[0, 2], "dup_group"] = 7  # an image of src0 and one of src1 look alike
    groups = source_groups(img)
    assert groups[0] == groups[1] == groups[2] == groups[3] != groups[4]


def test_split_is_deterministic():
    img, pts = manifest()
    a, b = assign_splits(img, pts, CFG), assign_splits(img, pts, CFG)
    pd.testing.assert_frame_equal(a, b)


def test_checks_catch_a_planted_leak():
    img, pts = manifest()
    sp = assign_splits(img, pts, CFG)
    test_src = sp.loc[sp["split_group"] == "test", "group_id"].iloc[0]
    leak = sp.index[(sp["group_id"] == test_src)][0]
    sp.loc[leak, "split_group"] = "train"  # one image of a test source moved to train
    assert any("cross" in p for p in check_splits(sp, pts))
    sp2 = assign_splits(img, pts, CFG)
    sp2.loc[sp2["pool"] == "test", "split_official"] = "train"
    assert any("official" in p for p in check_splits(sp2, pts))


def test_test_set_is_frozen(tmp_path):
    img, pts = manifest()
    sp = assign_splits(img, pts, CFG)
    hashes = write_lists(sp, tmp_path)
    assert (tmp_path / "TEST_HASH.txt").read_text().split() == [
        "official",
        hashes["official"],
        "group",
        hashes["group"],
    ]
    assert (tmp_path / "group_test.txt").read_text().count("\n") == (
        sp["split_group"] == "test"
    ).sum()
    write_lists(sp, tmp_path)  # same split again is fine
    other = assign_splits(img, pts, OmegaConf.merge(CFG, {"seed": 1}))
    is_test = (other["split_official"] == "test") == (sp["split_official"] == "test")
    assert is_test.all()  # the official test set is the test pool, whatever the seed
    with pytest.raises(ValueError, match="group test set would change"):
        write_lists(other, tmp_path)
    write_lists(other, tmp_path, refreeze=("group",))  # never-scored group test may re-freeze
    moved = other.copy()
    moved.loc[moved.index[moved["split_official"] == "test"][0], "split_official"] = "train"
    with pytest.raises(ValueError, match="official test set would change"):
        write_lists(moved, tmp_path, refreeze=("group",))


def test_later_version_is_checked_against_version_1(tmp_path):
    img, pts = manifest()
    sp = assign_splits(img, pts, CFG)
    write_lists(sp, tmp_path / "v1")
    base = tmp_path / "v1" / "TEST_HASH.txt"
    other = assign_splits(img, pts, OmegaConf.merge(CFG, {"seed": 1}))
    # A new folder has no hashes of its own: version 1's apply.
    with pytest.raises(ValueError, match="group test set would change"):
        write_lists(other, tmp_path / "v2", baseline=base)
    assert not (tmp_path / "v2" / "TEST_HASH.txt").exists()
    h = write_lists(other, tmp_path / "v2", refreeze=("group",), baseline=base)
    assert (tmp_path / "v1" / "TEST_HASH.txt").read_text() == base.read_text()  # v1 untouched
    write_lists(other, tmp_path / "v2", baseline=base)  # the re-frozen group hash now holds
    moved = other.copy()
    moved.loc[moved.index[moved["split_official"] == "test"][0], "split_official"] = "train"
    with pytest.raises(ValueError, match="official test set would change"):
        write_lists(moved, tmp_path / "v2", refreeze=("group",), baseline=base)
    assert h["official"] == read_hashes(base)["official"]


def test_class_counts_cover_all_splits():
    img, pts = manifest()
    sp = assign_splits(img, pts, CFG)
    table = class_counts(sp, pts, "group")
    assert list(table.columns) == ["train", "val", "cal", "test"]
    assert table.to_numpy().sum() == len(pts) - 3
