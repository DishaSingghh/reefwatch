"""Duplicate finding from pHashes: distances, groups and which copy is kept."""

import numpy as np
import pandas as pd

from reefwatch.data.dedup import (
    close_pairs,
    connected_groups,
    find_duplicates,
    phash_to_uint64,
    threshold_table,
)


def test_close_pairs_counts_differing_bits():
    hashes = np.array([0b0000, 0b0001, 0b0111, 0xFFFF], dtype=np.uint64)
    pairs = close_pairs(hashes, max_dist=2)
    assert pairs.values.tolist() == [[0, 1, 1], [1, 2, 2]]  # each pair once, i < j


def test_close_pairs_same_result_in_small_chunks():
    rng = np.random.default_rng(0)
    hashes = rng.integers(0, 2**63, size=50, dtype=np.uint64)
    hashes[7] = hashes[30]  # one exact duplicate across chunk borders
    a = close_pairs(hashes, 20, chunk=4)
    b = close_pairs(hashes, 20, chunk=1000)
    pd.testing.assert_frame_equal(a.sort_values(["i", "j"]).reset_index(drop=True), b)
    assert [7, 30, 0] in a.values.tolist()


def test_groups_follow_chains():
    groups = connected_groups(5, np.array([0, 3]), np.array([3, 4]))
    assert groups.tolist() == [0, 1, 2, 0, 0]


def images(**over):
    df = pd.DataFrame(
        {
            "CoralNet_source": ["A", "A", "B", "C", "C"],
            "Image_name": ["a1.png", "a2.png", "b1.png", "c1.png", "c2.png"],
            "source_id": [1, 1, 2, 3, 3],
            "image_id": [11, 12, 21, 31, 32],
            "phash": [
                "0000000000000000",
                "0000000000000003",
                "ffffffffffffffff",
                "00000000ffffffff",
                "00000000fffffff0",
            ],  # fmt: skip
            "pool": ["train", "train", "train", "train", "test"],
            "n_patches": [10, 30, 5, 50, 20],
        }
    )
    for k, v in over.items():
        df[k] = v
    return df


def test_keeps_copy_with_most_patches():
    out = find_duplicates(images(), threshold=2)
    assert out["dup_keep"].tolist() == [False, True, True, True, True]
    assert out.loc[0, "dup_of"] == "A/a2.png"
    assert out.loc[0, "dup_reason"] == "phash<=2"
    assert out.loc[0, "dup_group"] == out.loc[1, "dup_group"] != -1
    assert out.loc[2, "dup_group"] == -1 and out.loc[2, "dup_dist"] == -1
    assert out.loc[0, "dup_dist"] == 2


def test_test_copy_wins_over_training_copy():
    # c1 has more patches, but c2 is in the test pool, so the training copy c1 is removed.
    out = find_duplicates(images(), threshold=4)
    assert not out.loc[3, "dup_keep"]
    assert out.loc[4, "dup_keep"]
    assert out.loc[3, "dup_of"] == "C/c2.png"


def test_same_coralnet_image_is_a_duplicate_whatever_the_hash():
    df = images(image_id=[11, 12, 21, 31, 31], phash=["0" * 16, "f" * 16, "0f" * 8, "3" * 16,
                                                     "c" * 16])  # fmt: skip
    out = find_duplicates(df, threshold=0)
    assert out.loc[3, "dup_reason"] == "same_coralnet_image"
    assert out["dup_keep"].sum() == 4


def test_threshold_table():
    hashes = phash_to_uint64(images()["phash"])
    table = threshold_table(hashes, max_dist=4)
    assert table["pairs_at_distance"].tolist() == [0, 0, 1, 0, 1]
    assert table["images_dropped"].tolist() == [0, 0, 1, 1, 2]


def test_protected_images_are_always_kept():
    # Two test images 4 bits apart (not linked at threshold 2) and a training image 2 bits from
    # each: the chain puts all three in one group, so normally one test image would be removed.
    df = pd.DataFrame(
        {
            "CoralNet_source": ["T", "T", "M"],
            "Image_name": ["t1.png", "t2.png", "m1.png"],
            "source_id": [1, 1, 2],
            "image_id": [1, 2, 3],
            "phash": ["0000000000000000", "000000000000000f", "0000000000000003"],
            "pool": ["test", "test", "train"],
            "n_patches": [10, 10, 99],
        }
    )
    plain = find_duplicates(df, threshold=2)
    assert plain["dup_keep"].tolist() == [True, False, False]
    kept = find_duplicates(df, threshold=2, protected=np.array([True, True, False]))
    assert kept["dup_keep"].tolist() == [True, True, False]  # the training look-alike still goes
    assert kept.loc[2, "dup_of"] == "T/t1.png" and kept.loc[1, "dup_of"] == ""
    # Without protected images the result is the same as before.
    same = find_duplicates(df, threshold=2, protected=np.zeros(3, bool))
    pd.testing.assert_frame_equal(same, plain)
