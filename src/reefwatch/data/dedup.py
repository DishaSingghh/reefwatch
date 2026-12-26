"""Find duplicate and near-duplicate images from their perceptual hashes (pHash).

Why: CoralNet sources often hold the same photo twice (re-uploads, copies shared between
projects) or near-identical shots of one spot. If one copy lands in training and the other in
the test set, the test score is inflated. So every group of look-alike images keeps one member.

How:

1. Every image has a 64-bit pHash (written by ``fetch_patches``). Two images are linked when
   their hashes differ in at most ``threshold`` bits (Hamming distance), or when they are the same
   CoralNet image (same ``source_id`` and ``image_id``) listed under two ReefNet names.
2. Linked images form groups (connected components, so A~B and B~C puts A, B, C together).
3. Each group keeps one image. Test-pool images come first, so a training copy of a test image is
   the one removed; then the image with the most patches; then the name, for a fixed order.
4. Optionally some images are ``protected``: always kept, and first in their group. A later
   version protects the test images version 1 was scored on, so adding training images can
   never remove one of them (by linking two of them through a new look-alike); every training
   image linked to one is still removed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["CoralNet_source", "Image_name"]


def phash_to_uint64(hashes: pd.Series) -> np.ndarray:
    """Hex pHash strings (16 hex digits) to uint64. Raises on empty or malformed values."""
    return np.array([int(h, 16) for h in hashes], dtype=np.uint64)


def close_pairs(hashes: np.ndarray, max_dist: int, chunk: int = 512) -> pd.DataFrame:
    """All pairs (i < j) whose hashes differ in at most ``max_dist`` bits.

    Compares every image with every other in blocks of ``chunk`` rows, so 10,000 images
    (50 million pairs) take a few seconds and little memory. Returns columns i, j, dist.
    """
    hashes = np.asarray(hashes, dtype=np.uint64)
    n = len(hashes)
    out_i, out_j, out_d = [], [], []
    for start in range(0, n, chunk):
        block = hashes[start : start + chunk]
        dist = np.bitwise_count(block[:, None] ^ hashes[None, :])
        ii, jj = np.nonzero(dist <= max_dist)
        ii = ii + start
        keep = ii < jj  # each pair once, and no image with itself
        out_i.append(ii[keep])
        out_j.append(jj[keep])
        out_d.append(dist[ii[keep] - start, jj[keep]])
    if not out_i:
        return pd.DataFrame({"i": [], "j": [], "dist": []}, dtype=np.int64)
    return pd.DataFrame(
        {
            "i": np.concatenate(out_i).astype(np.int64),
            "j": np.concatenate(out_j).astype(np.int64),
            "dist": np.concatenate(out_d).astype(np.int64),
        }
    )


def connected_groups(n: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Group id per item (0..n-1) from links i[k]--j[k], via union-find.

    Items with no link get their own group. Group ids are the smallest member index.
    """
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving keeps the trees shallow
            x = parent[x]
        return x

    for a, b in zip(i, j, strict=True):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(x) for x in range(n)])


def find_duplicates(images: pd.DataFrame, threshold: int,
                    protected: np.ndarray | None = None) -> pd.DataFrame:  # fmt: skip
    """Mark duplicates among ``images``.

    ``images`` needs CoralNet_source, Image_name, source_id, image_id, phash, pool ("train" or
    "test") and n_patches. ``protected``: optional boolean array (aligned to ``images``) of
    images that are always kept. Returns a frame aligned to ``images`` (same index) with:

    - ``dup_group``: id shared by look-alike images, -1 for images with no look-alike;
    - ``dup_keep``: False for the images to drop;
    - ``dup_of``: "<source>/<image name>" of the image kept in the group (empty when kept);
    - ``dup_dist``: smallest Hamming distance to any other member (-1 when alone);
    - ``dup_reason``: "same_coralnet_image" or "phash<=<threshold>" for dropped images.
    """
    df = images.reset_index(drop=True)
    n = len(df)
    hashes = phash_to_uint64(df["phash"])
    pairs = close_pairs(hashes, threshold)

    same = df.groupby(["source_id", "image_id"]).indices
    same_i, same_j = [], []
    for idx in same.values():
        same_i += [idx[0]] * (len(idx) - 1)
        same_j += list(idx[1:])
    i = np.concatenate([pairs["i"].to_numpy(), np.array(same_i, dtype=np.int64)])
    j = np.concatenate([pairs["j"].to_numpy(), np.array(same_j, dtype=np.int64)])
    group = connected_groups(n, i, j)

    min_dist = np.full(n, -1, dtype=np.int64)
    for a, b, d in zip(i, j, np.bitwise_count(hashes[i] ^ hashes[j]), strict=True):
        for x in (a, b):
            if min_dist[x] < 0 or d < min_dist[x]:
                min_dist[x] = d

    keep_always = np.zeros(n, bool) if protected is None else np.asarray(protected, bool)
    # Order inside a group: protected first, test next, more patches first, then by name.
    order = df.assign(
        _prot=(~keep_always).astype(int),
        _test=(df["pool"].str.lower() != "test").astype(int),
        _np=-pd.to_numeric(df["n_patches"], errors="coerce").fillna(0),
        _g=group,
    ).sort_values(["_g", "_prot", "_test", "_np", *KEY])
    first = order.groupby("_g").head(1)
    keeper = pd.Series(first.index, index=first["_g"])
    size = pd.Series(group).map(pd.Series(group).value_counts())

    keep_idx = keeper.reindex(group).to_numpy()
    dup_keep = (keep_idx == np.arange(n)) | keep_always
    names = df["CoralNet_source"].astype(str) + "/" + df["Image_name"].astype(str)
    dup_of = np.where(dup_keep, "", names.to_numpy()[keep_idx])
    cn_image = (df["source_id"].astype(str) + "/" + df["image_id"].astype(str)).to_numpy()
    same_image = cn_image == cn_image[keep_idx]
    reason = np.where(
        dup_keep, "", np.where(same_image, "same_coralnet_image", f"phash<={threshold}")
    )
    return pd.DataFrame(
        {
            "dup_group": np.where(size.to_numpy() > 1, group, -1),
            "dup_keep": dup_keep,
            "dup_of": dup_of,
            "dup_dist": min_dist,
            "dup_reason": reason,
        },
        index=images.index,
    )


def threshold_table(hashes: np.ndarray, max_dist: int = 16) -> pd.DataFrame:
    """For each threshold 0..max_dist: pairs at exactly that distance, and how many images
    would be dropped (images minus groups) if it were the threshold. Helps pick the threshold."""
    hashes = np.asarray(hashes, dtype=np.uint64)
    pairs = close_pairs(hashes, max_dist)
    rows = []
    for t in range(max_dist + 1):
        p = pairs[pairs["dist"] <= t]
        groups = connected_groups(len(hashes), p["i"].to_numpy(), p["j"].to_numpy())
        rows.append(
            {
                "threshold": t,
                "pairs_at_distance": int((pairs["dist"] == t).sum()),
                "images_dropped": int(len(hashes) - len(np.unique(groups))),
            }
        )
    return pd.DataFrame(rows)
