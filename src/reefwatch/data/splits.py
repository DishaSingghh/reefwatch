"""Assign every usable image to train, val, cal or test, under two protocols.

- ``official``: ReefNet's own split. Images from the test tier (ReefNet ``Train_or_Test = Test``)
  are test; the training tier is divided into train / val / cal image by image, stratified by
  each image's most common class. Comparable with ReefNet's within-source numbers.
- ``group``: an honest cross-source split. Whole sources (merged when a duplicate group links
  two sources) go to one split only: about 1/7 of them to test, then 1/5 of the rest is divided
  into val and cal, the remainder is train.

Why a ``cal`` split: temperature scaling and conformal thresholds must be fitted on images that
neither trained the model nor chose its settings.

Only images with ``status == "ok"`` in ``images.parquet`` get a split; the others keep an empty
value. The test image lists are hashed into ``data/splits/TEST_HASH.txt``; once that file exists
the script refuses to change a protocol's test set unless ``--refreeze <protocol>`` is given, which
is only for a test set that was never scored (record why in docs/DECISIONS.md).

A later version (``--version v2``) reads ``data/manifests_v2`` and writes ``data/splits_v2``, so
version 1's lists stay as they are. Its test sets are checked against version 1's hashes too: the
official test set, which version 1 was scored on, can never change.

Run:  python -m reefwatch.data.splits [--root DIR] [--version v2 --refreeze group]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedGroupKFold

from reefwatch.data.dedup import connected_groups
from reefwatch.evaluation.versions import FIRST, versioned

log = logging.getLogger(__name__)
SPLITS = ["train", "val", "cal", "test"]
PROTOCOLS = ["official", "group"]


def image_uid(df: pd.DataFrame) -> pd.Series:
    """Stable image id "<source_id>/<image_id>" (CoralNet numbers)."""
    return df["source_id"].astype(str) + "/" + df["image_id"].astype(str)


def source_groups(img: pd.DataFrame) -> pd.Series:
    """Group id per image: its source, merged with every source it shares a duplicate group with."""
    df = img.reset_index(drop=True)
    pos = np.arange(len(df))
    links_i, links_j = [], []

    def link_all(keys: np.ndarray, mask: np.ndarray) -> None:
        # Link every member of a key to the first member: enough for connected components.
        for members in pd.Series(pos[mask]).groupby(keys[mask]).agg(list):
            links_i.extend([members[0]] * (len(members) - 1))
            links_j.extend(members[1:])

    link_all(df["CoralNet_source"].astype(str).to_numpy(), np.ones(len(df), dtype=bool))
    dup = df["dup_group"].to_numpy()
    link_all(dup, dup >= 0)
    groups = connected_groups(len(df), np.array(links_i, int), np.array(links_j, int))
    return pd.Series(groups, index=img.index, name="group_id")


def dominant_class(points: pd.DataFrame) -> pd.Series:
    """Most common ``class`` among each image's usable points, indexed by image uid.
    Ties go to the alphabetically first class, so the result never depends on row order."""
    pts = points[points["usable"] & points["class"].notna()]
    counts = pts.groupby([image_uid(pts), "class"]).size().rename("n").reset_index()
    counts.columns = ["uid", "class", "n"]
    counts = counts.sort_values(["uid", "n", "class"], ascending=[True, False, True])
    return counts.drop_duplicates("uid").set_index("uid")["class"]


def _holdout(y: pd.Series, groups: pd.Series, n_splits: int, seed: int) -> np.ndarray:
    """Boolean mask of one fold (about 1/n_splits) chosen by StratifiedGroupKFold."""
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, hold = next(folds.split(np.zeros(len(y)), y.to_numpy(), groups.to_numpy()))
    mask = np.zeros(len(y), dtype=bool)
    mask[hold] = True
    return mask


def _val_or_cal(groups: pd.Series, seed: int) -> pd.Series:
    """Divide held-out rows into val and cal, whole groups at a time (half the groups each)."""
    uniq = groups.drop_duplicates().sample(frac=1, random_state=seed)
    cal = set(uniq.iloc[: len(uniq) // 2])
    return pd.Series(np.where(groups.isin(cal), "cal", "val"), index=groups.index)


def split_official(img: pd.DataFrame, y: pd.Series, seed: int, holdout_folds: int) -> pd.Series:
    """Test = test pool; train pool -> train / val / cal by image (each image its own group)."""
    split = pd.Series("test", index=img.index, dtype=object)
    train_pool = img["pool"].str.lower() != "test"
    tp = img[train_pool]
    uid = image_uid(tp)
    hold = _holdout(y[train_pool], uid, holdout_folds, seed)
    split[train_pool] = "train"
    hold_idx = tp.index[hold]
    split[hold_idx] = _val_or_cal(uid[hold], seed)
    return split


def split_group(
    img: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    seed: int,
    test_folds: int,
    holdout_folds: int,
) -> pd.Series:
    """Whole groups (sources) to test, then val / cal, the rest train."""
    # Stratify on each group's most common image class, so rare genera are spread out.
    group_y = y.groupby(groups).agg(lambda s: s.value_counts().sort_index().idxmax())
    gy = groups.map(group_y)
    split = pd.Series("train", index=img.index, dtype=object)
    test = _holdout(gy, groups, test_folds, seed)
    split[test] = "test"
    rest = ~test
    hold = _holdout(gy[rest], groups[rest], holdout_folds, seed)
    hold_idx = img.index[rest][hold]
    split[hold_idx] = _val_or_cal(groups[hold_idx], seed)
    return split


def assign_splits(img: pd.DataFrame, points: pd.DataFrame, cfg) -> pd.DataFrame:
    """One row per image of ``img`` with uid, group_id and a column per protocol.

    Images that are not ``ok`` get "" in every split column.
    """
    out = pd.DataFrame(
        {
            "CoralNet_source": img["CoralNet_source"],
            "Image_name": img["Image_name"],
            "image_uid": image_uid(img).where(img["image_id"].notna(), ""),
            "pool": img["pool"],
        },
        index=img.index,
    )
    ok = img["status"] == "ok"
    use = img[ok]
    y = image_uid(use).map(dominant_class(points)).fillna("none")
    y.index = use.index
    groups = source_groups(img)[ok]
    out["group_id"] = source_groups(img).where(ok, -1).astype(int)
    off = split_official(use, y, cfg.seed, cfg.holdout_folds)
    grp = split_group(use, y, groups, cfg.seed, cfg.test_folds, cfg.holdout_folds)
    out["split_official"] = off.reindex(out.index).fillna("")
    out["split_group"] = grp.reindex(out.index).fillna("")
    return out


def check_splits(splits: pd.DataFrame, points: pd.DataFrame | None = None) -> list[str]:
    """Leakage checks. Returns a list of problems (empty = all good)."""
    problems = []
    used = splits[splits["split_official"] != ""]
    if used["image_uid"].duplicated().any():
        problems.append("an image appears twice")
    per_group = used.groupby("group_id")["split_group"].nunique()
    if (per_group > 1).any():
        problems.append(f"{int((per_group > 1).sum())} source groups cross group-protocol splits")
    test_pool = used["pool"].str.lower() == "test"
    if (used.loc[test_pool, "split_official"] != "test").any() or (
        used.loc[~test_pool, "split_official"] == "test"
    ).any():
        problems.append("official test split differs from ReefNet's test pool")
    if points is not None:
        m = points[points["usable"]].assign(image_uid=lambda p: image_uid(p))
        m = m.merge(splits[["image_uid", "split_official"]], on="image_uid", how="left")
        if (m["split_official"].fillna("") == "").any():
            problems.append("usable points whose image has no split")
    return problems


def hash_ids(uids: pd.Series) -> str:
    """SHA-256 of the sorted test image uids, one per line."""
    return hashlib.sha256("\n".join(sorted(uids)).encode()).hexdigest()


def class_counts(splits: pd.DataFrame, points: pd.DataFrame, protocol: str) -> pd.DataFrame:
    """Usable points per class (rows) and split (columns) for one protocol."""
    pts = points[points["usable"]].assign(image_uid=lambda p: image_uid(p))
    pts = pts.merge(splits[["image_uid", f"split_{protocol}"]], on="image_uid")
    table = pd.crosstab(pts["class"], pts[f"split_{protocol}"])
    return table.reindex(columns=SPLITS, fill_value=0)


def read_hashes(hash_file: Path) -> dict[str, str]:
    if not hash_file.exists():
        return {}
    return dict(line.split() for line in hash_file.read_text().splitlines() if line.strip())


def write_lists(splits: pd.DataFrame, out_dir: Path, refreeze: tuple[str, ...] = (),
                baseline: Path | None = None) -> dict[str, str]:  # fmt: skip
    """Write ``<protocol>_<split>.txt`` id lists and TEST_HASH.txt. Returns the test hashes.

    Each protocol's test set is frozen on its own: refuses (ValueError) to change a protocol's
    stored hash unless that protocol is named in ``refreeze``. So adding training images (tier M)
    can re-freeze the never-scored ``group`` test set while the scored ``official`` one must stay.
    ``baseline``: an earlier version's TEST_HASH.txt, used for protocols this folder has no
    hash for yet.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {
        p: hash_ids(splits.loc[splits[f"split_{p}"] == "test", "image_uid"]) for p in PROTOCOLS
    }
    hash_file = out_dir / "TEST_HASH.txt"
    old = {**(read_hashes(baseline) if baseline else {}), **read_hashes(hash_file)}
    changed = [p for p in PROTOCOLS if p in old and old[p] != hashes[p]]
    blocked = [p for p in changed if p not in refreeze]
    if blocked:
        raise ValueError(
            f"{hash_file}: the {', '.join(blocked)} test set would change. Test sets are frozen; "
            "rerun with --refreeze <protocol> only for a test set that was never scored, after "
            "recording the reason in docs/DECISIONS.md."
        )
    text = "".join(f"{p} {h}\n" for p, h in hashes.items())
    for p in PROTOCOLS:
        for s in SPLITS:
            ids = sorted(splits.loc[splits[f"split_{p}"] == s, "image_uid"])
            (out_dir / f"{p}_{s}.txt").write_text("".join(i + "\n" for i in ids))
    hash_file.write_text(text)
    return hashes


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--root", default=None, help="data root, e.g. a Google Drive folder")
    parser.add_argument("--refreeze", nargs="*", default=[], choices=PROTOCOLS,
                        help="protocols whose (never scored) test set may change")  # fmt: skip
    parser.add_argument("--version", default=FIRST,
                        help="v2 reads data/manifests_v2 and writes data/splits_v2")  # fmt: skip
    args = parser.parse_args(argv)

    cfg = OmegaConf.load(args.config)
    root = Path(args.root or cfg.paths.root)
    baseline = None
    if args.version != FIRST:
        if "official" in args.refreeze:
            raise SystemExit("the official test set was scored by version 1; no later version "
                             "may change it")  # fmt: skip
        baseline = root / cfg.paths.splits / "TEST_HASH.txt"
        if not baseline.exists():
            raise SystemExit(f"{baseline} not found: version 1's frozen test sets are needed")
    man = root / versioned(cfg.paths.manifests, args.version)
    img = pd.read_parquet(man / "images.parquet")
    points = pd.read_parquet(
        man / "points.parquet", columns=["source_id", "image_id", "class", "usable"]
    )
    splits = assign_splits(img, points, cfg.split)
    problems = check_splits(splits, points)
    if problems:
        raise SystemExit("split checks failed: " + "; ".join(problems))
    splits.to_parquet(man / "splits.parquet", index=False)
    split_dir = root / versioned(cfg.paths.splits, args.version)
    hashes = write_lists(splits, split_dir, tuple(args.refreeze), baseline)
    for p in PROTOCOLS:
        counts = splits[f"split_{p}"].value_counts().reindex(SPLITS, fill_value=0)
        table = class_counts(splits, points, p)
        table.to_csv(man / f"split_class_counts_{p}.csv")
        short = table[(table["train"] < 30) | (table["test"] < 10)]
        log.info("%s: images %s; test hash %s", p, counts.to_dict(), hashes[p][:12])
        log.info("%s: usable points per split %s", p, table.sum().to_dict())
        if len(short):
            log.warning("%s: %d classes under 30 train or 10 test points:\n%s",
                        p, len(short), short.to_string())  # fmt: skip
    log.info("wrote %s and id lists in %s", man / "splits.parquet", split_dir)


if __name__ == "__main__":
    main()
