"""Training tables and the PyTorch dataset of patches.

Patches live on Google Drive as one Parquet file per image, which is far too slow to read one
patch at a time. So a training session first exports the usable patches once to local disk as
small JPEG files (``<out>/<source_id>/<image_id>/<point_index>.jpg``); the dataset then reads
those. Export is resumable: images already written are skipped.

Class list: the L2 coral classes followed by the L1 groups, in the order of
``configs/taxonomy.yaml`` (``"L2:<genus>"`` ..., ``"L1:<group>"`` ...). A point's class is its
genus when it has one, otherwise its functional group, as in subset selection.

Run (export only):  python -m reefwatch.data.datasets --root DIR --out /content/patches
"""

from __future__ import annotations

import argparse
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from reefwatch.evaluation.versions import FIRST, versioned

log = logging.getLogger(__name__)


def class_names(taxonomy: dict) -> list[str]:
    """Fixed class order: L2 classes, then L1 groups."""
    return [f"L2:{c}" for c in taxonomy["l2_classes"]] + [f"L1:{g}" for g in taxonomy["l1_groups"]]


def class_to_l1(names: list[str]) -> list[str]:
    """L1 group of each class. Every L2 class is a hard coral."""
    return ["hard_coral" if n.startswith("L2:") else n.removeprefix("L1:") for n in names]


def patch_relpath(source_id, image_id, point_index) -> str:
    return f"{source_id}/{image_id}/{point_index}.jpg"


def training_table(
    points: pd.DataFrame, splits: pd.DataFrame, protocol: str, names: list[str]
) -> pd.DataFrame:
    """Usable points with ``split``, ``label`` (index into ``names``) and ``path``.

    ``points`` is points.parquet, ``splits`` is splits.parquet. Points of a class outside
    ``names`` (should not happen) raise, so class drift is caught early.
    """
    pts = points[points["usable"] & points["class"].notna()].copy()
    uid = pts["source_id"].astype(str) + "/" + pts["image_id"].astype(str)
    # Images that were never downloaded have no id (""): leave them out of the lookup.
    split = splits[splits["image_uid"] != ""].set_index("image_uid")[f"split_{protocol}"]
    pts["split"] = uid.map(split).fillna("")
    pts = pts[pts["split"] != ""]
    index = {n: i for i, n in enumerate(names)}
    unknown = set(pts["class"]) - set(index)
    if unknown:
        raise ValueError(f"classes missing from taxonomy: {sorted(unknown)}")
    pts["label"] = pts["class"].map(index).astype("int64")
    pts["path"] = [
        patch_relpath(s, i, p)
        for s, i, p in pts[["source_id", "image_id", "point_index"]].itertuples(index=False)
    ]
    cols = ["patch_id", "source_id", "image_id", "point_index", "class", "label", "split", "path"]
    return pts[cols].reset_index(drop=True)


def export_patches(table: pd.DataFrame, parts_dir: Path, out_dir: Path, workers: int = 16) -> int:
    """Write the JPEG of every row of ``table`` to ``out_dir/<path>``. Returns files written.

    An image whose folder already holds all its patches is skipped, so a stopped export can be
    run again.
    """
    by_image = table.groupby(["source_id", "image_id"])["point_index"].apply(set)

    def one(key) -> int:
        (sid, iid), wanted = key
        folder = out_dir / str(sid) / str(iid)
        if folder.exists() and len(list(folder.glob("*.jpg"))) >= len(wanted):
            return 0
        part = pd.read_parquet(
            parts_dir / str(sid) / f"{iid}.parquet", columns=["point_index", "jpeg"]
        )
        folder.mkdir(parents=True, exist_ok=True)
        n = 0
        for p, jpg in part.itertuples(index=False):
            if p in wanted and jpg is not None:
                tmp = folder / f"{p}.tmp"
                tmp.write_bytes(jpg)
                tmp.replace(folder / f"{p}.jpg")
                n += 1
        return n

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return sum(pool.map(one, by_image.items()))


class PatchDataset:
    """(image tensor, label) per row of a training table; images read from ``root/path``."""

    def __init__(self, table: pd.DataFrame, root: str | Path, transform):
        self.paths = [str(Path(root) / p) for p in table["path"]]
        self.labels = table["label"].to_numpy()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        from PIL import Image

        with open(self.paths[i], "rb") as f:
            img = Image.open(io.BytesIO(f.read())).convert("RGB")
        return self.transform(img), int(self.labels[i])


def main(argv: list[str] | None = None) -> None:
    from reefwatch.data.taxonomy import load_taxonomy

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description="Export usable patches to local JPEG files")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml")
    parser.add_argument("--root", default=None, help="data root, e.g. a Google Drive folder")
    parser.add_argument("--out", required=True, help="local folder for the JPEG files")
    parser.add_argument("--protocol", default="official")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--include-test", action="store_true", help="also export test patches (final run only)"
    )
    parser.add_argument("--version", default=FIRST, help="v2 reads data/manifests_v2")
    args = parser.parse_args(argv)

    cfg = OmegaConf.load(args.config)
    root = Path(args.root or cfg.paths.root)
    man = root / versioned(cfg.paths.manifests, args.version)
    points = pd.read_parquet(man / "points.parquet")
    splits = pd.read_parquet(man / "splits.parquet")
    names = class_names(load_taxonomy(args.taxonomy))
    table = training_table(points, splits, args.protocol, names)
    log.info("%d usable patches: %s", len(table), table["split"].value_counts().to_dict())
    if not args.include_test:
        table = table[table["split"] != "test"]
    n = export_patches(table, root / cfg.coralnet.parts, Path(args.out), args.workers)
    log.info("wrote %d new patch files to %s", n, args.out)


if __name__ == "__main__":
    main()
