"""Training loop on a tiny fake dataset: export, train, resume, metrics. Needs torch + timm."""

import io

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")

from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402

from reefwatch.data.datasets import (  # noqa: E402
    class_names,
    export_patches,
    training_table,
)
from reefwatch.data.taxonomy import load_taxonomy  # noqa: E402
from reefwatch.models.train import (  # noqa: E402
    lr_lambda,
    macro_recalls,
    sqrt_sampler_weights,
    train,
)

NAMES = class_names(load_taxonomy("configs/taxonomy.yaml"))


def jpeg(colour):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), colour).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def data(tmp_path):
    """8 images x 4 points; two classes with different colours; image 8 is a duplicate."""
    parts, pts, splits = tmp_path / "parts", [], []
    for iid in range(1, 9):
        cls = "L2:Porites" if iid % 2 else "L1:sand_rubble"
        colour = (200, 50, 50) if iid % 2 else (230, 220, 160)
        part = pd.DataFrame({"point_index": range(4), "jpeg": [jpeg(colour)] * 3 + [None]})
        (parts / "1").mkdir(parents=True, exist_ok=True)
        part.to_parquet(parts / "1" / f"{iid}.parquet")
        for p in range(4):
            pts.append({"patch_id": f"1/{iid}/{p}", "source_id": 1, "image_id": iid,
                        "point_index": p, "class": cls, "usable": p < 3 and iid != 8})  # fmt: skip
        split = {1: "train", 2: "train", 3: "train", 4: "train", 5: "val", 6: "val", 7: "cal"}
        splits.append({"image_uid": f"1/{iid}", "split_official": split.get(iid, "")})
    # Images that were never downloaded (private source, not found) have an empty id.
    splits += [{"image_uid": "", "split_official": ""}] * 2
    return tmp_path, pd.DataFrame(pts), pd.DataFrame(splits)


def test_training_table_and_export(data):
    root, pts, splits = data
    table = training_table(pts, splits, "official", NAMES)
    assert len(table) == 21  # 7 usable images x 3 points (point 3 has no patch; image 8 duplicate)
    assert table.loc[table["class"] == "L2:Porites", "label"].iloc[0] == NAMES.index("L2:Porites")
    n = export_patches(table, root / "parts", root / "jpg", workers=2)
    assert n == 21 and (root / "jpg" / "1" / "5" / "2.jpg").exists()
    assert export_patches(table, root / "parts", root / "jpg") == 0  # second run skips


def test_unknown_class_raises(data):
    _, pts, splits = data
    pts.loc[0, "class"] = "L2:Nonexistent"
    with pytest.raises(ValueError, match="taxonomy"):
        training_table(pts, splits, "official", NAMES)


def test_sqrt_sampler_weights():
    labels = np.array([0] * 100 + [1] * 4)
    w = sqrt_sampler_weights(labels)
    share = w[labels == 1].sum() / w.sum()
    assert share == pytest.approx(2 / (10 + 2))  # sqrt(4) / (sqrt(100) + sqrt(4))


def test_lr_schedule():
    assert lr_lambda(0, 10, 100) == pytest.approx(0.1)
    assert lr_lambda(9, 10, 100) == pytest.approx(1.0)
    assert lr_lambda(100, 10, 100) == pytest.approx(0.0)


def test_macro_recalls_counts_classes():
    names = ["L2:A", "L2:B", "L1:hard_coral", "L1:other"]
    y = np.array([0, 0, 1, 1, 3])
    pred = np.array([0, 1, 1, 1, 3])
    m = macro_recalls(y, pred, names)
    assert m["macro_recall_l2"] == pytest.approx((0.5 + 1.0) / 2)
    assert m["n_classes_l2"] == 2
    assert m["macro_recall_l1"] == pytest.approx(1.0)  # A/B both hard coral; "other" left out


def test_within_genus_recall_ignores_non_coral_guesses():
    names = ["L2:A", "L2:B", "L1:other_algae"]
    y = np.array([0, 1])
    # Both coral points are called algae overall, but A and B are ranked right among genera.
    logits = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 5.0]])
    m = macro_recalls(y, logits.argmax(1), names, logits)
    assert m["macro_recall_l2"] == 0.0
    assert m["macro_recall_l2_within"] == 1.0


def test_train_runs_and_resumes(data):
    root, pts, splits = data
    table = training_table(pts, splits, "official", NAMES)
    export_patches(table, root / "parts", root / "jpg")
    table.to_parquet(root / "table.parquet")
    cfg = OmegaConf.load("configs/train_convnext.yaml")
    cfg = OmegaConf.merge(cfg, {
        "out_dir": str(root / "run"), "device": "cpu", "workers": 0, "batch_size": 4,
        "epochs": 2, "log_every": 1,
        "data": {"table": str(root / "table.parquet"), "patches": str(root / "jpg"),
                 "img_size": 32, "max_shift": 4},
        "model": {"name": "convnext_atto", "pretrained": False},
    })  # fmt: skip
    summary = train(cfg)
    run = root / "run"
    assert (run / "best.pt").exists() and (run / "last.pt").exists()
    assert len(pd.read_csv(run / "history.csv")) == 2
    val = np.load(run / "logits_val.npz")
    assert (
        val["logits"].shape == (6, len(NAMES)) and list(val["labels"]).count(val["labels"][0]) == 3
    )
    assert (run / "logits_cal.npz").exists() and not (run / "logits_test.npz").exists()
    assert sum(summary["train_class_counts"]) == 12
    # A third epoch resumes from last.pt instead of starting over.
    train(OmegaConf.merge(cfg, {"epochs": 3}))
    assert pd.read_csv(run / "history.csv")["epoch"].tolist() == [1, 2, 3]
