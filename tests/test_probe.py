"""DINOv2 probe on the tiny fake dataset from test_train (random weights, tiny ViT)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")

from omegaconf import OmegaConf  # noqa: E402

from reefwatch.data.datasets import export_patches, training_table  # noqa: E402
from reefwatch.models.calibrate import calibrate_run  # noqa: E402
from reefwatch.models.probe import embed, fit  # noqa: E402
from tests.test_train import NAMES, data  # noqa: E402, F401


def test_probe_embeds_fits_and_calibrates(data):  # noqa: F811
    root, pts, splits = data
    table = training_table(pts, splits, "official", NAMES)
    export_patches(table, root / "parts", root / "jpg")
    cfg = OmegaConf.load("configs/probe_dinov2.yaml")
    cfg = OmegaConf.merge(cfg, {
        "device": "cpu", "workers": 0, "batch_size": 8,
        "data": {"patches": str(root / "jpg"), "img_size": 28},
        "model": {"name": "vit_small_patch14_dinov2", "pretrained": False},
        "probe": {"c_grid": [0.1, 1.0]},
    })  # fmt: skip
    out = root / "probe"
    out.mkdir()
    embed(cfg, table, out)
    f = np.load(out / "features_train.npz")
    assert f["features"].shape == (12, 2 * 384)  # class token + mean patch token
    assert not (out / "features_test.npz").exists()
    summary = fit(cfg, NAMES, out)
    assert summary["best_C"] in (0.1, 1.0) and summary["sampler"] == "none"
    assert np.load(out / "logits_cal.npz")["logits"].shape == (3, len(NAMES))
    assert len(pd.read_csv(out / "history.csv")) == 2
    # The calibration step reads the probe's output like a fine-tune run's.
    assert "temperature" in calibrate_run(out)
