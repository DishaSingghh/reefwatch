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


def test_softmax_probe_matches_sklearn():
    from sklearn.linear_model import LogisticRegression

    from reefwatch.models.probe import SoftmaxProbe

    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 5)).astype(np.float32)
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(int) + (x[:, 2] > 1)
    ref = LogisticRegression(C=0.5, max_iter=2000, tol=1e-8).fit(x, y)
    probe = SoftmaxProbe(5, 4).fit(x, y, c=0.5)  # one extra class with no training points
    ours = probe.logits(x)
    p_ours = np.exp(ours - ours.max(1, keepdims=True))
    p_ours /= p_ours.sum(1, keepdims=True)
    assert probe.converged
    assert np.abs(p_ours[:, :3] - ref.predict_proba(x)).max() < 1e-4
    assert p_ours[:, 3].max() < 1e-3  # the empty class gets (almost) no probability


def test_probe_fit_resumes_from_saved_c(tmp_path, monkeypatch, caplog):
    from reefwatch.models import probe as probe_mod

    rng = np.random.default_rng(1)
    names = ["a", "b", "c"]
    for s, n in (("train", 60), ("val", 30), ("cal", 30)):
        x = rng.normal(size=(n, 6)).astype(np.float32)
        y = (x[:, 0] > 0).astype(int) + (x[:, 1] > 1)
        np.savez(tmp_path / f"features_{s}.npz", features=x, labels=y,
                 patch_id=np.array([f"{s}{i}" for i in range(n)]))  # fmt: skip
    cfg = OmegaConf.load("configs/probe_dinov2.yaml")
    cfg = OmegaConf.merge(cfg, {"device": "cpu", "probe": {"c_grid": [0.01, 0.1, 1.0]}})
    first = fit(cfg, names, tmp_path)
    logits = np.load(tmp_path / "logits_val.npz")["logits"]
    assert len(list(tmp_path.glob("fit_C*.npz"))) == 3

    # A rerun reuses every saved C and gives the same result without fitting again.
    def no_fit(*args, **kwargs):
        raise AssertionError("refitted a saved C")

    monkeypatch.setattr(probe_mod.SoftmaxProbe, "fit", no_fit)
    assert fit(cfg, names, tmp_path)["best_C"] == first["best_C"]
    assert np.allclose(np.load(tmp_path / "logits_val.npz")["logits"], logits)

    # Interrupted after the first C: only the missing ones are fitted, same result.
    monkeypatch.undo()
    for c in ("0.1", "1"):
        (tmp_path / f"fit_C{c}.npz").unlink()
    calls = []
    real_fit = probe_mod.SoftmaxProbe.fit

    def counting_fit(self, x, y, c, *a):
        calls.append(c)
        return real_fit(self, x, y, c, *a)

    monkeypatch.setattr(probe_mod.SoftmaxProbe, "fit", counting_fit)
    assert fit(cfg, names, tmp_path)["best_C"] == first["best_C"]
    assert calls == [0.1, 1.0]
    assert np.allclose(np.load(tmp_path / "logits_val.npz")["logits"], logits, atol=1e-6)

    # Changing the grid before a C invalidates that C and every later one.
    calls.clear()
    fit(OmegaConf.merge(cfg, {"probe": {"c_grid": [0.003, 0.01, 0.1, 1.0]}}), names, tmp_path)
    assert calls == [0.003, 0.01, 0.1, 1.0]


def test_preconditioning_gives_the_same_solution_in_fewer_steps():
    from reefwatch.models.probe import SoftmaxProbe

    rng = np.random.default_rng(2)
    # Strongly correlated features, like real embeddings.
    q, _ = np.linalg.qr(rng.normal(size=(40, 40)))
    x = (rng.normal(size=(2000, 40)) * np.arange(1, 41) ** -1.0) @ q.T
    x = ((x - x.mean(0)) / x.std(0)).astype(np.float32)
    y = (x @ rng.normal(size=(40, 4)) + rng.gumbel(size=(2000, 4))).argmax(1)
    plain = SoftmaxProbe(40, 4, precondition=False).fit(x, y, c=1.0, max_iter=5000)
    fast = SoftmaxProbe(40, 4, precondition=True).fit(x, y, c=1.0, max_iter=5000)
    assert plain.converged and fast.converged
    assert fast.n_iter < plain.n_iter
    assert np.allclose(fast.logits(x), plain.logits(x), atol=1e-3)
    assert np.allclose(fast.w.detach().numpy(), plain.w.detach().numpy(), atol=1e-3)
