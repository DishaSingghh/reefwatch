"""Version 2 pieces: the seed ensemble and the version 2 evaluation settings."""

import json

import numpy as np
import pytest
from omegaconf import OmegaConf

from reefwatch.models.ensemble import average_logits, check_members, make_ensemble, member_runs

pytest.importorskip("torch")
pytest.importorskip("timm")

from tests.test_train import NAMES, data  # noqa: E402, F401


def tiny_run(root, table_path, seed):
    from reefwatch.models.train import train

    cfg = OmegaConf.merge(OmegaConf.load("configs/train_convnext.yaml"), {
        "out_dir": str(root / f"run_seed{seed}"), "device": "cpu", "workers": 0, "batch_size": 4,
        "epochs": 1, "seed": seed,
        "data": {"table": str(table_path), "patches": str(root / "jpg"), "img_size": 32,
                 "max_shift": 4},
        "model": {"name": "convnext_atto", "pretrained": False},
    })  # fmt: skip
    train(cfg)
    return root / f"run_seed{seed}"


def test_ensemble_averages_logits_and_predicts_the_same(data):  # noqa: F811
    from reefwatch.data.datasets import export_patches, training_table
    from reefwatch.evaluation.predict import Calibrator, FinetunePredictor, load_predictor

    root, pts, splits = data
    table = training_table(pts, splits, "official", NAMES)
    export_patches(table, root / "parts", root / "jpg")
    table.to_parquet(root / "table.parquet")
    runs = [tiny_run(root, root / "table.parquet", s) for s in (0, 1)]
    cal = make_ensemble(runs, root / "ensemble")

    # The stored validation logits are the members' mean; calibration was fitted on them.
    mean = np.mean([np.load(r / "logits_val.npz")["logits"] for r in runs], axis=0)
    ens = np.load(root / "ensemble" / "logits_val.npz")
    assert np.allclose(ens["logits"], mean, atol=1e-6)
    stored = json.loads((root / "ensemble" / "calibration.json").read_text())
    assert stored["temperature"] == cal["temperature"] > 0
    summary = json.loads((root / "ensemble" / "summary.json").read_text())
    assert summary["members"] == ["run_seed0", "run_seed1"] and summary["seeds"] == [0, 1]
    assert summary["ood_member"] == "run_seed0"
    assert member_runs(root / "ensemble") == runs
    assert Calibrator.from_run(root / "ensemble").names == NAMES

    # Scoring later reproduces the stored logits; the features are seed 0's.
    pred = load_predictor(root / "ensemble", device="cpu")
    assert pred.kind == "ensemble"
    val = [str(root / "jpg" / p) for p in table.loc[table["split"] == "val", "path"]]
    z, emb = pred.logits_and_embeddings(val, batch_size=4, workers=0)
    assert np.allclose(z, ens["logits"], atol=1e-4)
    z0, emb0 = FinetunePredictor(runs[0], device="cpu").logits_and_embeddings(val, 4, 0)
    assert np.allclose(emb, emb0) and not np.allclose(z, z0)
    assert pred.logits([], 4, 0).shape == (0, len(NAMES))

    # The ensemble folder can't be one of its members, and one run is not an ensemble.
    with pytest.raises(ValueError, match="new folder"):
        make_ensemble(runs, runs[0])
    with pytest.raises(ValueError, match="at least two"):
        make_ensemble(runs[:1], root / "e1")


def test_members_must_match():
    base = {"classes": ["a", "b"], "train_class_counts": [3, 4], "sampler": "sqrt",
            "config": {"seed": 0, "data": {"protocol": "official", "manifests": "m",
                                           "img_size": 224}, "model": {"name": "x"}}}  # fmt: skip

    def other(**change):
        s = json.loads(json.dumps(base))
        s["config"]["seed"] = 1
        for k, v in change.items():
            if k in s:
                s[k] = v
            else:
                s["config"]["data"][k] = v
        return s

    assert check_members({"r0": base, "r1": other()}) == []
    assert (
        "train_class_counts"
        in check_members({"r0": base, "r1": other(train_class_counts=[1, 2])})[0]
    )
    assert "data.manifests" in check_members({"r0": base, "r1": other(manifests="m_v2")})[0]
    same_seed = json.loads(json.dumps(base))
    assert "same seed" in check_members({"r0": base, "r1": same_seed})[0]


def test_average_logits_needs_the_same_patches(tmp_path):
    ids = np.array(["1/1/0", "1/1/1"])
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, logits=np.array([[1.0, 0.0], [0.0, 2.0]]), labels=np.array([0, 1]), patch_id=ids)
    np.savez(b, logits=np.array([[3.0, 0.0], [0.0, 0.0]]), labels=np.array([0, 1]), patch_id=ids)
    out = average_logits([a, b])
    assert out["logits"].tolist() == [[2.0, 0.0], [0.0, 1.0]]
    np.savez(b, logits=np.zeros((2, 2)), labels=np.array([0, 1]), patch_id=ids[::-1])
    with pytest.raises(ValueError, match="patches differ"):
        average_logits([a, b])


def test_version_2_settings_differ_from_version_1_only_in_version_and_runs():
    v1 = OmegaConf.to_container(OmegaConf.load("configs/results.yaml"))
    v2 = OmegaConf.to_container(OmegaConf.load("configs/results_v2.yaml"))
    assert v2["version"] == "v2" and v1["version"] == "v1"
    assert v2["runs"] != v1["runs"]
    for d in (v1, v2):
        d.pop("version"), d.pop("runs")
    assert v1 == v2
