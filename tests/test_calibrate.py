"""Temperature scaling, prior correction, ECE and the tau search on synthetic logits."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")  # calibrate imports the training module's metrics

from reefwatch.models.calibrate import (  # noqa: E402
    calibrate_run,
    choose_tau,
    ece,
    fit_temperature,
    nll,
    prior_correct,
    priors,
)


def overconfident(n=3000, k=4, seed=0):
    """Logits from a well-calibrated model, then multiplied by 3 (= too confident)."""
    rng = np.random.default_rng(seed)
    true = rng.normal(size=(n, k))
    y = np.array([rng.choice(k, p=p) for p in np.exp(true) / np.exp(true).sum(1, keepdims=True)])
    return true * 3, y


def test_temperature_recovers_overconfidence():
    logits, y = overconfident()
    t = fit_temperature(logits, y)
    assert t == pytest.approx(3, rel=0.15)
    assert nll(logits, y, t) < nll(logits, y)


def test_ece_zero_for_perfect_and_high_for_overconfident():
    probs = np.eye(3)[[0, 1, 2, 0]]
    assert ece(probs, np.array([0, 1, 2, 0])) == 0
    logits, y = overconfident()
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    assert ece(p, y) > 0.1


def test_prior_correction_moves_towards_common_classes():
    pi, pi_s = priors(np.array([900, 100]))
    # A model that learned only the class shares it saw (75% / 25% under sqrt sampling) ...
    z = prior_correct(np.log(pi_s)[None, :], pi, pi_s)
    # ... gives the real shares (90% / 10%) after the correction.
    p = np.exp(z) / np.exp(z).sum()
    assert p[0, 0] == pytest.approx(0.9)


def test_tau_prefers_rare_class_when_it_helps():
    names = ["L2:A", "L2:B"]
    pi = np.array([0.9, 0.1])
    # Rare class B is always scored a bit lower than it should be.
    y = np.array([0] * 50 + [1] * 50)
    logits = np.where(y[:, None] == 0, [[1.0, 0.0]], [[0.5, 0.0]])
    tau, scores = choose_tau(logits, y, pi, names)
    assert scores[0.0] == pytest.approx(0.5)
    assert tau > 0 and scores[tau] == pytest.approx(1.0)


def test_calibrate_run_writes_json(tmp_path):
    logits, y = overconfident(n=600)
    names = ["L2:A", "L2:B", "L1:sand_rubble", "L1:other"]
    np.savez(tmp_path / "logits_val.npz", logits=logits[:300], labels=y[:300])
    np.savez(tmp_path / "logits_cal.npz", logits=logits[300:], labels=y[300:])
    (tmp_path / "summary.json").write_text(
        json.dumps({"classes": names, "train_class_counts": [400, 100, 300, 50]})
    )
    out = calibrate_run(tmp_path)
    assert (tmp_path / "calibration.json").exists()
    assert out["cal"]["nll_calibrated"] < out["cal"]["nll_raw"]
    assert "tau" in out["logit_adjustment"]
