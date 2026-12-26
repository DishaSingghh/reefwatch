"""Image-quality features on synthetic images whose answers are known by construction."""

import cv2
import numpy as np
import pytest

from reefwatch.comparability.quality import (
    _eme,
    _trimmed_mean,
    _uiconm,
    pair_features,
    quality_features,
    uciqe,
    uiqm,
)


def texture(h=300, w=400, seed=0):
    """Reef-like synthetic photo: fine noise plus many random coloured blobs ("colonies"),
    so it has distinctive corners at several scales. uint8 RGB."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.normal(110, 40, (h, w, 3)).astype(np.float32), (0, 0), 1)
    for _ in range(h * w // 800):
        centre = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        axes = (int(rng.integers(3, 25)), int(rng.integers(3, 25)))
        colour = [float(v) for v in rng.integers(0, 256, 3)]
        cv2.ellipse(img, centre, axes, float(rng.integers(0, 180)), 0, 360, colour, -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_blur_lowers_sharpness():
    img = texture()
    blurred = cv2.GaussianBlur(img, (0, 0), 4)
    sharp_q, blur_q = quality_features(img, long_side=400), quality_features(blurred, long_side=400)
    assert blur_q["log_lapvar"] < sharp_q["log_lapvar"] - 1


def test_clipped_fraction():
    img = np.full((100, 200, 3), 120, np.uint8)
    img[:, :100] = 255  # left half blown out
    assert quality_features(img, long_side=200)["clip_frac"] == pytest.approx(0.5)


def test_blue_cast_shows_in_ratios_and_lab():
    img = np.zeros((64, 64, 3), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 40, 120, 200  # little red, much blue
    q = quality_features(img, long_side=64)
    assert q["r_bg"] > 1 > q["r_rg"]
    assert q["lab_b"] < 0  # negative b* = blue
    assert q["cast_lab"] > 20


def test_veiling_light_raises_haze():
    img = texture()
    veil = np.array([60, 170, 190], np.float32)  # blue-green water light
    hazy = (0.5 * img + 0.5 * veil).astype(np.uint8)
    assert quality_features(hazy)["haze_gb"] > quality_features(img)["haze_gb"] + 0.1


def test_hand_computed_pieces():
    assert _trimmed_mean(np.arange(10.0), 0.1) == pytest.approx(4.5)  # drops 0 and 9
    x = np.array([[1.0, np.e], [1.0, 1.0]])  # one 2x2 block: 2/1 * log(e/1) = 2
    assert _eme(x, 2) == pytest.approx(2.0)
    # Every 10x10 block holds 50 and 150 in all channels: r = 100/200, -r ln r = 0.3466.
    board = np.full((20, 20, 3), 50.0)
    board[::2, ::2] = 150.0
    assert _uiconm(board, 10) == pytest.approx(-0.5 * np.log(0.5))


def test_flat_grey_image_scores_zero():
    grey = np.full((50, 50, 3), 128, np.uint8)
    assert uiqm(grey) == pytest.approx(0.0, abs=1e-9)  # no colour, no edges, no contrast
    assert uciqe(grey) == pytest.approx(0.0, abs=1e-3)


def test_pair_features():
    q1, q2 = quality_features(texture(seed=1)), quality_features(texture(seed=2))
    p = pair_features(q1, q2)
    assert p["d_lum_mean"] == pytest.approx(abs(q1["lum_mean"] - q2["lum_mean"]))
    assert p["min_log_lapvar"] == min(q1["log_lapvar"], q2["log_lapvar"])
    assert set(q1) <= {k.removeprefix("d_") for k in p}


def test_quality_without_indices_keeps_the_other_values():
    img = texture(seed=4)
    full, short = quality_features(img), quality_features(img, indices=False)
    assert set(full) - set(short) == {"uciqe", "uiqm"}
    assert all(short[k] == full[k] for k in short)
