"""Stress-test perturbations: physics direction, monotonic severity, exact re-rendering."""

import numpy as np
import pandas as pd
import pytest
import yaml

from reefwatch.comparability.quality import quality_features
from reefwatch.perturb.formation import (
    FAMILIES,
    move_points,
    pair_specs,
    perturb,
    sensor_noise,
    stable_seed,
    viewpoint_matrix,
    water_slab,
)
from tests.test_quality import texture

CFG = yaml.safe_load(open("configs/perturb.yaml"))
IMG = texture(240, 320, seed=7)


def test_no_water_changes_nothing():
    w = CFG["water"]["clear"]
    assert np.array_equal(water_slab(IMG, 0.0, w["beta_d"], w["beta_b"], w["b_inf"]), IMG)


def test_more_water_removes_red_first_and_adds_haze():
    q0 = quality_features(IMG, long_side=320)
    prev = q0
    for level in range(1, 6):
        out, _, p = perturb(IMG, "water_clear", level, 0, CFG)
        q = quality_features(out, long_side=320)
        assert q["r_rg"] < prev["r_rg"]  # red falls relative to green, level after level
        prev = q
    assert prev["r_bg"] > q0["r_bg"]  # bluer
    assert prev["haze_gb"] > q0["haze_gb"]  # veiling light


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_runs_and_is_reproducible(family):
    pts = pd.DataFrame({"Row": [10.0, 120.0], "Column": [5.0, 160.0]})
    a, pa, params = perturb(IMG, family, 3, 123, CFG, pts)
    b, pb, _ = perturb(IMG, family, 3, 123, CFG, pts)
    assert a.shape == IMG.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)  # same seed -> identical image
    assert params["family"] == family and params["level"] == 3
    assert len(pa) == 2 and "in_frame" in pa  # points never dropped
    assert not np.array_equal(a, IMG)


def test_severity_grows():
    diffs = []
    for level in range(1, 6):
        out, _, _ = perturb(IMG, "defocus", level, 0, CFG)
        diffs.append(np.abs(out.astype(int) - IMG).mean())
    assert diffs == sorted(diffs)


def test_viewpoint_moves_points_with_pixels():
    h, w = IMG.shape[:2]
    m = viewpoint_matrix(IMG.shape, 10.0, 1.05, (12.0, -7.0))
    pts = pd.DataFrame({"Row": [120.0, 0.0], "Column": [160.0, 0.0]})
    moved = move_points(pts, m, IMG.shape)
    # The centre point only shifts; the corner point rotates out of the frame.
    assert moved.loc[0, "Column"] == pytest.approx(160 - 0.5 + 0.5 + 12, abs=1)
    assert moved.loc[0, "in_frame"] and not moved.loc[1, "in_frame"]
    out, pts_out, params = perturb(IMG, "viewpoint", 5, 1, CFG, pts)
    assert params["points_out_of_frame"] == int((~pts_out["in_frame"]).sum())


def test_noise_level():
    flat = np.full((200, 200, 3), 128, np.uint8)
    out = sensor_noise(flat, 8.0, np.random.default_rng(0)).astype(float)
    # Read noise and shot noise each have SD 8 at grey 128: total about 8 * sqrt(2).
    assert out.std() == pytest.approx(8 * np.sqrt(2), rel=0.1)


def test_pair_specs():
    specs = pair_specs("123/456", CFG)
    null = [s for s in specs if s["pair_type"] == "B-null"]
    null2 = [s for s in specs if s["pair_type"] == "B-null-2"]
    assert len(null) == len(FAMILIES) * 5 and len(null2) == CFG["pairs"]["null2_per_image"]
    assert all(s["is_synthetic"] and s["truth"] == "NO_CHANGE" for s in specs)
    assert all(s["a"]["family"] != s["b"]["family"] for s in null2)
    assert pair_specs("123/456", CFG) == specs  # deterministic
    assert stable_seed("a", 1) == stable_seed("a", 1) != stable_seed("a", 2)


def test_tone_curves_match_the_per_pixel_formula():
    """Water, light spectrum and exposure use a 256-value lookup: same result as every pixel."""
    from reefwatch.perturb.formation import (
        _to_lin,
        _to_u8,
        _water_curve,
        channel_gain,
        exposure,
        strobe_falloff,
    )

    w = CFG["water"]["turbid"]
    assert np.array_equal(water_slab(IMG, 0.7, w["beta_d"], w["beta_b"], w["b_inf"]),
                          _water_curve(IMG, 0.7, w["beta_d"], w["beta_b"], w["b_inf"]))  # fmt: skip
    gains = np.array([0.8, 1.0, 1.1], np.float32)
    assert np.array_equal(channel_gain(IMG, 0.8, 1.1), _to_u8(_to_lin(IMG) * gains))
    assert np.array_equal(exposure(IMG, 1.5), _to_u8(_to_lin(IMG) * np.float32(2**1.5)))
    # Strobe falloff: a fine table instead of the formula, at most 1 grey level apart.
    h, wd = IMG.shape[:2]
    y, x = np.mgrid[0:h, 0:wd].astype(np.float32)
    r2 = ((x - (wd - 1) / 2) ** 2 + (y - (h - 1) / 2) ** 2) / (((wd - 1) / 2) ** 2
                                                               + ((h - 1) / 2) ** 2)  # fmt: skip
    exact = _to_u8(_to_lin(IMG) * (1 - 0.4 * r2)[..., None])
    assert np.abs(strobe_falloff(IMG, 0.6).astype(int) - exact).max() <= 1


def test_survey_choices_are_shared_and_fixed():
    from reefwatch.perturb.formation import survey_choices

    a = survey_choices("visit 1", "exposure", 5)
    assert a == survey_choices("visit 1", "exposure", 5)
    signs = {survey_choices(f"v{k}", "exposure", 5)["sign"] for k in range(20)}
    assert signs == {-1, 1}  # differs between visits
    up, _, p_up = perturb(IMG, "exposure", 3, 7, CFG, choices={"sign": 1})
    down, _, p_down = perturb(IMG, "exposure", 3, 7, CFG, choices={"sign": -1})
    assert p_up["ev"] > 0 > p_down["ev"] and up.mean() > IMG.mean() > down.mean()
    # The combined family keeps its other random values whether or not choices are given.
    _, _, free = perturb(IMG, "combined", 2, 11, CFG)
    _, _, fixed = perturb(IMG, "combined", 2, 11, CFG, choices={"water": "water_turbid",
                                                                 "blur": "motion"})  # fmt: skip
    assert [s["family"] for s in fixed["steps"]] == ["water_turbid", "illum_spectrum", "motion",
                                                      "jpeg"]  # fmt: skip
    assert free["steps"][1] == fixed["steps"][1]  # same light change, same seed stream
