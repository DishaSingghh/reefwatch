"""Expert change labels: the guide's worked example, clustering, and no circularity."""

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from reefwatch.change.pairs import change_labels, label_change, two_sided_p, visit_cover

CFG = OmegaConf.load("configs/change.yaml").labels


def visit(site, vid, year, coral_per_photo, n_per_photo=10, n_photos=30, expert=True):
    """One visit: n_photos photos, the first ones holding coral_per_photo[i] coral points."""
    rows = []
    for i in range(n_photos):
        k = coral_per_photo[i] if i < len(coral_per_photo) else 0
        for j in range(n_per_photo):
            rows.append({"SITE": site, "SITEVISITID": vid, "survey_year": year,
                         "Image_name": f"{site}_{year}_{i}", "expert": expert,
                         "l1": "hard_coral" if j < k else "other_algae"})  # fmt: skip
    return rows


def test_guide_worked_example():
    # 60/200 -> 30/200 hard coral: delta -15 pp, SE 4.1 pp, z -3.7 (guide 1.5).
    se = np.hypot(np.sqrt(0.3 * 0.7 / 200), np.sqrt(0.15 * 0.85 / 200)) * 100
    assert se == pytest.approx(4.1, abs=0.05)
    assert -15 / se == pytest.approx(-3.7, abs=0.05)
    assert label_change(-15, se, True) == ("CHANGE", "|delta| >= 10 pp and p < 0.05")
    assert label_change(2.5, se, True)[0] == "NO_CHANGE"
    assert label_change(6, se, True)[0] == "AMBIGUOUS"
    assert label_change(11, 10, True)[0] == "AMBIGUOUS"  # big but not significant
    assert label_change(-15, se, False)[0] == "AMBIGUOUS"  # too few points
    assert two_sided_p(1.959964) == pytest.approx(0.05, abs=1e-6)


def test_cluster_se_is_binomial_for_independent_points_and_larger_for_clumped():
    # One point per photo: cluster SE = binomial SE x sqrt(m / (m - 1)).
    pts = pd.DataFrame(visit("S", 1, 2015, [1] * 60, n_per_photo=1, n_photos=200))
    c = visit_cover(pts).iloc[0]
    assert c["cover_pp"] == pytest.approx(30)
    assert c["se_pp"] == pytest.approx(c["se_binom_pp"] * np.sqrt(200 / 199))
    # Same 30% cover, but coral comes in whole photos (3 of 10 photos all coral): far less sure.
    clumped = visit_cover(pd.DataFrame(visit("S", 1, 2015, [10] * 9, n_photos=30))).iloc[0]
    assert clumped["cover_pp"] == pytest.approx(30)
    assert clumped["se_pp"] > 2.5 * clumped["se_binom_pp"]


def table():
    rows = []
    rows += visit("A", 1, 2015, [3] * 30)  # 30%
    rows += visit("A", 2, 2019, [1] * 30)  # 10%: -20 pp, spread evenly -> CHANGE
    rows += visit("A", 3, 2023, [1] * 30)  # 10%: 0 pp -> NO_CHANGE
    rows += visit("B", 4, 2015, [3] * 30)
    rows += visit("B", 5, 2019, [3] * 15, n_photos=15)  # 30% from 150 points: enough
    rows += visit("C", 6, 2015, [3] * 30)
    rows += visit("C", 7, 2019, [5] * 2, n_photos=8)  # 8 photos: too few -> AMBIGUOUS
    rows += visit("D", 8, 2015, [2] * 30)
    rows += visit("D", 9, 2015, [9] * 30)  # same year: never paired
    # Robot points are ignored: they would make site A's 2019 visit look unchanged.
    rows += visit("A", 2, 2019, [10] * 30, expert=False)
    return pd.DataFrame(rows)


def test_change_labels():
    lab = change_labels(table(), CFG).set_index(["site", "year_t0"])
    assert lab.loc[("A", 2015), "label"] == "CHANGE"
    assert lab.loc[("A", 2015), "delta_pp"] == pytest.approx(-20)
    assert lab.loc[("A", 2019), "label"] == "NO_CHANGE"
    assert lab.loc[("B", 2015), "label"] == "NO_CHANGE"
    assert lab.loc[("C", 2015), "reason"] == "too few expert points or photos"
    assert "D" not in lab.index.get_level_values("site")
    assert set(lab["label"]) <= {"CHANGE", "NO_CHANGE", "AMBIGUOUS"}


def test_labels_ignore_model_predictions():
    # Labels come from expert points only: adding or shuffling a model column changes nothing.
    pts = table()
    base = change_labels(pts, CFG)
    rng = np.random.default_rng(0)
    pts["pred_l1"] = rng.permutation(pts["l1"].to_numpy())
    pts["p_hard_coral"] = rng.random(len(pts))
    pd.testing.assert_frame_equal(change_labels(pts, CFG), base)


def test_refuses_points_without_site_or_visit():
    pts = table()
    pts.loc[0, "SITE"] = None
    with pytest.raises(ValueError, match="refusing to pair"):
        change_labels(pts, CFG)


def test_cli(tmp_path):
    from reefwatch.change.pairs import main

    interim = tmp_path / "data" / "interim"
    interim.mkdir(parents=True)
    table().to_parquet(interim / "noaa_points.parquet")
    main(["--root", str(tmp_path)])
    out = pd.read_parquet(interim / "noaa_change_labels.parquet")
    assert len(out) == 4
