"""Synthetic stress test: colour calibration, rendering one visit, and the evaluation."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from omegaconf import OmegaConf
from PIL import Image

from reefwatch.change.pair_features import FEATURES, pair_table
from reefwatch.change.pair_model import nested_loso
from reefwatch.decision.conformal import LIKELY_CHANGE, NO_CLEAR_CHANGE, REVIEW
from reefwatch.perturb import calibration as cal
from reefwatch.perturb.noaa_stress import (
    LEVEL0,
    calibration_lines,
    conditions,
    decode_jpeg,
    half_points,
    photo_location,
    render_visit,
)
from tests.test_quality import texture

PCFG = yaml.safe_load(open("configs/perturb.yaml"))
SCFG = OmegaConf.load("configs/stress.yaml")
MCFG = OmegaConf.load("configs/pair_model.yaml")


# --- calibration -------------------------------------------------------------------------------


def test_spread_targets_are_percentiles_of_visit_distances():
    rng = np.random.default_rng(0)
    rows = []
    for v in range(40):
        r_rg, r_bg = np.exp(rng.normal(-0.5, 0.2)), np.exp(rng.normal(0.3, 0.1))
        rows += [{"Image_name": f"{v}_{k}", "r_rg": r_rg, "r_bg": r_bg} for k in range(12)]
    rows += [{"Image_name": "few_0", "r_rg": 5.0, "r_bg": 5.0}]  # visit with 1 photo: left out
    q = pd.DataFrame(rows)
    visit_of = pd.Series([n.split("_")[0] for n in q["Image_name"]], index=q["Image_name"])
    sp = cal.spread_targets(q, visit_of, (0.6, 0.8, 0.95), 10)
    assert sp["visits"] == 40 and sp["photos"] == 480
    assert sp["targets"] == sorted(sp["targets"]) and sp["targets"][0] > 0
    assert sp["targets"][2] <= sp["distance_max"]


def test_water_dz_reaches_targets_and_illum_moves_exactly():
    rng = np.random.default_rng(1)
    means = rng.uniform(0.05, 0.3, (300, 3))
    visits = np.repeat(np.arange(30), 10)
    targets = [0.1, 0.2, 0.4]
    levels = cal.calibrate(means, visits, targets, PCFG)
    for fam in cal.WATER:
        dz = levels[fam]["dz_m"]
        assert dz == sorted(dz) and len(dz) == 5
        assert all(levels[fam]["reached"])
        assert levels[fam]["shift"] == pytest.approx(targets, abs=2e-3)
    g = np.log(np.array(levels["illum_spectrum"]["gain_rb"]))
    assert np.linalg.norm(g[[0, 2, 4]], axis=1) == pytest.approx(targets)
    assert (g[:, 0] < 0).all() and (g[:, 1] > 0).all()  # less red, more blue, as configured
    shift = cal.median_shift(means, visits, lambda m: m * np.r_[np.exp(g[2][0]), 1,
                                                                 np.exp(g[2][1])])  # fmt: skip
    assert shift == pytest.approx(targets[1])
    new = cal.apply(PCFG, levels)
    assert new["families"]["water_turbid"]["dz_m"] == levels["water_turbid"]["dz_m"]
    assert PCFG["families"]["water_turbid"]["dz_m"] != new["families"]["water_turbid"]["dz_m"]
    lines = calibration_lines({"spread": {"visits": 3, "photos": 30, "distance_median": 0.1,
                                          "distance_max": 0.5, "quantiles": [0.6, 0.8, 0.95],
                                          "targets": targets}, "levels": levels})  # fmt: skip
    assert len(lines) == 4


def test_unreachable_target_is_flagged():
    means = np.full((20, 3), 0.2)
    dz, ok = cal.solve_dz(means, np.repeat([0, 1], 10), PCFG["water"]["turbid"], 50.0, 5.0)
    assert not ok and dz == 5.0


# --- rendering ---------------------------------------------------------------------------------


def test_conditions_and_helpers():
    conds = conditions(SCFG)
    assert conds[0] == (LEVEL0, None, 0)
    assert len(conds) == 1 + len(SCFG.families) * len(SCFG.levels)
    assert "viewpoint" not in SCFG.families
    assert photo_location("https://a/b.zip#x/y.JPG") == ("zip", "https://a/b.zip", "x/y.JPG")
    assert photo_location("https://a/b.JPG") == ("file", "https://a/b.JPG")
    p = half_points(pd.DataFrame({"Row": [11, 20], "Column": [5, 8]}), 0.5)
    assert p["Row"].tolist() == [5, 10] and p["Column"].tolist() == [2, 4]


def _write_photo(tmp_path, img, name, visit, pts, ncfg):
    from reefwatch.data.noaa_photos import process_photo

    src = tmp_path / "src" / name
    src.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(src, format="JPEG", quality=95)
    stem = name.rsplit(".", 1)[0]
    image_path = tmp_path / "images" / visit / f"{stem}.jpg"
    part = tmp_path / "parts" / visit / f"{stem}.parquet"
    p = pts.assign(Image_name=name, SITEVISITID=visit, expert=True)
    info = process_photo(src.read_bytes(), p, ncfg, image_path, part)
    assert info["status"] == "ok"
    return src, image_path, part


def test_render_visit(tmp_path):
    ncfg = OmegaConf.create({"patches": {"crop_px": 128, "store_px": 64, "jpeg_quality": 90},
                             "photos": {"image_long_side": 256, "image_quality": 90}})  # fmt: skip
    scfg = OmegaConf.merge(SCFG, {"families": ["exposure", "defocus"], "levels": [1, 5]})
    rng = np.random.default_rng(0)
    photos = []
    for k in range(3):
        img = texture(360, 480, seed=k)
        pts = pd.DataFrame(
            {"y_pos": 2 * rng.integers(40, 140, 6), "x_pos": 2 * rng.integers(40, 200, 6)}
        )
        # The earlier visit photographed the same quadrat from the same spot (registers well).
        _, t0_copy, _ = _write_photo(tmp_path, img, f"A_{k}.JPG", "V0", pts, ncfg)
        src, _, part = _write_photo(tmp_path, img, f"B_{k}.JPG", "V1", pts, ncfg)
        photos.append({"Image_name": f"B_{k}.JPG", "source": str(src), "part": str(part),
                       "partners": [(f"A_{k}.JPG", "V0", str(t0_copy))]})  # fmt: skip
    photos[2]["part"] = photos[1]["part"]  # wrong stored patches: must be caught by the check
    kcfg = {"long_side": 256, "n_features": 1500}
    job = {"visit": "V1", "visit_t0": "V0", "photos": photos, "work": str(tmp_path / "work"),
           "scfg": OmegaConf.to_container(scfg), "pcfg": PCFG,
           "patch_cfg": OmegaConf.to_container(ncfg.patches),
           "view_cfg": OmegaConf.to_container(ncfg.photos),
           "qcfg": {"long_side": 256, "dark_window": 15, "uiqm_block": 10}, "kcfg": kcfg,
           "user_agent": "test"}  # fmt: skip
    summary = render_visit(job)
    assert summary["ok"] == 2 and summary["mismatch"] == ["B_2.JPG"]
    ok_rows = [r for r in summary["photo_log"] if r["status"] == "ok"]
    assert all(r["check_max_diff"] == 0 for r in ok_rows)  # re-read photo = fetched photo
    work = tmp_path / "work"
    pt = pd.read_parquet(work / "render" / "V1.parquet")
    n_cond = 1 + 2 * 2
    assert len(pt) == 2 * 6 * n_cond and pt["condition"].nunique() == n_cond
    assert set(pt["SITEVISITID"]) == {"V1"}
    # Level 0 gives back the stored patches (points on even pixels: same 2 x 2 averaging).
    stored = pd.read_parquet(photos[0]["part"]).sort_values("point_index")
    l0 = pt[(pt["condition"] == LEVEL0) & (pt["Image_name"] == "B_0.JPG")]
    l0 = l0.sort_values("point_index")
    assert (l0["Row"].to_numpy() == stored["Row"].to_numpy()).all()  # full-resolution positions
    for a, b in zip(l0["jpeg"], stored["jpeg"], strict=True):
        assert np.abs(decode_jpeg(a).astype(int) - decode_jpeg(b)).mean() < 1.0
    blurred = pt[(pt["condition"] == "defocus@5") & (pt["Image_name"] == "B_0.JPG")]
    d = np.mean([np.abs(decode_jpeg(a).astype(int) - decode_jpeg(b)).mean()
                 for a, b in zip(blurred.sort_values("point_index")["jpeg"], l0["jpeg"],
                                 strict=True)])  # fmt: skip
    assert d > 3
    q = pd.read_parquet(work / "quality" / "V1.parquet")
    assert len(q) == 2 * n_cond and "uiqm" not in q and "log_lapvar" in q
    lap = q.set_index(["Image_name", "condition"])["log_lapvar"]
    # (On this small test photo level 1's blur is below a pixel.)
    assert lap[("B_0.JPG", "defocus@5")] < lap[("B_0.JPG", "defocus@1")] <= lap[("B_0.JPG", LEVEL0)]
    # The exposure direction is one per survey: every photo of the visit gets the same sign.
    ev = [json.loads(p)["ev"] for p in q.loc[q["condition"] == "exposure@5", "params"]]
    assert len(set(np.sign(ev))) == 1
    reg = pd.read_parquet(work / "registration" / "V1.parquet")
    assert len(reg) == 2 * n_cond and set(reg["visit_a"]) == {"V0"}
    r = reg.set_index(["image_b", "condition"])
    assert r.loc[("B_0.JPG", LEVEL0), "status"] == "OK"
    assert r.loc[("B_0.JPG", "defocus@5"), "n_inliers"] < r.loc[("B_0.JPG", LEVEL0), "n_inliers"]
    assert (work / "visits" / "V1.json").exists()


# --- evaluation --------------------------------------------------------------------------------


def _visit_rows(rng, visit, cover, shift=0.0):
    pred, quality = [], []
    for ph in range(12):
        name = f"{visit}_p{ph}.jpg"
        quality.append({"Image_name": name, "log_lapvar": 5 + rng.normal(0, 0.2),
                        "clip_frac": 0.01, "cast_lab": 10 + rng.normal(), "haze_gb": 0.2,
                        "lum_mean": 0.4, "r_rg": 0.6, "r_bg": 1.2})  # fmt: skip
        for k in range(10):
            hit = rng.random() < cover
            p = float(np.clip((0.85 if hit else 0.15) + rng.normal(0, 0.05) - shift, 0.01, 0.99))
            pred.append({"Image_name": name, "SITEVISITID": visit, "point_index": k,
                         "expert": True, "l1": "hard_coral" if hit else "sand_rubble",
                         "pred_group": "hard_coral" if p > 0.5 else "sand_rubble",
                         "p_hard_coral": p, "p_other_algae": 0.05, "entropy": 0.4,
                         "ood_knn": 0.2})  # fmt: skip
    return pred, quality


def _stress_inputs(n_sites=24):
    from reefwatch.decision.baselines import subtract
    from reefwatch.evaluation.pair_eval import TO_OUTPUT

    rng = np.random.default_rng(0)
    pred, quality, reg, labels = [], [], [], []
    for s in range(n_sites):
        change = s % 2 == 0
        for t, cover in enumerate((0.5, 0.25 if change else 0.5)):
            p, q = _visit_rows(rng, f"V{s}_{t}", cover)
            pred += p
            quality += q
        for ph in range(12):
            reg.append({"kind": "same_quadrat", "visit_a": f"V{s}_0", "visit_b": f"V{s}_1",
                        "image_a": f"V{s}_0_p{ph}.jpg", "image_b": f"V{s}_1_p{ph}.jpg",
                        "inlier_ratio": float(rng.uniform(0, 0.2)), "n_inliers": 5,
                        "status": "FAIL"})  # fmt: skip
        labels.append({"site": f"S{s}", "visit_t0": f"V{s}_0", "visit_t1": f"V{s}_1",
                       "label": "CHANGE" if change else "NO_CHANGE",
                       "delta_pp": -25.0 if change else 0.0})  # fmt: skip
    pred, quality, reg = pd.DataFrame(pred), pd.DataFrame(quality), pd.DataFrame(reg)
    labels = pd.DataFrame(labels)
    cfg = OmegaConf.merge(MCFG, {"n_jobs": 1})
    pairs, _ = pair_table(labels, pred, quality, reg, 0.3, set(), cfg.gates)
    ev = pairs[pairs["scored"] & pairs["label"].isin(["CHANGE", "NO_CHANGE"])].copy()
    scored, _ = nested_loso(ev[ev["gate_ok"]], FEATURES, "logistic", 0.05, 0.2)
    final = ev.copy()
    final["p_P"] = scored["p_change"]
    final["out_P"] = scored["decision"]
    final["out_B0"] = [TO_OUTPUT[c] for c in subtract(final["count_delta_pp"], 10)]
    # Degraded later visits: level 0 = as stored; defocus@5 = coral looks like sand and every
    # photo is blurred below the sharpness gate; noise@1 = almost nothing changes.
    pred_s, quality_s, reg_s = [], [], []
    t1 = pred[pred["SITEVISITID"].str.endswith("_1")]
    q1 = quality[quality["Image_name"].str.contains("_1_p")]
    for cond in (LEVEL0, "defocus@5", "noise@1"):
        p = t1.copy()
        q = q1.copy()
        if cond == "defocus@5":
            p["p_hard_coral"] = p["p_hard_coral"] * 0.4
            q["log_lapvar"] = q["log_lapvar"] - 4
        if cond == "noise@1":
            p["p_hard_coral"] = np.clip(p["p_hard_coral"] + rng.normal(0, 0.01, len(p)), 0, 1)
        p["pred_group"] = np.where(p["p_hard_coral"] > 0.5, "hard_coral", "sand_rubble")
        pred_s.append(p.assign(condition=cond))
        quality_s.append(q.assign(condition=cond, params="{}"))
        reg_s.append(reg.assign(condition=cond))
    return {"cfg": cfg, "scfg": OmegaConf.merge(SCFG, {"bootstrap": 200}), "pred": pred,
            "seen": set(), "quality": quality, "reg": reg, "threshold": 0.3, "labels": labels,
            "final": final, "pred_s": pd.concat(pred_s, ignore_index=True),
            "quality_s": pd.concat(quality_s, ignore_index=True),
            "reg_s": pd.concat(reg_s, ignore_index=True), "version": "v1",
            "calibration": {}}  # fmt: skip


def test_stress_evaluation_end_to_end(tmp_path):
    from reefwatch.evaluation.figures import stress_figures
    from reefwatch.evaluation.stress_eval import lookup, run, summary_lines

    d = _stress_inputs()
    res, st = run(d)
    ch = res["checks"]
    assert ch["level0"]["passed"] and ch["level0"]["prob_cover_abs_diff_pp"]["max"] == 0
    assert ch["clean_p_max_abs_diff"] < 1e-9  # P refitted here = P of the final evaluation
    assert ch["level0"]["same_decision_as_final_evaluation"] == {"B0": 1.0, "P": 1.0}
    assert set(st["kind"]) == {"real", "null"}
    assert set(st.loc[st["kind"] == "null", "out_P"]) == {""}  # P is not run on null pairs
    for m in ("B0", "B1", "B2", "P", "A1", "A4"):
        assert set(st.loc[st["kind"] == "real", f"out_{m}"]) <= {LIKELY_CHANGE, NO_CLEAR_CHANGE,
                                                                 REVIEW}  # fmt: skip
    blur_b0 = lookup(res, "real", "defocus@5", "B0")
    blur_p = lookup(res, "real", "defocus@5", "P")
    assert blur_b0["false_change_rate"]["value"] > 0.8  # coral "vanished": subtraction alarms
    assert blur_p["coverage"]["value"] == 0  # every photo fails the sharpness gate: REVIEW
    assert lookup(res, "real", "defocus@5", "B1")["coverage"]["value"] == 0
    assert lookup(res, "null", "defocus@5", "B0")["false_change_rate"]["value"] > 0.8
    assert lookup(res, "null", "noise@1", "B0")["false_change_rate"]["value"] == 0
    shift = {r["condition"]: r for r in res["cover_shift_null"]}
    assert shift["defocus@5"]["prob_abs_delta_pp"]["median"] > 10
    assert shift["noise@1"]["prob_abs_delta_pp"]["median"] < 2
    s1 = res["hypotheses"]["S1"]
    assert s1["difference"] > 0 and s1["p_value"] < 0.05
    assert set(res["holm"]) == {"S1", "S2"}
    real = {r["condition"]: r for r in res["realism"]}
    assert real["defocus@5"]["d_lapvar"]["share_of_real_pairs_below"] == 1.0
    lines = summary_lines(res, ["defocus", "noise"], [1, 5])
    text = "\n".join(lines)
    assert "S1" in text and "defocus@5" in text and "check, level 0" in text
    json.dumps(res, default=float)
    figs = stress_figures(res, ["defocus", "noise"], tmp_path / "fig")
    assert len(figs) == 3 and all(f.stat().st_size > 10_000 for f in figs)


def test_extra_rows_never_change_the_clean_fit():
    from tests.test_pair_model import _pairs

    pairs = _pairs(20)
    base, folds = nested_loso(pairs, FEATURES, "logistic", 0.05, 0.2)
    extra = pairs.sample(15, random_state=0).copy()
    extra[FEATURES] = extra[FEATURES] + 5.0  # wildly different rows
    extra = pd.concat([extra, pairs.iloc[:2].assign(site="NEW")])  # a site with no clean row
    out, folds2, ex = nested_loso(pairs, FEATURES, "logistic", 0.05, 0.2, extra=extra)
    assert np.array_equal(out["p_change"], base["p_change"])
    assert (out["decision"] == base["decision"]).all() and folds2.keys() == folds.keys()
    assert ex["p_change"].notna().all() and set(ex["decision"]) <= {
        LIKELY_CHANGE,
        NO_CLEAR_CHANGE,
        REVIEW,
    }
    # An extra row equal to a clean row of its site gets that row's held-out probability.
    same = pairs.iloc[[0]]
    _, _, ex1 = nested_loso(pairs, FEATURES, "logistic", 0.05, 0.2, extra=same)
    assert ex1["p_change"].iloc[0] == pytest.approx(base["p_change"].iloc[0])


def test_calibrate_and_render_steps_on_a_small_root(tmp_path):
    """The command-line steps end to end on a tiny data root (photos read from local files)."""
    import argparse

    from reefwatch.perturb.noaa_stress import Setup, step_calibrate, step_render

    ncfg = OmegaConf.load("configs/noaa_photos.yaml")
    root = tmp_path / "root"
    rng = np.random.default_rng(3)
    points, log_rows, quality = [], [], []
    for s in range(2):
        for t in range(2):
            visit = f"{100 + 10 * s + t}"
            for k in range(2):
                name = f"S{s}_{t}_A_{k:02d}.JPG"
                img = texture(800, 1200, seed=10 * s + k)  # same quadrat at both visits
                if t == 1:
                    img = np.clip(img.astype(int) + 5, 0, 255).astype(np.uint8)
                src = tmp_path / "src" / name
                src.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(src, format="JPEG", quality=95)
                pts = pd.DataFrame({"y_pos": rng.integers(100, 700, 4),
                                    "x_pos": rng.integers(100, 1100, 4)})  # fmt: skip
                for p in pts.itertuples(index=False):
                    points.append({"Image_name": name, "SITEVISITID": visit, "SITE": f"S{s}",
                                   "x_pos": int(p.x_pos), "y_pos": int(p.y_pos),
                                   "l1": "hard_coral", "expert": True, "quadrat_id": f"S{s}_A_{k}",
                                   "replicate": "A", "PHOTOID": k})  # fmt: skip
                from reefwatch.data.noaa_photos import process_photo

                stem = name.rsplit(".", 1)[0]
                p = pts.assign(Image_name=name, SITEVISITID=visit, expert=True)
                process_photo(
                    src.read_bytes(),
                    p,
                    ncfg,
                    root / ncfg.paths.images / visit / f"{stem}.jpg",
                    root / ncfg.paths.parts / visit / f"{stem}.parquet",
                )
                log_rows.append({"Image_name": name, "status": "ok", "source": str(src)})
                quality.append({"Image_name": name, "r_rg": float(np.exp(rng.normal(-0.4, 0.2))),
                                "r_bg": float(np.exp(rng.normal(0.2, 0.1)))})  # fmt: skip
    interim = root / "data/interim"
    interim.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(points).to_parquet(interim / "noaa_points.parquet")
    pd.DataFrame(log_rows).to_csv(root / ncfg.paths.log, index=False)
    pd.DataFrame(quality).to_parquet(interim / "noaa_quality.parquet")
    (root / "data/interim/noaa_predictions").mkdir(parents=True)
    pd.DataFrame({"Image_name": [r["Image_name"] for r in log_rows], "seen": False}).to_csv(
        root / "data/interim/noaa_predictions/overlap.csv", index=False
    )
    (root / "results/pair_eval").mkdir(parents=True)
    pd.DataFrame({"site": ["S0", "S1"], "visit_t0": ["100", "110"], "visit_t1": ["101", "111"],
                  "label": ["CHANGE", "NO_CHANGE"], "delta_pp": [-20.0, 1.0]}).to_csv(
        root / "results/pair_eval/pairs.csv", index=False)  # fmt: skip
    scfg_path = tmp_path / "stress.yaml"
    OmegaConf.save(
        OmegaConf.merge(
            SCFG,
            {
                "families": ["water_turbid", "defocus"],
                "levels": [1, 5],
                "calibration": {"min_photos": 2},
            },
        ),
        scfg_path,
    )
    args = argparse.Namespace(config="configs/data.yaml", photos_config="configs/noaa_photos.yaml",
                              results_config="configs/results.yaml",
                              comparability_config="configs/comparability.yaml",
                              pair_config="configs/pair_model.yaml",
                              stress_config=str(scfg_path),
                              perturb_config="configs/perturb.yaml")  # fmt: skip
    s = Setup(root, args)
    out = step_calibrate(s)
    assert out["degraded_visits"] == 2 and out["degraded_photos"] == 4
    assert len(out["levels"]["water_turbid"]["dz_m"]) == 5
    jobs = s.jobs()
    assert sorted(j["visit"] for j in jobs) == ["101", "111"]
    assert all(len(p["partners"]) == 1 for j in jobs for p in j["photos"])
    step_render(s, workers=1, limit=None)
    work = root / "data/interim/stress"
    for visit in ("101", "111"):
        summary = json.loads((work / "visits" / f"{visit}.json").read_text())
        assert summary["ok"] == 2 and not summary["mismatch"]
        pt = pd.read_parquet(work / "render" / f"{visit}.parquet")
        assert len(pt) == 2 * 4 * 5 and (pt["patch_status"] == "ok").all()
        reg = pd.read_parquet(work / "registration" / f"{visit}.parquet")
        assert len(reg) == 2 * 5
    step_render(s, workers=1, limit=None)  # everything done: nothing to redo
