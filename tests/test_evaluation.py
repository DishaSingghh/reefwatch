"""Final-evaluation pieces: predictors, test scoring, overlap check, NOAA cover and calls."""

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from PIL import Image
from sklearn.metrics import balanced_accuracy_score

from reefwatch.change.cover import pair_deltas, ratio_cover, visit_covers
from reefwatch.change.pairs import visit_cover
from reefwatch.decision.baselines import (
    mcnemar_false_alarms,
    score_calls,
    significance,
    subtract,
    wilson,
)
from reefwatch.evaluation.overlap import nearest, overlap_table

pytest.importorskip("torch")
pytest.importorskip("timm")

from reefwatch.data.splits import hash_ids  # noqa: E402
from reefwatch.evaluation.noaa_predict import (  # noqa: E402
    attach_labels,
    group_entropy,
    label_points,
    ood_bank,
    predict_points,
    sample_training_patches,
)
from reefwatch.evaluation.predict import Calibrator, knn_distance  # noqa: E402
from reefwatch.evaluation.test_eval import (  # noqa: E402
    check_frozen,
    evaluate,
    macro_from_counts,
    metric_draws,
    per_image_counts,
    score_points,
)
from reefwatch.models.train import macro_recalls  # noqa: E402
from tests.test_train import NAMES, data  # noqa: E402, F401

RCFG = OmegaConf.load("configs/results.yaml")


def calibrator(names=NAMES, t=1.0, tau=0.0, counts=None):
    from reefwatch.models.calibrate import priors

    pi, pi_s = priors(np.ones(len(names)) if counts is None else np.array(counts))
    return Calibrator(list(names), pi, pi, t, tau)


# --- test-set scoring ---------------------------------------------------------------------


def test_macro_from_counts_matches_sklearn():
    rng = np.random.default_rng(0)
    y, pred = rng.integers(0, 5, 300), rng.integers(0, 5, 300)
    image = rng.integers(0, 20, 300)
    n, c = per_image_counts(image, y, pred == y, 20, 5)
    assert macro_from_counts(n.sum(0), c.sum(0)) == pytest.approx(balanced_accuracy_score(y, pred))


def test_score_points_agrees_with_training_metrics():
    rng = np.random.default_rng(1)
    y = rng.integers(0, len(NAMES), 500)
    z = rng.normal(size=(500, len(NAMES))) + 3 * np.eye(len(NAMES))[y] * rng.random((500, 1))
    image = rng.integers(0, 40, 500)
    w = np.ones((1, 40), dtype=np.int64)  # one "resample" = the data itself
    got = metric_draws(score_points(y, z, NAMES), image, 40, w)
    want = macro_recalls(y, z.argmax(1), NAMES, z)
    for k in ("macro_recall_l2_within", "macro_recall_l2", "macro_recall_l1"):
        assert got[k][0] == pytest.approx(want[k])
        assert got[k][1][0] == pytest.approx(want[k])


def test_evaluate_gives_intervals_and_paired_difference():
    rng = np.random.default_rng(2)
    y = rng.integers(0, len(NAMES), 400)
    perfect = 10 * np.eye(len(NAMES))[y]
    noisy = perfect + rng.normal(scale=8, size=perfect.shape)
    image = rng.integers(0, 50, 400)
    res = evaluate({"good": perfect, "bad": noisy}, {"good": calibrator(), "bad": calibrator()},
                   y, image, n_boot=200)  # fmt: skip
    good = res["runs"]["good"]["macro_recall_l2_within_adjusted"]
    assert good["value"] == 1.0 and good["ci95"] == [1.0, 1.0]
    diff = res["differences"]["good - bad"]["macro_recall_l2_adjusted"]
    assert diff["value"] > 0 and diff["ci95"][0] > 0 and diff["share_of_resamples_above_0"] == 1
    bad = res["runs"]["bad"]["macro_recall_l1_raw"]
    assert bad["ci95"][0] <= bad["value"] <= bad["ci95"][1]


def test_check_frozen(tmp_path):
    splits = pd.DataFrame({"image_uid": ["1/1", "1/2", "1/3"],
                           "split_official": ["test", "train", "test"]})  # fmt: skip
    f = tmp_path / "TEST_HASH.txt"
    f.write_text(f"official {hash_ids(pd.Series(['1/3', '1/1']))}\ngroup abc\n")
    assert check_frozen(splits, "official", f)
    splits.loc[1, "split_official"] = "test"
    with pytest.raises(ValueError, match="does not match"):
        check_frozen(splits, "official", f)


def test_calibrator_group_probs():
    cal = calibrator(t=2.0)
    z = np.random.default_rng(3).normal(size=(7, len(NAMES)))
    p = cal.group_probs(z)
    assert cal.groups[0] == "hard_coral" and p.shape == (7, len(cal.groups))
    assert np.allclose(p.sum(1), 1)
    # Hard coral = every genus plus the hard-coral group.
    probs = cal.probs(z)
    hc = [i for i, n in enumerate(NAMES) if n.startswith("L2:") or n == "L1:hard_coral"]
    assert np.allclose(p[:, 0], probs[:, hc].sum(1))


# --- predictors reproduce the training-time logits ------------------------------------------


def test_finetune_predictor_reproduces_val_logits(data):  # noqa: F811
    from reefwatch.data.datasets import export_patches, training_table
    from reefwatch.evaluation.predict import load_predictor
    from reefwatch.models.calibrate import calibrate_run
    from reefwatch.models.train import train

    root, pts, splits = data
    table = training_table(pts, splits, "official", NAMES)
    export_patches(table, root / "parts", root / "jpg")
    table.to_parquet(root / "table.parquet")
    cfg = OmegaConf.merge(OmegaConf.load("configs/train_convnext.yaml"), {
        "out_dir": str(root / "run"), "device": "cpu", "workers": 0, "batch_size": 4,
        "epochs": 1, "data": {"table": str(root / "table.parquet"), "patches": str(root / "jpg"),
                              "img_size": 32, "max_shift": 4},
        "model": {"name": "convnext_atto", "pretrained": False},
    })  # fmt: skip
    train(cfg)
    calibrate_run(root / "run")
    pred = load_predictor(root / "run", device="cpu")
    assert pred.kind == "finetune"
    val = table[table["split"] == "val"]
    z = pred.logits([str(root / "jpg" / p) for p in val["path"]], batch_size=4, workers=0)
    assert np.allclose(z, np.load(root / "run" / "logits_val.npz")["logits"], atol=1e-4)
    # The same patches as JPEG bytes (how NOAA patches arrive) give the same logits.
    zb = pred.logits([(root / "jpg" / p).read_bytes() for p in val["path"]], 4, 0)
    assert np.allclose(z, zb)
    ze, emb = pred.logits_and_embeddings([str(root / "jpg" / p) for p in val["path"]], 4, 0)
    assert np.allclose(ze, z, atol=1e-5) and emb.shape == (len(val), 320)  # convnext_atto width
    assert Calibrator.from_run(root / "run").names == NAMES


def test_probe_predictor_reproduces_val_logits(data):  # noqa: F811
    import torch

    from reefwatch.data.datasets import export_patches, training_table
    from reefwatch.evaluation.predict import load_predictor
    from reefwatch.models.calibrate import calibrate_run
    from reefwatch.models.probe import embed, fit

    root, pts, splits = data
    table = training_table(pts, splits, "official", NAMES)
    export_patches(table, root / "parts", root / "jpg")
    cfg = OmegaConf.merge(OmegaConf.load("configs/probe_dinov2.yaml"), {
        "device": "cpu", "workers": 0, "batch_size": 8, "amp": False,
        "data": {"patches": str(root / "jpg"), "img_size": 28},
        "model": {"name": "vit_small_patch14_dinov2", "pretrained": False},
        "probe": {"c_grid": [0.1, 1.0]},
    })  # fmt: skip
    out = root / "probe"
    out.mkdir()
    torch.manual_seed(0)  # random-weight backbone: the same seed gives the same weights below
    embed(cfg, table, out)
    fit(cfg, NAMES, out)
    calibrate_run(out)
    torch.manual_seed(0)
    pred = load_predictor(out, device="cpu")
    assert pred.kind == "probe"
    val = table[table["split"] == "val"]
    z = pred.logits([str(root / "jpg" / p) for p in val["path"]], batch_size=8, workers=0)
    assert np.allclose(z, np.load(out / "logits_val.npz")["logits"], atol=1e-3)


# --- overlap check -----------------------------------------------------------------------


def test_nearest_and_overlap_table():
    ref = pd.DataFrame({
        "Image_name": ["HAW-01_2013_A_1.JPG", "other.jpg", "x.jpg"],
        "phash": ["ffff0000ffff0000", "0f0f0f0f0f0f0f0f", "1234567812345678"],
        "split_official": ["train", "test", "val"],
    })  # fmt: skip
    noaa = pd.DataFrame({
        "Image_name": ["haw-01_2013_a_1.jpg", "b.jpg", "c.jpg", "d.jpg"],
        # b: 3 bits from x (val) -> seen; c: 3 bits from "other" (test) -> reported, not seen
        "phash": ["0000000000000000", "1234567812345670", "0f0f0f0f0f0f0f08", ""],
    })  # fmt: skip
    i, d = nearest(np.array([0x1234567812345670], dtype=np.uint64),
                   np.array([0x1234567812345678, 0], dtype=np.uint64))  # fmt: skip
    assert i[0] == 0 and d[0] == 1
    tab = overlap_table(noaa, ref, "official", 8, all_reefnet_names={"haw-01_2013_a_1", "zz"})
    assert tab["name_match"].tolist() == [True, False, False, False]
    assert tab["name_match_split"][0] == "train"
    assert tab["phash_match"].tolist() == [False, True, True, False]
    assert tab["phash_match_split"].tolist() == ["", "val", "test", ""]
    assert tab["seen"].tolist() == [True, True, False, False]
    assert tab["in_reefnet"].tolist() == [True, False, False, False]


# --- NOAA point predictions ---------------------------------------------------------------


def _noaa_points():
    rows = []
    for img, visit in (("a.jpg", 1), ("b.jpg", 1), ("c.jpg", 2)):
        for k in range(3):
            rows.append({"Image_name": img, "SITEVISITID": visit, "x_pos": 10 * k,
                         "y_pos": 5 * k, "l1": "hard_coral" if k == 0 else "sand_rubble",
                         "expert": k != 2})  # fmt: skip
    return pd.DataFrame(rows)


def test_attach_labels_checks_positions():
    labels = label_points(_noaa_points())
    assert labels.loc[labels["Image_name"] == "b.jpg", "point_index"].tolist() == [0, 1, 2]
    patches = labels.rename(columns={"x_pos": "Column", "y_pos": "Row"})[
        ["Image_name", "SITEVISITID", "point_index", "Row", "Column", "expert"]
    ].assign(patch_status="ok", jpeg=b"")
    m = attach_labels(patches, labels)
    assert m["l1"].tolist() == labels["l1"].tolist()
    patches.loc[4, "Column"] += 1  # one patch cut at another place than its label
    with pytest.raises(ValueError, match="different position"):
        attach_labels(patches, labels)


class FakePredictor:
    """Logits from the patch colour: clearly red -> Porites, otherwise sand. Embedding = colour."""

    def logits_and_embeddings(self, items, batch_size=256, workers=2):
        emb = np.array([np.asarray(Image.open(io.BytesIO(b))).reshape(-1, 3).mean(0)
                        for b in items])  # fmt: skip
        return self.logits(items), emb

    def logits(self, items, batch_size=256, workers=2):
        out = np.zeros((len(items), len(NAMES)))
        for i, b in enumerate(items):
            rgb = np.asarray(Image.open(io.BytesIO(b))).reshape(-1, 3).mean(0)
            red = rgb[0] > rgb[1] + 50
            out[i, NAMES.index("L2:Porites" if red else "L1:sand_rubble")] = 8.0
        return out


def _jpeg(colour):
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), colour).save(buf, format="JPEG")
    return buf.getvalue()


def test_predict_points_skips_patches_outside_the_photo():
    jpegs = [_jpeg((220, 30, 30)), _jpeg((200, 200, 150)), None]
    patches = pd.DataFrame({"Image_name": ["a.jpg"] * 3, "SITEVISITID": 1,
                            "point_index": [0, 1, 2], "jpeg": jpegs})  # fmt: skip
    out = predict_points(patches, FakePredictor(), calibrator(), workers=0)
    assert out["pred_group"].tolist() == ["hard_coral", "sand_rubble", ""]
    assert out["p_hard_coral"][0] > 0.9 and np.isnan(out["p_hard_coral"][2])
    assert "jpeg" not in out and "ood_knn" not in out
    assert out["entropy"][0] < 0.1 and np.isnan(out["entropy"][2])
    # With a reference bank of "red" embeddings, the red patch is close and the sand one far.
    bank = np.array([[220.0, 30.0, 30.0], [210.0, 40.0, 35.0]])
    out = predict_points(patches, FakePredictor(), calibrator(), workers=0, bank=bank, k=2)
    assert out["ood_knn"][0] < 0.01 < out["ood_knn"][1] and np.isnan(out["ood_knn"][2])


def test_knn_distance_and_entropy():
    bank = np.eye(3)
    d = knn_distance(np.array([[2.0, 0, 0], [0, 0, 1.0], [1.0, 1.0, 0]]), bank, k=1, device="cpu")
    assert np.allclose(d, [0.0, 0.0, 1 - 1 / np.sqrt(2)], atol=1e-6)
    assert knn_distance(np.array([[1.0, 0, 0]]), bank, k=3, device="cpu")[0] == pytest.approx(2 / 3)
    e = group_entropy(np.array([[1.0, 0, 0], [0.5, 0.5, 0]]))
    assert e[0] == pytest.approx(0, abs=1e-9) and e[1] == pytest.approx(np.log(2))


def test_ood_bank_uses_whole_training_images_and_caches(tmp_path):
    rows, parts = [], tmp_path / "parts" / "1"
    parts.mkdir(parents=True)
    for iid in range(6):
        pd.DataFrame({"point_index": range(3), "jpeg": [_jpeg((20 * iid, 50, 50))] * 3}).to_parquet(
            parts / f"{iid}.parquet")  # fmt: skip
        for p in range(3):
            rows.append({"patch_id": f"1/{iid}/{p}", "source_id": 1, "image_id": iid,
                         "point_index": p, "split": "train" if iid < 5 else "val"})  # fmt: skip
    table = pd.DataFrame(rows)
    s = sample_training_patches(table, 5)
    assert len(s) == 6 and s.groupby("image_id").size().eq(3).all() and 5 not in set(s.image_id)
    cache = tmp_path / "bank.npz"
    bank = ood_bank(table, tmp_path / "parts", FakePredictor(), cache, 5)
    assert bank.shape == (6, 3) and np.allclose(np.linalg.norm(bank, axis=1), 1, atol=1e-3)
    (parts / "0.parquet").unlink()  # a second call must come from the cache
    assert np.allclose(ood_bank(table, tmp_path / "parts", FakePredictor(), cache, 5), bank)


# --- cover and calls ----------------------------------------------------------------------


def test_ratio_cover_matches_expert_visit_cover():
    rng = np.random.default_rng(4)
    pts = pd.DataFrame({"SITEVISITID": rng.integers(0, 3, 400),
                        "Image_name": rng.integers(0, 40, 400),
                        "l1": rng.choice(["hard_coral", "cca", "sand_rubble"], 400)})  # fmt: skip
    pts["Image_name"] = pts["SITEVISITID"].astype(str) + "/" + pts["Image_name"].astype(str)
    want = visit_cover(pts)
    got = ratio_cover(pts.assign(h=(pts["l1"] == "hard_coral").astype(float)), "h")
    assert np.allclose(got["cover_pp"], want["cover_pp"]) and np.allclose(
        got["se_pp"], want["se_pp"]
    )


def _pred_table(cover_model: dict, cover_expert: dict, photos: int = 12, per_photo: int = 10):
    """Points with exact expert and model hard-coral cover per visit."""
    rows = []
    for visit in cover_expert:
        n = photos * per_photo
        k_e, k_m = round(cover_expert[visit] * n), round(cover_model[visit] * n)
        for j in range(n):
            rows.append({"Image_name": f"{visit}_{j // per_photo}.jpg", "SITEVISITID": visit,
                         "expert": True, "l1": "hard_coral" if j < k_e else "sand_rubble",
                         "pred_group": "hard_coral" if j < k_m else "sand_rubble",
                         "p_hard_coral": 1.0 if j < k_m else 0.0})  # fmt: skip
    return pd.DataFrame(rows)


def test_visit_covers_and_pair_deltas():
    pred = _pred_table({1: 0.30, 2: 0.10}, {1: 0.25, 2: 0.10})
    pred.loc[0, "expert"] = False  # robot point: not scored
    cov = visit_covers(pred)
    v1 = cov.set_index("SITEVISITID").loc[1]
    assert v1["n_points"] == 119 and v1["n_photos"] == 12
    assert v1["cover_prob_pp"] == pytest.approx(v1["cover_count_pp"])
    labels = pd.DataFrame({"site": ["s"], "visit_t0": [1], "visit_t1": [2], "delta_pp": [-15.0],
                           "label": ["CHANGE"]})  # fmt: skip
    pairs = pair_deltas(labels, cov)
    assert pairs["scored"].all()
    assert pairs["prob_delta_pp"][0] == pytest.approx(10.0 - 100 * 35 / 119)
    assert not pair_deltas(labels, cov, min_photos=13)["scored"].any()
    assert not pair_deltas(labels.assign(visit_t1=[99]), cov)["scored"].any()  # no photos


def test_baseline_rules():
    assert subtract(np.array([12.0, -9.9, np.nan])).tolist() == ["CHANGE", "NO_CHANGE", ""]
    calls = significance(np.array([12.0, 12.0, 1.0, 6.0, np.nan]),
                         np.array([2.0, 8.0, 2.0, 1.0, 1.0]))  # fmt: skip
    # 12 +- 2: large and significant; 12 +- 8: not significant; 1 and 6: too small
    assert calls.tolist() == ["CHANGE", "NO_CHANGE", "NO_CHANGE", "NO_CHANGE", ""]


def test_score_calls_and_tests():
    pairs = pd.DataFrame({
        "label": ["CHANGE"] * 4 + ["NO_CHANGE"] * 4 + ["AMBIGUOUS"],
        "delta_pp": [-20, -15, 12, 30, 1, 0, -2, 2, 5],
        "m_delta": [-18, 14, 2, 8, 12, 0, 0, 11, 30],
        "call_m": ["CHANGE", "CHANGE", "NO_CHANGE", "REVIEW", "CHANGE", "NO_CHANGE", "REVIEW",
                   "CHANGE", "CHANGE"],
        "call_n": ["CHANGE"] * 4 + ["NO_CHANGE"] * 4 + ["CHANGE"],
        "scored": True,
    })  # fmt: skip
    s = score_calls(pairs, "call_m", "m_delta")
    assert (s["caught"], s["wrong_direction"], s["missed"], s["change_review"]) == (1, 1, 1, 1)
    assert (s["false_alarms"], s["stable_correct"], s["stable_review"]) == (2, 1, 1)
    assert s["false_alarm_rate"] == 0.5 and s["review_rate"] == 2 / 8
    lo, hi = wilson(2, 4)
    assert lo == pytest.approx(0.150, abs=1e-3) and hi == pytest.approx(0.850, abs=1e-3)
    t = mcnemar_false_alarms(pairs, "call_m", "call_n")
    assert (t["only_a"], t["only_b"]) == (2, 0) and t["p_value"] == pytest.approx(0.5)
    assert score_calls(pairs.assign(scored=False), "call_m", "m_delta")["n_change_pairs"] == 0


def test_noaa_results_end_to_end(tmp_path):
    from reefwatch.evaluation.figures import noaa_figures
    from reefwatch.evaluation.noaa_results import evaluate_run, summary_lines

    expert = {1: 0.40, 2: 0.20, 3: 0.30, 4: 0.31, 5: 0.10, 6: 0.30}
    model = {1: 0.42, 2: 0.17, 3: 0.33, 4: 0.30, 5: 0.12, 6: 0.31}
    pred = _pred_table(model, expert)
    points = (
        pred[["SITEVISITID"]]
        .drop_duplicates()
        .assign(
            SITE=lambda d: d["SITEVISITID"].map({1: "A", 2: "A", 3: "B", 4: "B", 5: "C", 6: "C"})
        )
    )
    labels = pd.DataFrame({"site": ["A", "B", "C"], "visit_t0": [1, 3, 5], "visit_t1": [2, 4, 6],
                           "delta_pp": [-20.0, 1.0, 20.0],
                           "label": ["CHANGE", "NO_CHANGE", "CHANGE"]})  # fmt: skip
    ncfg = OmegaConf.merge(RCFG.noaa, {"bootstrap": 50})
    names = pred["Image_name"].drop_duplicates()
    orientation = pd.Series(np.where(names.str.startswith("1_"), 6, 1), index=names.to_numpy())
    res, covers, pairs = evaluate_run(pred, labels, points, {"6_0.jpg"}, ncfg, RCFG.decision,
                                      orientation)  # fmt: skip
    by_tag = res["points_by_exif_orientation"]
    assert (
        by_tag["tag_3_6_8"]["n_points"] + by_tag["tag_1"]["n_points"] == res["points"]["n_points"]
    )
    assert "EXIF tag_3_6_8" in "\n".join(summary_lines("run", res))
    assert res["pairs"] == {"labelled": 3, "scored": 3}
    assert covers.set_index("SITEVISITID").loc[6, "n_photos"] == 11  # seen photo left out
    assert res["cover"]["prob"]["mae_pp"]["value"] > 0
    s = res["calls"]["subtract_count"]
    assert s["caught"] == 2 and s["false_alarms"] == 0
    assert "points:" in "\n".join(summary_lines("run", res))
    json.dumps(res)  # results must be plain JSON
    files = noaa_figures(covers, pairs, res, tmp_path / "fig")
    assert all(f.exists() and f.stat().st_size > 10_000 for f in files)


def test_versions_never_overwrite_v1():
    from reefwatch.evaluation.versions import overlap_name, version_of, versioned

    assert version_of(OmegaConf.create({})) == "v1"
    assert version_of(OmegaConf.load("configs/results.yaml")) == "v1"
    assert versioned("results/test_eval", "v1") == Path("results/test_eval")
    assert versioned("results/test_eval", "v2") == Path("results/test_eval_v2")
    assert overlap_name("v1") == "overlap.csv" and overlap_name("v2") == "overlap_v2.csv"
