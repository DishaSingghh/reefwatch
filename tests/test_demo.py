"""Demo app logic: survey comparison, model bundles, the PDF report and the app's texts."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf
from PIL import Image

from reefwatch.data.datasets import class_names
from reefwatch.data.taxonomy import load_taxonomy
from reefwatch.demo import analysis as A
from reefwatch.demo import texts
from reefwatch.demo.bundle import bundle, manifest, model_checksum
from reefwatch.demo.report import build_pdf, plain
from reefwatch.evaluation.predict import Calibrator
from reefwatch.models.calibrate import priors
from reefwatch.models.ensemble import member_runs

NAMES = class_names(load_taxonomy("configs/taxonomy.yaml"))
CFG = OmegaConf.load("configs/app.yaml")
CORAL, SAND = (220, 40, 40), (200, 190, 150)


class ColourPredictor:
    """Logits from a patch's mean colour: mostly red (about half the patch or more) -> a coral
    genus, otherwise sand."""

    def logits(self, items, batch_size=256, workers=2):
        out = np.zeros((len(items), len(NAMES)))
        for i, b in enumerate(items):
            rgb = np.asarray(Image.open(io.BytesIO(b))).reshape(-1, 3).mean(0)
            out[i, NAMES.index("L2:Porites" if rgb[0] > rgb[1] + 90 else "L1:sand_rubble")] = 8.0
        return out


def calibrator():
    pi, _ = priors(np.ones(len(NAMES)))
    return Calibrator(list(NAMES), pi, pi, 1.0, 0.0)


def photo(coral_until_x: int, w: int = 1200, h: int = 900, seed: int = 0) -> bytes:
    """Red (coral) left of ``coral_until_x``, sand to the right, with mild noise."""
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3), np.float64)
    img[:, :coral_until_x] = CORAL
    img[:, coral_until_x:] = SAND
    img += rng.normal(0, 6, img.shape)
    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 1, 254).astype(np.uint8)).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def survey(n: int, edges: tuple[int, ...], prefix: str) -> list[tuple[str, bytes]]:
    return [(f"{prefix}{i}.jpg", photo(edges[i % len(edges)], seed=i)) for i in range(n)]


@pytest.fixture(scope="module")
def change_result():
    a = survey(12, (720, 960), "a")  # 3 or 4 of 5 grid columns on coral
    b = survey(12, (240, 480), "b")  # 1 or 2
    return A.analyse(a, b, ColourPredictor(), calibrator(), CFG)


def test_grid_points_are_cell_centres():
    g = A.grid_points(900, 1200, 5, 5)
    assert len(g) == 25
    assert sorted(set(g["Column"])) == [120, 360, 600, 840, 1080]
    assert sorted(set(g["Row"])) == [90, 270, 450, 630, 810]


def test_clear_drop_is_likely_change(change_result):
    a, b, comp = change_result
    assert (a.n_usable, b.n_usable, a.n_points, b.n_points) == (12, 12, 300, 300)
    assert comp.decision == "LIKELY_CHANGE" and comp.within_tested_setting
    # 3.5 of 5 columns -> 1.5 of 5 columns, plus the small hard-coral share of sand points.
    assert comp.cover_a_pp == pytest.approx(70, abs=2) and comp.cover_b_pp == pytest.approx(
        30, abs=2
    )
    assert comp.lo_pp < comp.delta_pp < comp.hi_pp < -10 and comp.p_value < 0.001
    assert comp.reasons[0].startswith("Hard coral cover fell from")
    assert "2 false alarms" in comp.reasons[1] and "33 of 41" in comp.reasons[1]
    # Cover over all groups sums to 100 for each survey.
    assert a.cover["cover_pp"].sum() == pytest.approx(100)
    coral, sand = a.group("hard_coral")["cover_pp"], a.group("sand_rubble")["cover_pp"]
    assert coral + sand == pytest.approx(100, abs=1)


def test_same_reef_is_no_clear_change():
    a = survey(12, (720, 960), "a")
    b = [(f"b{i}.jpg", photo(e, seed=100 + i)) for i, e in enumerate((960, 720) * 6)]
    _, _, comp = A.analyse(a, b, ColourPredictor(), calibrator(), CFG)
    assert comp.decision == "NO_CLEAR_CHANGE" and abs(comp.delta_pp) < 1
    assert "smaller than 10 points" in comp.reasons[1]


def test_large_but_noisy_change_is_not_called():
    # Survey A: photos all coral or all sand (huge spread between photos); B: 20% coral.
    a = survey(10, (1200, 0, 1200, 0, 1200, 0, 0, 0, 1200, 1200), "a")
    b = survey(10, (240,), "b")
    _, _, comp = A.analyse(a, b, ColourPredictor(), calibrator(), CFG)
    assert abs(comp.delta_pp) >= 10 and comp.p_value >= 0.05
    assert comp.decision == "NO_CLEAR_CHANGE" and "not statistically clear" in comp.reasons[1]


def test_too_few_photos_is_review_with_the_estimate_shown():
    a, b = survey(3, (960,), "a"), survey(12, (240,), "b")
    sa, sb, comp = A.analyse(a, b, ColourPredictor(), calibrator(), CFG)
    assert comp.decision == "REVIEW" and not comp.within_tested_setting
    assert "survey A has 3 usable photos" in comp.reasons[0]
    assert "information only" in comp.reasons[1] and comp.delta_pp < -10


def test_clipped_photo_is_left_out():
    white = io.BytesIO()
    Image.new("RGB", (1200, 900), (255, 255, 255)).save(white, format="PNG")
    a = survey(10, (720,), "a") + [("white.png", white.getvalue())]
    sa, _, comp = A.analyse(a, survey(10, (720,), "b"), ColourPredictor(), calibrator(), CFG)
    left = [p for p in sa.photos if not p.usable]
    assert [p.name for p in left] == ["white.png"] and "clipped" in left[0].problems[0]
    assert sa.n_photos == 11 and sa.n_usable == 10 and sa.n_points == 250
    assert comp.decision == "NO_CLEAR_CHANGE"
    q = A.quality_table(sa)
    assert q["status"].iloc[-1].startswith("left out: 100% of pixels clipped")


def test_blur_gate_only_when_a_limit_is_set():
    q = {"clip_frac": 0.0, "log_lapvar": 2.0}
    assert A.photo_problems(q, CFG.gates) == []
    gates = OmegaConf.merge(CFG.gates, {"lapvar_min": 3.0})
    assert "too blurred" in A.photo_problems(q, gates)[0]


def test_exif_orientation_is_applied():
    im = Image.new("RGB", (40, 20), (10, 200, 10))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 on display
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    assert A.read_photo(buf.getvalue()).shape[:2] == (40, 20)


def test_points_drawing_and_tables(change_result):
    a, b, comp = change_result
    img = A.draw_points(a.photos[0])
    assert img.shape == a.photos[0].thumb.shape
    assert (img == [242, 166, 0]).all(-1).any()  # at least one coral point drawn in yellow
    t = A.cover_table(a, b)
    assert len(t) == 12 and set(t["survey"]) == {"Survey A", "Survey B"}


def test_pdf_report(change_result):
    a, b, comp = change_result
    model = {"source_run": "run", "model_checksum": "abc123def456"}
    meta = {"site": "Site – 1 → test", "date_a": "2015-06-01"}
    pdf = build_pdf(a, b, comp, model, CFG, meta, commit="1234567")
    assert pdf[:5] == b"%PDF-" and len(pdf) > 10_000
    assert plain("Δ ≥ 10 – ok → “x”") == 'change  >= 10 - ok -> "x"'
    assert plain("café ✓") == "café ?"


def _fake_run(folder: Path, seed: int = 0) -> Path:
    folder.mkdir(parents=True)
    summary = {
        "classes": NAMES,
        "train_class_counts": [1] * len(NAMES),
        "sampler": "sqrt",
        "config": {
            "seed": seed,
            "model": {"name": "convnext_tiny"},
            "data": {"protocol": "official", "manifests": "m", "img_size": 224},
        },
    }
    (folder / "summary.json").write_text(json.dumps(summary))
    (folder / "calibration.json").write_text(
        json.dumps({"temperature": 1.2, "logit_adjustment": {"tau": 0.5}})
    )
    (folder / "best.pt").write_bytes(f"weights {seed}".encode())
    (folder / "last.pt").write_bytes(b"not needed")
    (folder / "logits_val.npz").write_bytes(b"not needed")
    return folder


def test_bundle_single_run(tmp_path):
    run = _fake_run(tmp_path / "results" / "run_seed0")
    m = bundle(run, tmp_path / "models" / "v1")
    out = tmp_path / "models" / "v1"
    assert sorted(m["files"]) == ["best.pt", "calibration.json", "summary.json"]
    assert not (out / "last.pt").exists() and m["source_run"] == "run_seed0"
    assert manifest(out)["model_checksum"] == m["model_checksum"] == model_checksum(m["files"])
    # A plain run folder gets the same checksum computed on the spot.
    assert manifest(run)["model_checksum"] == m["model_checksum"]
    assert Calibrator.from_run(out).temperature == 1.2
    with pytest.raises(FileExistsError):
        bundle(run, out)


def test_bundle_ensemble_keeps_members_inside(tmp_path):
    from reefwatch.models.ensemble import KIND

    res = tmp_path / "results"
    runs = [_fake_run(res / f"run_seed{s}", s) for s in (0, 1)]
    ens = res / "ensemble"
    ens.mkdir()
    summary = json.loads((runs[0] / "summary.json").read_text()) | {
        "kind": KIND, "members": ["run_seed0", "run_seed1"]}  # fmt: skip
    (ens / "summary.json").write_text(json.dumps(summary))
    (ens / "calibration.json").write_text((runs[0] / "calibration.json").read_text())
    assert member_runs(ens) == runs
    m = bundle(ens, tmp_path / "bundle")
    assert "members/run_seed1/best.pt" in m["files"] and m["kind"] == KIND
    assert member_runs(tmp_path / "bundle") == [tmp_path / "bundle" / "members" / f"run_seed{s}"
                                                for s in (0, 1)]  # fmt: skip


def test_tiny_real_model_end_to_end(tmp_path):
    """The real loading path (timm model from a bundle folder) on a tiny untrained network."""
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    from reefwatch.evaluation.predict import load_predictor

    run = _fake_run(tmp_path / "run")
    summary = json.loads((run / "summary.json").read_text())
    summary["config"] = {"amp": False, "seed": 0, "model": {"name": "test_convnext"},
                         "data": {"img_size": 64}}  # fmt: skip
    (run / "summary.json").write_text(json.dumps(summary))
    torch.manual_seed(0)
    net = timm.create_model("test_convnext", pretrained=False, num_classes=len(NAMES))
    torch.save(net.state_dict(), run / "best.pt")
    folder = tmp_path / "bundle"
    bundle(run, folder)
    pred, cal = load_predictor(folder, "cpu"), Calibrator.from_run(folder)
    cfg = OmegaConf.merge(CFG, {"points": {"rows": 2, "cols": 3}})
    a, b, comp = A.analyse(survey(2, (600,), "a"), survey(2, (600,), "b"), pred, cal, cfg)
    assert a.n_points == 12 and comp.decision == "REVIEW"
    assert np.isclose(a.cover["cover_pp"].sum(), 100)


def test_results_section_matches_readme():
    md = texts.results_markdown()
    assert md.startswith("### Patch classifier on ReefNet's held-out test set")
    assert "### Reproduce" not in md and "B2 significance test" in md
    assert "(https://github.com/DishaSingghh/reefwatch/blob/main/docs/TEST_PLAN.md)" in md
    assert texts.section("# T\n## A\nx\n### B\ny\n## C\nz", "## A") == "x\n### B\ny"
    assert texts.section("## A\nx", "## Missing") == ""
    card = texts.doc_markdown("MODEL_CARD.md")
    assert f"]({texts.REPO}/blob/main/configs/train_convnext.yaml)" in card
    assert f"]({texts.REPO}/blob/main/docs/DECISIONS.md)" in card


def test_app_config_matches_the_evaluated_settings():
    pair = OmegaConf.load("configs/pair_model.yaml")
    data = OmegaConf.load("configs/data.yaml")
    assert CFG.gates.clip_max == pair.gates.clip_max
    assert (CFG.gates.min_photos, CFG.gates.min_points) == (pair.gates.min_photos,
                                                            pair.gates.min_points)  # fmt: skip
    assert (CFG.decision.change_min_pp, CFG.decision.alpha) == (pair.change_min_pp, pair.alpha)
    assert (CFG.points.crop_px, CFG.points.store_px, CFG.points.jpeg_quality) == (
        data.patches.crop_px, data.patches.store_px, data.patches.jpeg_quality)  # fmt: skip


def test_app_requirements_match_pyproject():
    import re
    import tomllib

    py = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    wanted = py["dependencies"] + py["optional-dependencies"]["app"]
    lines = [ln.strip() for ln in Path("app/requirements.txt").read_text().splitlines()]
    reqs = [ln for ln in lines if ln and not ln.startswith(("#", "--"))]
    name = lambda r: re.split(r"[<>=!~ ]", r)[0].lower()  # noqa: E731
    assert sorted(map(name, reqs)) == sorted(set(map(name, wanted)))
