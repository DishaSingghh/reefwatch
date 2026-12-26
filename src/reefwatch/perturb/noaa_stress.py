"""Synthetic stress test on the real NOAA pairs: the repeat survey photographed in worse conditions.

For every pair of the final evaluation (``results/pair_eval/pairs.csv``), every photo of the
later visit is re-rendered under one degradation at a time (``reefwatch.perturb.formation``);
the earlier visit stays as stored. The reef in the photos does not change, so the expert label of
the pair still holds. ``reefwatch.evaluation.stress_eval`` then runs every method on the
degraded pairs. The design is fixed in ``docs/TEST_PLAN.md`` (*Synthetic stress test*).

Steps (each resumable; outputs in ``data/interim/stress/``):

1. ``calibrate`` (CPU, minutes): strengths of the colour families from the real spread of NOAA
   survey colours (``reefwatch.perturb.calibration``), no labels used -> ``calibration.json``.
2. ``render`` (CPU, hours): for each degraded visit, re-read each photo at full resolution from
   NOAA's archive (the file named in the photo log), check that it reproduces its stored patches,
   shrink it to half resolution (the scale of the patches: 512 px crops stored at 256 px), and
   for level 0 (no degradation) and every family x level: degrade the whole photo once, then cut
   the 256 px patches around its points and the 1024 px copy (JPEG quality 90, as stored), compute
   the copy's quality features and register it against the same quadrat's photo of the earlier
   visit. One file per visit in ``render/``, ``quality/``, ``registration/`` and ``visits/``.
3. ``score`` (GPU, about half an hour): the main classifier on every rendered patch, exactly as
   ``reefwatch.evaluation.noaa_predict`` (calibrated probabilities, entropy, ood_knn against the
   stored reference bank) -> ``predictions_<run>/<visit>.parquet``.

Run:  python -m reefwatch.perturb.noaa_stress --root ROOT --step calibrate|render|score
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from omegaconf import OmegaConf

log = logging.getLogger(__name__)
LEVEL0 = "L0"
PATCH_KEEP = ["Image_name", "SITEVISITID", "point_index", "Row", "Column", "expert",
              "patch_status", "padded", "jpeg"]  # fmt: skip


def condition_name(family: str, level: int) -> str:
    return f"{family}@{level}"


def conditions(scfg) -> list[tuple[str, str | None, int]]:
    """(name, family, level), level 0 first."""
    out = [(LEVEL0, None, 0)]
    out += [(condition_name(f, int(lv)), f, int(lv)) for f in scfg.families for lv in scfg.levels]
    return out


def photo_location(source: str) -> tuple:
    """The photo's place in NOAA's archive as ``noaa_photos.read_photo`` takes it, rebuilt from
    the ``source`` column of the photo log (``url`` or ``zip url#member``)."""
    if "#" in source:
        url, member = source.split("#", 1)
        return ("zip", url, member)
    return ("file", source)


def read_source(source: str, session) -> bytes:
    """The photo's bytes: from NOAA's archive (``http...`` sources of the photo log) or, for
    tests and local copies, from a file path."""
    from reefwatch.data.noaa_photos import read_photo

    if str(source).startswith(("http://", "https://")):
        return read_photo(photo_location(source), session)
    return Path(source).read_bytes()


def decode(data: bytes) -> np.ndarray:
    """RGB uint8 exactly as the fetcher decoded it (no EXIF rotation)."""
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def decode_jpeg(data: bytes) -> np.ndarray:
    """A stored JPEG (patch or 1024 px copy) as RGB, the way the pipeline reads it."""
    import cv2

    return cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR),
                        cv2.COLOR_BGR2RGB)  # fmt: skip


def check_photo(img: np.ndarray, stored: pd.DataFrame, crop_px: int, store_px: int,
                quality: int) -> float:  # fmt: skip
    """Largest mean grey-level difference between the stored patches and patches cut again from
    ``img`` (0 when the re-read photo is the one that was fetched)."""
    from reefwatch.data.fetch_patches import crop_patch, encode_jpeg

    worst = 0.0
    ok = stored[stored["patch_status"] == "ok"]
    for r, c, jp in zip(ok["Row"].astype(int), ok["Column"].astype(int), ok["jpeg"], strict=True):
        again = decode_jpeg(encode_jpeg(crop_patch(img, r, c, crop_px, store_px), quality))
        worst = max(worst, float(np.abs(again.astype(int) - decode_jpeg(jp)).mean()))
    return worst


def half_points(points: pd.DataFrame, scale: float) -> pd.DataFrame:
    """Point positions on the shrunk photo (Row/Column are full-resolution pixels)."""
    p = points.copy()
    p["Row"] = np.floor(points["Row"].to_numpy(float) * scale).astype(int)
    p["Column"] = np.floor(points["Column"].to_numpy(float) * scale).astype(int)
    return p


def render_photo(half: np.ndarray, points: pd.DataFrame, name: str, visit: str, conds: list,
                 pcfg: dict, scfg, patch_cfg, view_cfg, qcfg: dict, partners: list,
                 kcfg: dict) -> tuple[list, list, list]:  # fmt: skip
    """Patches, quality rows and registration rows of one photo for every condition.

    ``half``: the photo at half resolution; ``points``: its points with full-resolution Row /
    Column; ``partners``: (image_a, visit_a, keypoints) of the same quadrat at the earlier visit.
    """
    from reefwatch.comparability.quality import quality_features
    from reefwatch.comparability.registration import keypoints, register_keypoints
    from reefwatch.data.fetch_patches import cut_patches, encode_jpeg
    from reefwatch.data.noaa_photos import shrink
    from reefwatch.perturb.formation import perturb, stable_seed, survey_choices

    hp = half_points(points, float(scfg.scale))
    crop = int(round(int(patch_cfg.crop_px) * float(scfg.scale)))
    patches, quality, reg = [], [], []
    for cond, fam, level in conds:
        if fam is None:
            img, params = half, {"family": None, "level": 0}
        else:
            seed = stable_seed(int(scfg.base_seed), name, fam, level)
            choices = survey_choices(visit, fam, level, int(scfg.base_seed))
            img, _, params = perturb(half, fam, level, seed, pcfg, choices=choices)
        cut = cut_patches(img, hp, crop, int(patch_cfg.store_px), int(patch_cfg.jpeg_quality))
        cut["Row"], cut["Column"] = points["Row"].to_numpy(), points["Column"].to_numpy()
        patches.append(cut[PATCH_KEEP].assign(condition=cond))
        view = decode_jpeg(encode_jpeg(shrink(img, int(view_cfg.image_long_side)),
                                       int(view_cfg.image_quality)))  # fmt: skip
        q = quality_features(view, indices=False, **qcfg)
        quality.append({"condition": cond, "Image_name": name, **q,
                        "params": json.dumps(params, default=float)})  # fmt: skip
        if partners:
            kb = keypoints(view, kcfg)
            for image_a, visit_a, ka in partners:
                r = register_keypoints(ka, kb, kcfg)
                reg.append({"condition": cond, "kind": "same_quadrat", "visit_a": visit_a,
                            "visit_b": visit, "image_a": image_a, "image_b": name,
                            **{k: r[k] for k in ("n_matches", "n_inliers", "inlier_ratio",
                                                 "scale", "overlap", "status")}})  # fmt: skip
    return patches, quality, reg


def render_visit(job: dict) -> dict:
    """Render one visit (all photos, all conditions) and write its four files. Runs in a worker
    process; returns the visit's log row."""
    import requests

    from reefwatch.comparability.noaa_pairs import read_rgb
    from reefwatch.comparability.registration import keypoints
    from reefwatch.data.fetch_patches import write_atomic_parquet

    t0 = time.monotonic()
    work, visit = Path(job["work"]), job["visit"]
    scfg, pcfg = OmegaConf.create(job["scfg"]), job["pcfg"]
    patch_cfg, view_cfg = OmegaConf.create(job["patch_cfg"]), OmegaConf.create(job["view_cfg"])
    session = requests.Session()
    session.headers["User-Agent"] = job["user_agent"]
    conds = conditions(scfg)
    patches, quality, reg, photo_log = [], [], [], []
    kp_cache: dict[str, tuple] = {}
    for ph in job["photos"]:
        name = ph["Image_name"]
        if not isinstance(ph["source"], str) or not Path(ph["part"]).exists():
            photo_log.append({"Image_name": name, "status": "not_fetched"})
            continue
        img = None
        for attempt in range(3):
            try:
                img = decode(read_source(ph["source"], session))
                break
            except Exception as e:  # network or archive trouble
                if attempt == 2:  # the visit is written only when complete: retried on a rerun
                    raise RuntimeError(f"{visit}: could not read {name}: {e!r}") from e
                time.sleep(10 * (attempt + 1))
        stored = pd.read_parquet(ph["part"]).sort_values("point_index", ignore_index=True)
        diff = check_photo(img, stored, int(patch_cfg.crop_px), int(patch_cfg.store_px),
                           int(patch_cfg.jpeg_quality))  # fmt: skip
        row = {"Image_name": name, "check_max_diff": diff,
               "width": int(img.shape[1]), "height": int(img.shape[0])}  # fmt: skip
        if diff > float(scfg.check_max_diff):
            photo_log.append(row | {"status": "mismatch"})
            continue
        import cv2

        h, w = img.shape[:2]
        size = (int(round(w * float(scfg.scale))), int(round(h * float(scfg.scale))))
        half = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        del img
        partners = []
        for image_a, visit_a, path_a in ph["partners"]:
            if image_a not in kp_cache:
                kp_cache[image_a] = keypoints(read_rgb(path_a), job["kcfg"])
            partners.append((image_a, visit_a, kp_cache[image_a]))
        pts = stored.drop(columns=["jpeg"])
        p, q, r = render_photo(half, pts, name, visit, conds, pcfg, scfg, patch_cfg, view_cfg,
                               job["qcfg"], partners, job["kcfg"])  # fmt: skip
        patches += p
        quality += q
        reg += r
        photo_log.append(row | {"status": "ok"})
    pt = pd.concat(patches, ignore_index=True) if patches else pd.DataFrame(columns=PATCH_KEEP)
    pt["SITEVISITID"] = visit
    write_atomic_parquet(pt, work / "render" / f"{visit}.parquet")
    write_atomic_parquet(pd.DataFrame(quality), work / "quality" / f"{visit}.parquet")
    write_atomic_parquet(pd.DataFrame(reg), work / "registration" / f"{visit}.parquet")
    summary = {"visit": visit, "photos": len(job["photos"]),
               "ok": sum(r["status"] == "ok" for r in photo_log),
               "mismatch": [r["Image_name"] for r in photo_log if r["status"] == "mismatch"],
               "seconds": round(time.monotonic() - t0, 1), "photo_log": photo_log}  # fmt: skip
    path = work / "visits" / f"{visit}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=1, default=float))
    tmp.replace(path)
    return summary


class Setup:
    """Paths, configs and the visits to degrade, shared by the three steps."""

    def __init__(self, root: Path, args) -> None:
        from reefwatch.evaluation.versions import version_of, versioned

        self.root = root
        self.dcfg = OmegaConf.load(args.config)
        self.ncfg = OmegaConf.load(args.photos_config)
        self.rcfg = OmegaConf.load(args.results_config)
        self.kcfg = OmegaConf.load(args.comparability_config)
        self.mcfg = OmegaConf.load(args.pair_config)
        self.scfg = OmegaConf.load(args.stress_config)
        with open(args.perturb_config, encoding="utf-8") as f:
            self.pcfg = yaml.safe_load(f)
        self.work = root / self.scfg.paths.work
        self.version = version_of(self.rcfg)
        self.pairs_csv = root / versioned(self.mcfg.out, self.version) / "pairs.csv"
        self.interim = root / self.ncfg.paths.interim

    def pairs(self) -> pd.DataFrame:
        if not self.pairs_csv.exists():
            raise FileNotFoundError(f"{self.pairs_csv}: run the final pair evaluation first")
        ev = pd.read_csv(self.pairs_csv, dtype={"visit_t0": str, "visit_t1": str, "site": str})
        return ev

    def photos(self) -> pd.DataFrame:
        """Fetched photos with their visit, quadrat, stored copy and log source. Photos flagged
        by the overlap check are kept here and left out downstream exactly as in the final
        evaluation (cover skips them; registration and quality are computed as for the rest)."""
        from reefwatch.comparability.noaa_pairs import photo_table
        from reefwatch.data.noaa_photos import read_log

        points = pd.read_parquet(self.interim / self.ncfg.paths.points)
        plog = read_log(self.root / self.ncfg.paths.log)
        ph = photo_table(points, plog, self.root / self.ncfg.paths.images)
        ph["SITEVISITID"] = ph["SITEVISITID"].astype(str)
        return ph.merge(plog[["Image_name", "source"]], on="Image_name", how="left")

    def jobs(self) -> list[dict]:
        from reefwatch.comparability.noaa_pairs import same_quadrat_pairs

        ev, ph = self.pairs(), self.photos()
        # The same photo pairs as the registration of the final evaluation.
        sq = same_quadrat_pairs(ph, ev.assign(label=ev["label"]))
        partners_of = {b: list(zip(g["image_a"], g["visit_a"].astype(str), g["path_a"],
                                   strict=True))
                       for b, g in sq.groupby("image_b")} if len(sq) else {}  # fmt: skip
        jobs = []
        pcfg = self.levels_cfg()
        for r in ev.drop_duplicates("visit_t1").itertuples(index=False):
            photos = []
            for p in ph[ph["SITEVISITID"] == r.visit_t1].itertuples(index=False):
                part = (self.root / self.ncfg.paths.parts / r.visit_t1
                        / f"{Path(p.Image_name).stem}.parquet")  # fmt: skip
                photos.append({"Image_name": p.Image_name, "source": p.source, "part": str(part),
                               "partners": partners_of.get(p.Image_name, [])})  # fmt: skip
            jobs.append({"visit": r.visit_t1, "visit_t0": r.visit_t0, "photos": photos,
                         "work": str(self.work), "scfg": OmegaConf.to_container(self.scfg),
                         "pcfg": pcfg, "patch_cfg": OmegaConf.to_container(self.ncfg.patches),
                         "view_cfg": OmegaConf.to_container(self.ncfg.photos),
                         "qcfg": OmegaConf.to_container(self.kcfg.quality),
                         "kcfg": OmegaConf.to_container(self.kcfg.registration),
                         "user_agent": self.ncfg.user_agent})  # fmt: skip
        return jobs

    def levels_cfg(self) -> dict:
        from reefwatch.perturb.calibration import apply

        path = self.work / "calibration.json"
        if not path.exists():
            raise FileNotFoundError(f"{path}: run --step calibrate first")
        return apply(self.pcfg, json.loads(path.read_text())["levels"])


def photo_means(paths: list[str]) -> np.ndarray:
    """Mean linear RGB of each stored 1024 px copy."""
    from reefwatch.comparability.noaa_pairs import read_rgb
    from reefwatch.imaging import srgb_to_linear

    lut = srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0)
    return np.array([lut[read_rgb(p)].reshape(-1, 3).mean(0) for p in paths])


def step_calibrate(s: Setup) -> dict:
    from reefwatch.perturb.calibration import calibrate, spread_targets

    points = pd.read_parquet(s.interim / s.ncfg.paths.points)
    visit_of = points.groupby("Image_name")["SITEVISITID"].first().astype(str)
    quality = pd.read_parquet(s.interim / s.kcfg.noaa.quality_file)
    cal = s.scfg.calibration
    spread = spread_targets(quality, visit_of, tuple(cal.quantiles), int(cal.min_photos))
    ev, ph = s.pairs(), s.photos()
    deg = ph[ph["SITEVISITID"].isin(set(ev["visit_t1"]))]
    log.info("real spread: %d visits; degraded visits: %d (%d photos)", spread["visits"],
             deg["SITEVISITID"].nunique(), len(deg))  # fmt: skip
    means = photo_means(list(deg["path"]))
    levels = calibrate(means, deg["SITEVISITID"].to_numpy(), spread["targets"], s.pcfg,
                       float(cal.max_dz_m))  # fmt: skip
    out = {"spread": spread, "levels": levels, "degraded_visits": int(deg["SITEVISITID"].nunique()),
           "degraded_photos": int(len(deg))}  # fmt: skip
    s.work.mkdir(parents=True, exist_ok=True)
    (s.work / "calibration.json").write_text(json.dumps(out, indent=1))
    for line in calibration_lines(out):
        print(line)
    return out


def calibration_lines(cal: dict) -> list[str]:
    sp, lv = cal["spread"], cal["levels"]
    t = ", ".join(f"{x:.3f}" for x in sp["targets"])
    lines = [
        f"real colour spread: {sp['visits']} visits, {sp['photos']} photos; distance from "
        f"the typical visit: median {sp['distance_median']:.3f}, max "
        f"{sp['distance_max']:.3f}; targets for levels 1/3/5 ({sp['quantiles']}): {t}"
    ]
    for fam in ("water_clear", "water_turbid"):
        d = lv[fam]["dz_m"]
        ok = "" if all(lv[fam]["reached"]) else "  (a target was not reached)"
        lines.append(f"  {fam:14s} extra water (m), levels 1/3/5: {d[0]:.2f} / {d[2]:.2f} / "
                     f"{d[4]:.2f}{ok}")  # fmt: skip
    g = lv["illum_spectrum"]["gain_rb"]
    lines.append("  illum_spectrum gains red/blue, levels 1/3/5: "
                 + " / ".join(f"{g[i][0]:.3f}, {g[i][1]:.3f}" for i in (0, 2, 4)))  # fmt: skip
    return lines


def step_render(s: Setup, workers: int, limit: int | None) -> None:
    jobs = s.jobs()
    done = {p.stem for p in (s.work / "visits").glob("*.json")}
    todo = [j for j in jobs if j["visit"] not in done][:limit]
    n_photos = sum(len(j["photos"]) for j in todo)
    log.info("%d visits to degrade, %d done before; %d photos x %d conditions to render",
             len(todo), len(done), n_photos, len(conditions(s.scfg)))  # fmt: skip
    t0, n = time.monotonic(), 0
    failed = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(render_visit, j): j["visit"] for j in todo}
        for fut in as_completed(futures):
            try:
                row = fut.result()
            except Exception as e:  # reported; the visit is tried again on the next run
                failed.append(futures[fut])
                log.warning("visit %s failed: %r", futures[fut], e)
                continue
            n += 1
            per = (time.monotonic() - t0) / n
            log.info("%d/%d visits (%s: %d/%d photos ok, %.0f s); about %.1f h left", n,
                     len(todo), row["visit"], row["ok"], row["photos"], row["seconds"],
                     per * (len(todo) - n) / 3600)  # fmt: skip
    if failed:
        log.warning("%d visits failed (run the step again): %s", len(failed), failed)
    rows = [json.loads(p.read_text()) for p in sorted((s.work / "visits").glob("*.json"))]
    mism = sum(len(r["mismatch"]) for r in rows)
    log.info("rendered: %d of %d visits; %d photos ok, %d did not match their stored patches",
             len(rows), len(jobs), sum(r["ok"] for r in rows), mism)  # fmt: skip


def step_score(s: Setup, workers: int) -> None:
    from reefwatch.evaluation.noaa_predict import attach_labels, label_points, predict_points
    from reefwatch.evaluation.predict import Calibrator, load_predictor
    from reefwatch.evaluation.test_eval import run_name

    run = Path(s.rcfg.runs.main)
    run = run if run.is_absolute() else s.root / run
    name = run_name(run)
    bank_path = s.root / s.rcfg.noaa.predictions / f"ood_bank_{name}.npz"
    if not bank_path.exists():
        raise FileNotFoundError(f"{bank_path}: run notebook 08 section 1 first")
    with np.load(bank_path) as f:
        bank = f["emb"].astype(np.float32)
    predictor, calibrator = load_predictor(run), Calibrator.from_run(run)
    labels = label_points(pd.read_parquet(s.interim / s.ncfg.paths.points))
    labels["SITEVISITID"] = labels["SITEVISITID"].astype(str)
    out_dir = s.work / f"predictions_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((s.work / "render").glob("*.parquet"))
    todo = [f for f in files if not (out_dir / f.name).exists()]
    log.info("%s: %d visits to score (%d done before)", name, len(todo), len(files) - len(todo))
    for i, f in enumerate(todo, 1):
        pt = pd.read_parquet(f)
        parts = []
        for cond, g in pt.groupby("condition", sort=False):
            g = attach_labels(g.drop(columns=["condition"]).reset_index(drop=True), labels)
            pr = predict_points(g, predictor, calibrator, workers=workers, bank=bank,
                                k=int(s.rcfg.noaa.ood_k))  # fmt: skip
            parts.append(pr.assign(condition=cond))
        from reefwatch.data.fetch_patches import write_atomic_parquet

        write_atomic_parquet(pd.concat(parts, ignore_index=True), out_dir / f.name)
        log.info("%d/%d visits scored (%s, %d patches)", i, len(todo), f.stem, len(pt))
    log.info("predictions in %s", out_dir)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".", help="data root, e.g. a Google Drive folder")
    parser.add_argument("--step", choices=["calibrate", "render", "score"], required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="render at most this many visits")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--photos-config", default="configs/noaa_photos.yaml")
    parser.add_argument("--results-config", default="configs/results.yaml")
    parser.add_argument("--comparability-config", default="configs/comparability.yaml")
    parser.add_argument("--pair-config", default="configs/pair_model.yaml")
    parser.add_argument("--stress-config", default="configs/stress.yaml")
    parser.add_argument("--perturb-config", default="configs/perturb.yaml")
    args = parser.parse_args(argv)
    s = Setup(Path(args.root), args)
    if args.step == "calibrate":
        step_calibrate(s)
    elif args.step == "render":
        step_render(s, args.workers, args.limit)
    else:
        step_score(s, args.workers)


if __name__ == "__main__":
    main()
