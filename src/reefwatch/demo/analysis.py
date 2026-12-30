"""Compare two photo surveys of the same reef site, the way the evaluation did.

A **survey** is a set of photos of one site at one time (a NOAA visit is about 30 photos along a
permanent transect). The evaluation found that repeat photos are not taken from exactly the same
spot, so ReefWatch never compares photo by photo: it estimates cover for each survey from all its
photos and compares the two estimates.

Every step reuses the code the results were produced with:

1. Each photo gets a regular grid of points; around each point a patch is cut exactly like the
   training patches (``reefwatch.data.fetch_patches.cut_patches``: a 512 px square, stored at
   256 px as JPEG).
2. The classifier scores every patch and the run's calibration turns that into probabilities per
   functional group (``reefwatch.evaluation.noaa_predict.predict_points``).
3. Photos failing the hard photo gates of the pair evaluation (too many clipped pixels; too
   blurred, when a sharpness limit is set) are left out.
4. Cover per survey is the mean probability over the remaining points, with a standard error that
   treats photos as clusters (``reefwatch.change.cover.ratio_cover``).
5. The decision is the significance rule B2 (``reefwatch.decision.baselines.significance``), the
   best method on the 81 real NOAA site pairs: a change of at least 10 points of hard-coral cover
   with p < 0.05 is ``LIKELY_CHANGE``, anything else ``NO_CLEAR_CHANGE``. ``REVIEW`` only when a
   survey has fewer usable photos or points than the pairs the rule was tested on.

Nothing here is fitted; every threshold comes from ``configs/app.yaml``.
"""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from reefwatch.change.cover import ratio_cover
from reefwatch.change.pairs import two_sided_p
from reefwatch.comparability.quality import quality_features
from reefwatch.decision.baselines import significance
from reefwatch.decision.conformal import LIKELY_CHANGE, NO_CLEAR_CHANGE, REVIEW
from reefwatch.imaging import resize_long_side

Z95 = 1.959964
QUALITY_SHOWN = ("clip_frac", "log_lapvar", "lum_mean", "cast_lab", "haze_gb")
GROUP_NAMES = {"hard_coral": "Hard coral", "soft_coral": "Soft coral",
               "cca": "Crustose coralline algae", "other_algae": "Other algae (turf, macro)",
               "sand_rubble": "Sand, rubble, rock", "other": "Other"}  # fmt: skip


def group_name(g: str) -> str:
    return GROUP_NAMES.get(g, g.replace("_", " ").capitalize())


@dataclass
class PhotoResult:
    """One analysed photo: its quality, its scored points and a thumbnail for display."""

    name: str
    sha1: str
    width: int
    height: int
    quality: dict[str, float]
    problems: list[str]
    points: pd.DataFrame  # Row, Column (full-resolution px), padded, p_<group>, pred_group, entropy
    thumb: np.ndarray  # RGB uint8
    thumb_scale: float  # thumbnail px per full-resolution px

    @property
    def usable(self) -> bool:
        return not self.problems


@dataclass
class SurveyResult:
    label: str
    photos: list[PhotoResult]
    cover: pd.DataFrame  # group, cover_pp, se_pp, lo_pp, hi_pp, count_pp (usable photos only)
    n_points: int
    mean_entropy: float
    quality_median: dict[str, float]

    @property
    def n_photos(self) -> int:
        return len(self.photos)

    @property
    def n_usable(self) -> int:
        return sum(p.usable for p in self.photos)

    def group(self, g: str) -> pd.Series:
        return self.cover.set_index("group").loc[g]


@dataclass
class Comparison:
    decision: str
    reasons: list[str]
    group: str
    cover_a_pp: float
    cover_b_pp: float
    delta_pp: float
    se_pp: float
    lo_pp: float
    hi_pp: float
    p_value: float
    within_tested_setting: bool
    quality_gaps: dict[str, float] = field(default_factory=dict)


# --- one photo --------------------------------------------------------------------------------


def read_photo(data: bytes) -> np.ndarray:
    """RGB uint8 array of an uploaded photo, turned upright by its EXIF orientation."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def grid_points(height: int, width: int, rows: int, cols: int) -> pd.DataFrame:
    """Centres of a rows x cols grid of equal cells (Row = y, Column = x, full-resolution px)."""
    r = ((np.arange(rows) + 0.5) * height / rows).astype(int)
    c = ((np.arange(cols) + 0.5) * width / cols).astype(int)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    return pd.DataFrame({"Row": rr.ravel(), "Column": cc.ravel()})


def photo_problems(q: dict[str, float], gates) -> list[str]:
    """Reasons a photo fails the hard gates of the pair evaluation (empty = usable)."""
    out = []
    if q["clip_frac"] > gates.clip_max:
        out.append(f"{100 * q['clip_frac']:.0f}% of pixels clipped (limit "
                   f"{100 * gates.clip_max:.0f}%)")  # fmt: skip
    lap_min = gates.get("lapvar_min")
    if lap_min is not None and q["log_lapvar"] < lap_min:
        out.append(f"too blurred (sharpness {q['log_lapvar']:.2f}, limit {lap_min:.2f})")
    return out


def analyse_photo(data: bytes, name: str, predictor, calibrator, cfg) -> PhotoResult:
    """Quality, gate check and scored grid points of one photo. Holds no full-size copy."""
    from reefwatch.data.fetch_patches import cut_patches
    from reefwatch.evaluation.noaa_predict import predict_points

    rgb = read_photo(data)
    h, w = rgb.shape[:2]
    q = quality_features(rgb, long_side=cfg.quality.long_side, dark_window=cfg.quality.dark_window,
                         indices=False)  # fmt: skip
    p = cfg.points
    pts = grid_points(h, w, int(p.rows), int(p.cols))
    patches = cut_patches(rgb, pts, int(p.crop_px), int(p.store_px), int(p.jpeg_quality))
    scored = predict_points(patches, predictor, calibrator, batch_size=int(p.batch_size),
                            workers=0)  # fmt: skip
    thumb = resize_long_side(rgb, int(cfg.display.thumb_px)) if max(h, w) > cfg.display.thumb_px \
        else rgb  # fmt: skip
    return PhotoResult(
        name=name, sha1=hashlib.sha1(data).hexdigest(), width=w, height=h, quality=q,
        problems=photo_problems(q, cfg.gates),
        points=scored.drop(columns=["patch_status", "point_index"]),
        thumb=np.ascontiguousarray(thumb), thumb_scale=thumb.shape[1] / w,
    )  # fmt: skip


# --- one survey -------------------------------------------------------------------------------


def survey_points(photos: list[PhotoResult]) -> pd.DataFrame:
    """Scored points of the usable photos, with Image_name (the photo's position and name)."""
    parts = [p.points.assign(Image_name=f"{i}:{p.name}")
             for i, p in enumerate(photos) if p.usable]  # fmt: skip
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def summarise_survey(label: str, photos: list[PhotoResult], groups: list[str]) -> SurveyResult:
    """Cover of every group over the usable photos, photos as clusters."""
    pts = survey_points(photos)
    rows = []
    for g in groups:
        if len(pts):
            pts = pts.assign(_hit=pts[f"p_{g}"].astype(float),
                             _count=(pts["pred_group"] == g).astype(float),
                             _all="survey")  # fmt: skip
            c = ratio_cover(pts, "_hit", by="_all").iloc[0]
            count = ratio_cover(pts, "_count", by="_all").iloc[0]["cover_pp"]
            cover, se = float(c["cover_pp"]), float(c["se_pp"])
        else:
            cover = se = count = float("nan")
        rows.append({"group": g, "cover_pp": cover, "se_pp": se,
                     "lo_pp": max(0.0, cover - Z95 * se), "hi_pp": min(100.0, cover + Z95 * se),
                     "count_pp": float(count)})  # fmt: skip
    usable = [p for p in photos if p.usable]
    qmed = {k: float(np.median([p.quality[k] for p in usable])) if usable else float("nan")
            for k in QUALITY_SHOWN}  # fmt: skip
    return SurveyResult(label=label, photos=photos, cover=pd.DataFrame(rows),
                        n_points=int(len(pts)),
                        mean_entropy=float(pts["entropy"].mean()) if len(pts) else float("nan"),
                        quality_median=qmed)  # fmt: skip


# --- the decision -----------------------------------------------------------------------------


def _pct(x: float) -> str:
    return f"{x:.1f}%"


def _pp(x: float) -> str:
    return f"{x:+.1f}"


def compare(a: SurveyResult, b: SurveyResult, cfg) -> Comparison:
    """The significance rule on the two surveys' cover of ``cfg.decision.group``."""
    d, g, t = cfg.decision, cfg.gates, cfg.tested
    grp = d.group
    ca, cb = a.group(grp), b.group(grp)
    delta = float(cb["cover_pp"] - ca["cover_pp"])
    se = float(math.hypot(ca["se_pp"], cb["se_pp"]))
    z = delta / se if se > 0 else (math.inf if delta else 0.0)
    p = two_sided_p(z) if not math.isnan(z) else float("nan")
    gaps = {k: abs(b.quality_median[k] - a.quality_median[k]) for k in QUALITY_SHOWN}

    short = [s for s in (a, b) if s.n_usable < g.min_photos or s.n_points < g.min_points]
    within = not short and not math.isnan(se)
    name = group_name(grp).lower()
    move = "rose" if delta > 0 else "fell" if delta < 0 else "stayed"
    line1 = (f"{group_name(grp)} cover {move} from {_pct(ca['cover_pp'])} to "
             f"{_pct(cb['cover_pp'])}: change {_pp(delta)} points, 95% interval "
             f"{_pp(delta - Z95 * se)} to {_pp(delta + Z95 * se)}.")  # fmt: skip
    tested = (f"On {t.stable_pairs} stable NOAA site pairs this rule raised {t.false_alarms} false "
              f"alarms ({100 * t.false_alarms / t.stable_pairs:.0f}%), and it caught "
              f"{t.caught} of {t.changed_pairs} real changes.")  # fmt: skip
    if not within:
        parts = [f"survey {s.label} has {s.n_usable} usable photos and {s.n_points} points"
                 for s in short] or ["a survey has a single usable photo"]  # fmt: skip
        decision = REVIEW
        reasons = [f"Too little evidence to decide: {'; '.join(parts)}. The rule was tested on "
                   f"surveys of at least {g.min_photos} photos and {g.min_points} points.",
                   "The cover estimates are shown for information only." if math.isnan(se)
                   else line1 + " Shown for information only."]  # fmt: skip
    else:
        call = significance(np.array([delta]), np.array([se]), d.change_min_pp, d.alpha)[0]
        decision = LIKELY_CHANGE if call == "CHANGE" else NO_CLEAR_CHANGE
        if decision == LIKELY_CHANGE:
            why = (f"The change is at least {d.change_min_pp:g} points and statistically clear "
                   f"(p = {p:.3f} < {d.alpha:g}). {tested}")  # fmt: skip
        elif abs(delta) < d.change_min_pp:
            why = (f"The change is smaller than {d.change_min_pp:g} points, the size the rule "
                   f"treats as real {name} change. {tested}")  # fmt: skip
        else:
            why = (
                f"The change is {abs(delta):.1f} points but not statistically clear "
                f"(p = {p:.3f}, needs < {d.alpha:g}): the photos disagree too much. {tested}"
            )
        reasons = [line1, why]
    return Comparison(decision=decision, reasons=reasons, group=grp,
                      cover_a_pp=float(ca["cover_pp"]), cover_b_pp=float(cb["cover_pp"]),
                      delta_pp=delta, se_pp=se, lo_pp=delta - Z95 * se, hi_pp=delta + Z95 * se,
                      p_value=p, within_tested_setting=within, quality_gaps=gaps)  # fmt: skip


def analyse(photos_a: list[tuple[str, bytes]], photos_b: list[tuple[str, bytes]], predictor,
            calibrator, cfg) -> tuple[SurveyResult, SurveyResult, Comparison]:  # fmt: skip
    """Whole comparison from (name, bytes) lists, without caching (the app caches per photo)."""
    groups = calibrator.groups
    a = summarise_survey("A", [analyse_photo(d, n, predictor, calibrator, cfg)
                               for n, d in photos_a], groups)  # fmt: skip
    b = summarise_survey("B", [analyse_photo(d, n, predictor, calibrator, cfg)
                               for n, d in photos_b], groups)  # fmt: skip
    return a, b, compare(a, b, cfg)


# --- display helpers --------------------------------------------------------------------------


def draw_points(
    photo: PhotoResult, group: str = "hard_coral", radius: int | None = None
) -> np.ndarray:
    """Thumbnail with every scored point: filled yellow where the most likely group is ``group``,
    a hollow white ring elsewhere. ``radius`` defaults to about 1% of the thumbnail's long side."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(photo.thumb).convert("RGB")
    radius = radius or max(4, round(max(im.size) / 90))
    line = max(2, radius // 3)
    dr = ImageDraw.Draw(im)
    s = photo.thumb_scale
    for r, c, g in zip(photo.points["Row"], photo.points["Column"], photo.points["pred_group"],
                       strict=True):  # fmt: skip
        x, y = c * s, r * s
        box = (x - radius, y - radius, x + radius, y + radius)
        if g == group:
            dr.ellipse(box, fill=(242, 166, 0), outline=(0, 0, 0), width=line)
        else:
            dr.ellipse(box, outline=(255, 255, 255), width=line)
    return np.asarray(im)


def cover_table(a: SurveyResult, b: SurveyResult) -> pd.DataFrame:
    """Long table for the cover chart: group, survey, cover and its 95% interval."""
    rows = []
    for s in (a, b):
        for _, r in s.cover.iterrows():
            rows.append(
                {
                    "group": group_name(r["group"]),
                    "survey": f"Survey {s.label}",
                    "cover_pp": r["cover_pp"],
                    "lo_pp": r["lo_pp"],
                    "hi_pp": r["hi_pp"],
                }
            )
    return pd.DataFrame(rows)


def quality_table(s: SurveyResult) -> pd.DataFrame:
    """One row per photo of a survey: size, the shown quality values, points and status."""
    rows = []
    for p in s.photos:
        rows.append(
            {
                "photo": p.name,
                "size_px": f"{p.width} x {p.height}",
                "clipped_pct": 100 * p.quality["clip_frac"],
                "sharpness": p.quality["log_lapvar"],
                "brightness": p.quality["lum_mean"],
                "colour_cast": p.quality["cast_lab"],
                "haze": p.quality["haze_gb"],
                "points": int(len(p.points)),
                "hard_coral_pct": 100 * float(p.points["p_hard_coral"].mean()),
                "status": "usable" if p.usable else "left out: " + "; ".join(p.problems),
            }
        )
    return pd.DataFrame(rows)
