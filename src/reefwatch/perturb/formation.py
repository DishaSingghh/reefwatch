"""Physics-based perturbations for the synthetic stress test.

Every perturbed image shows the same reef as the original, so any "likely change" answer on an
(original, perturbed) pair is a false alarm by construction. Such pairs are always marked
``is_synthetic = True`` and never mixed with real pairs without that flag.

Water: the revised underwater image formation model (Akkaynak and Treibitz, CVPR 2018) treats
each colour channel c as a direct signal attenuated with coefficient beta_D plus backscatter with
a different coefficient beta_B. Adding an extra slab of water of thickness dz between camera and
reef gives, in linear RGB:

    out = I * exp(-beta_D * dz) + B_inf * (1 - exp(-beta_B * dz))

Red is absorbed fastest, so a longer water path shifts colour in a wavelength-dependent way and
adds haze; a brightness slider cannot produce that pattern. All light-based operations run in
linear RGB (gamma removed), then the sRGB gamma is applied again.

Every call returns the exact parameters used (including random signs and angles) and takes a
seed, so any perturbed image can be re-rendered bit for bit.
"""

from __future__ import annotations

import hashlib
import io

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from reefwatch.imaging import linear_to_srgb, srgb_to_linear

FAMILIES = [
    "water_clear",
    "water_turbid",
    "illum_spectrum",
    "exposure",
    "strobe_falloff",
    "defocus",
    "motion",
    "noise",
    "jpeg",
    "viewpoint",
    "combined",
]


def _to_lin(rgb: np.ndarray) -> np.ndarray:
    return srgb_to_linear(rgb.astype(np.float32) / 255.0)


def _to_u8(lin: np.ndarray) -> np.ndarray:
    return (linear_to_srgb(np.clip(lin, 0, 1)) * 255).round().astype(np.uint8)


def water_slab(rgb: np.ndarray, dz: float, beta_d, beta_b, b_inf) -> np.ndarray:
    """Simulate ``dz`` metres of extra water. Coefficients per metre, b_inf in linear 0..1,
    each a sequence of 3 values (R, G, B)."""
    lin = _to_lin(rgb)
    t_d = np.exp(-np.asarray(beta_d, np.float32) * dz)
    t_b = np.exp(-np.asarray(beta_b, np.float32) * dz)
    return _to_u8(lin * t_d + np.asarray(b_inf, np.float32) * (1.0 - t_b))


def channel_gain(rgb: np.ndarray, gain_r: float, gain_b: float) -> np.ndarray:
    """White-balance error / light spectrum: scale red and blue light, green fixed."""
    return _to_u8(_to_lin(rgb) * np.array([gain_r, 1.0, gain_b], np.float32))


def exposure(rgb: np.ndarray, ev: float) -> np.ndarray:
    """Exposure change of ``ev`` stops (+1 = twice the light); clips like a real sensor."""
    return _to_u8(_to_lin(rgb) * np.float32(2.0**ev))


def strobe_falloff(rgb: np.ndarray, corner_gain: float) -> np.ndarray:
    """Uneven artificial light: gain 1 in the centre falling to ``corner_gain`` at the corners,
    quadratic in the distance from the centre. Needs the full frame, not a patch."""
    h, w = rgb.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((x - (w - 1) / 2) ** 2 + (y - (h - 1) / 2) ** 2) / (
        ((w - 1) / 2) ** 2 + ((h - 1) / 2) ** 2
    )
    gain = 1.0 - (1.0 - corner_gain) * r2
    return _to_u8(_to_lin(rgb) * gain[..., None])


def defocus(rgb: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(rgb, (0, 0), sigma) if sigma > 0 else rgb.copy()


def motion_blur(rgb: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    """Straight-line blur of ``length`` px at ``angle_deg`` (diver movement)."""
    length = max(1, int(round(length)))
    if length == 1:
        return rgb.copy()
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    return cv2.filter2D(rgb, -1, k / k.sum(), borderType=cv2.BORDER_REFLECT_101)


def sensor_noise(rgb: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """High-ISO noise: Gaussian read noise of ``sigma`` (on 0..255) plus Poisson shot noise
    scaled so its standard deviation at mid-grey (128) is also ``sigma``."""
    x = rgb.astype(np.float32)
    k = 128.0 / sigma**2  # photons per grey level
    shot = rng.poisson(x * k) / k
    out = shot + rng.normal(0, sigma, x.shape)
    return np.clip(out, 0, 255).round().astype(np.uint8)


def jpeg(rgb: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def viewpoint_matrix(shape, rotate_deg: float, scale: float, shift_xy) -> np.ndarray:
    """2x3 affine: rotate and scale about the image centre, then shift (px)."""
    h, w = shape[:2]
    m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), rotate_deg, scale)
    m[:, 2] += shift_xy
    return m


def move_points(points: pd.DataFrame, m: np.ndarray, shape) -> pd.DataFrame:
    """Apply the 2x3 affine to Row (y) / Column (x). Points that leave the frame are kept with
    ``in_frame = False`` (never dropped silently)."""
    h, w = shape[:2]
    xy = np.c_[
        points["Column"].to_numpy(float), points["Row"].to_numpy(float), np.ones(len(points))
    ]
    new = xy @ m.T
    out = points.copy()
    out["Column"], out["Row"] = new[:, 0], new[:, 1]
    out["in_frame"] = (
        (new[:, 0] >= 0) & (new[:, 0] <= w - 1) & (new[:, 1] >= 0) & (new[:, 1] <= h - 1)
    )
    return out


def perturb(
    rgb: np.ndarray, family: str, level: int, seed: int, cfg, points: pd.DataFrame | None = None
) -> tuple[np.ndarray, pd.DataFrame | None, dict]:
    """Apply one perturbation family at severity ``level`` (1..5) to a full uint8 RGB image.

    Returns (image, points, params). ``points`` (columns Row, Column) are moved only by the
    viewpoint family and gain an ``in_frame`` column; ``params`` holds every value used,
    including the random ones, plus family, level and seed.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if not 1 <= level <= 5:
        raise ValueError("level must be 1..5")
    rng = np.random.default_rng(seed)
    i = level - 1
    fam = cfg["families"][family]
    px = max(rgb.shape[:2]) / cfg["reference_long_side"]  # pixel sizes scale with the image
    params: dict = {"family": family, "level": level, "seed": seed}
    out_points = None if points is None else points.copy().assign(in_frame=True)

    if family.startswith("water_"):
        w = cfg["water"][fam["preset"]]
        dz = float(fam["dz_m"][i])
        params |= {"preset": fam["preset"], "dz_m": dz}
        out = water_slab(rgb, dz, w["beta_d"], w["beta_b"], w["b_inf"])
    elif family == "illum_spectrum":
        g_r, g_b = (float(v) for v in fam["gain_rb"][i])
        params |= {"gain_r": g_r, "gain_b": g_b}
        out = channel_gain(rgb, g_r, g_b)
    elif family == "exposure":
        ev = float(fam["ev"][i]) * float(rng.choice([-1, 1]))
        params |= {"ev": ev}
        out = exposure(rgb, ev)
    elif family == "strobe_falloff":
        params |= {"corner_gain": float(fam["corner_gain"][i])}
        out = strobe_falloff(rgb, params["corner_gain"])
    elif family == "defocus":
        params |= {"sigma_px": float(fam["sigma_px"][i]) * px}
        out = defocus(rgb, params["sigma_px"])
    elif family == "motion":
        params |= {"length_px": int(round(fam["length_px"][i] * px)),
                   "angle_deg": float(rng.uniform(0, 180))}  # fmt: skip
        out = motion_blur(rgb, params["length_px"], params["angle_deg"])
    elif family == "noise":
        params |= {"sigma": float(fam["sigma"][i])}
        out = sensor_noise(rgb, params["sigma"], rng)
    elif family == "jpeg":
        params |= {"quality": int(fam["quality"][i])}
        out = jpeg(rgb, params["quality"])
    elif family == "viewpoint":
        h, w = rgb.shape[:2]
        direction = rng.uniform(0, 2 * np.pi)
        shift = float(fam["shift_frac"][i]) * max(h, w)
        params |= {
            "rotate_deg": float(fam["rotate_deg"][i]) * float(rng.choice([-1, 1])),
            "scale": float(fam["scale"][i]),
            "shift_px": [shift * float(np.cos(direction)), shift * float(np.sin(direction))],
        }
        m = viewpoint_matrix(rgb.shape, params["rotate_deg"], params["scale"], params["shift_px"])
        # Reflected border fill keeps the image natural-looking; points there are out of frame.
        out = cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)  # fmt: skip
        if points is not None:
            out_points = move_points(points, m, rgb.shape)
            params["points_out_of_frame"] = int((~out_points["in_frame"]).sum())
    else:  # combined: water, then light, then blur, then compression, all at this level
        water_fam = str(rng.choice(["water_clear", "water_turbid"]))
        blur_fam = str(rng.choice(["defocus", "motion"]))
        steps = [water_fam, "illum_spectrum", blur_fam, "jpeg"]
        out, sub = rgb, []
        for k, f in enumerate(steps):
            out, _, p = perturb(out, f, level, int(rng.integers(0, 2**31)) + k, cfg)
            sub.append(p)
        params |= {"steps": sub}
    return out, out_points, params


def stable_seed(*parts) -> int:
    """Seed derived from names (e.g. image id, family, level): the same inputs always give the
    same seed, on any machine (Python's hash() is randomised per process, so it is not used)."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:8], 16)


def pair_specs(image_uid: str, cfg, base_seed: int = 0) -> list[dict]:
    """The synthetic pairs for one image, as specs to render later.

    - ``B-null``: (original, one perturbation) for every family x level (11 x 5 = 55).
    - ``B-null-2``: (perturbation 1, perturbation 2), two different families at random levels,
      ``pairs.null2_per_image`` of them.

    Ground truth is NO_CHANGE for all, and every spec carries ``is_synthetic = True``.
    """
    specs = []
    for fam in FAMILIES:
        for level in range(1, 6):
            seed = stable_seed(base_seed, image_uid, fam, level)
            specs.append({"pair_type": "B-null", "image_uid": image_uid, "is_synthetic": True,
                          "truth": "NO_CHANGE", "a": None,
                          "b": {"family": fam, "level": level, "seed": seed}})  # fmt: skip
    rng = np.random.default_rng(stable_seed(base_seed, image_uid, "null2"))
    for k in range(int(cfg["pairs"]["null2_per_image"])):
        f1, f2 = rng.choice(FAMILIES, size=2, replace=False)
        sides = []
        for side, fam in (("a", f1), ("b", f2)):
            level = int(rng.integers(1, 6))
            sides.append({"family": str(fam), "level": level,
                          "seed": stable_seed(base_seed, image_uid, "null2", k, side)})  # fmt: skip
        specs.append({"pair_type": "B-null-2", "image_uid": image_uid, "is_synthetic": True,
                      "truth": "NO_CHANGE", "a": sides[0], "b": sides[1]})  # fmt: skip
    return specs
