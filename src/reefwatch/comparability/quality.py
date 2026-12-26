"""Image-quality features for deciding whether two survey photos can be compared.

Every feature is computed on the image resized to ``long_side`` px (1024 by default), so values
from different cameras are comparable. A pair is described by differences and worst cases
(``pair_features``), not by absolute values: a sharp photo of sand has low edge energy, so
"blurry" only means something relative to the other photo of the same spot.

| Feature | Meaning | Reliability |
|---|---|---|
| ``clip_frac`` | share of pixels at 0 or 255 in any channel (bad exposure) | high |
| ``lum_mean`` | mean grey level, 0..1 | high |
| ``r_rg``, ``r_bg`` | red/green and blue/green ratio of mean linear light (colour cast) | high |
| ``lab_a``, ``lab_b``, ``cast_lab`` | mean CIELab a*, b* and their length (cast) | high |
| ``log_lapvar`` | log variance of the Laplacian (sharpness) | medium: depends on texture |
| ``haze_gb`` | green-blue dark channel (veiling light, i.e. haze) | medium: white sand breaks it |
| ``uciqe``, ``uiqm`` | published underwater quality indices | low (noisy); kept for comparison |

Haze: He et al.'s dark channel prior (CVPR 2009) uses the darkest channel in a local window;
underwater the red channel is almost always dark, so only green and blue are used (Drews et al.,
ICCV Workshops 2013).
"""

from __future__ import annotations

import cv2
import numpy as np

from reefwatch.imaging import resize_long_side, srgb_to_linear

EPS = 1e-6


def _lab(rgb: np.ndarray) -> np.ndarray:
    """CIELab with L* in 0..100 and a*, b* roughly -128..127 (D65), float32."""
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


def uciqe(rgb: np.ndarray) -> float:
    """UCIQE (Yang and Sowmya, IEEE TIP 2015): 0.4680 sd(chroma) + 0.2745 con_L + 0.2576 mean(sat).

    Scaling used here (implementations differ; only differences within this project matter):
    L* and chroma C* = sqrt(a*^2 + b*^2) divided by 100; con_L = 99th - 1st percentile of L;
    saturation = C*/L* on pixels with L* > 1 (black pixels have no defined saturation).
    """
    lab = _lab(rgb)
    lum = lab[..., 0] / 100.0
    chroma = np.hypot(lab[..., 1], lab[..., 2]) / 100.0
    con_l = float(np.percentile(lum, 99) - np.percentile(lum, 1))
    lit = lab[..., 0] > 1
    sat = float((chroma[lit] / lum[lit]).mean()) if lit.any() else 0.0
    return 0.4680 * float(chroma.std()) + 0.2745 * con_l + 0.2576 * sat


def _trimmed_mean(x: np.ndarray, alpha: float = 0.1) -> float:
    """Mean after dropping the lowest and highest ``alpha`` share of values."""
    x = np.sort(x.ravel())
    k = int(alpha * len(x))
    return float(x[k : len(x) - k].mean()) if len(x) > 2 * k else float(x.mean())


def _blocks(x: np.ndarray, size: int) -> np.ndarray:
    """Non-overlapping ``size`` x ``size`` blocks of a 2-D array (edge remainder dropped),
    shape (n_blocks, size * size)."""
    h, w = (x.shape[0] // size) * size, (x.shape[1] // size) * size
    b = x[:h, :w].reshape(h // size, size, w // size, size).swapaxes(1, 2)
    return b.reshape(-1, size * size)


def _eme(x: np.ndarray, size: int) -> float:
    """Enhancement measure: 2/(k1 k2) * sum over blocks of log(max/min); blocks with a zero
    max or min add nothing."""
    b = _blocks(x, size)
    mx, mn = b.max(1), b.min(1)
    ok = (mn > 0) & (mx > 0)
    return float(2.0 / len(b) * np.log(mx[ok] / mn[ok]).sum()) if len(b) else 0.0


def uiqm(rgb: np.ndarray, block: int = 10) -> float:
    """UIQM (Panetta et al., IEEE J. Oceanic Eng. 2016) = 0.0282 UICM + 0.2953 UISM + 3.5753 UIConM.

    Circulating copies of the formula disagree (some swap the UISM and UIConM weights, or the
    mean and spread terms in UICM). This follows the form most implementations use:

    - UICM (colourfulness): RG = R - G, YB = (R + G)/2 - B, alpha-trimmed (10% each side) means mu
      and spreads sigma; UICM = -0.0268 sqrt(mu_RG^2 + mu_YB^2) + 0.1586 sqrt(sig_RG^2 + sig_YB^2).
    - UISM (sharpness): per channel, Sobel edge magnitude times the channel, then EME over blocks;
      weighted 0.299 / 0.587 / 0.114 for R / G / B.
    - UIConM (contrast): -1/(k1 k2) * sum over blocks of r log r, r = (max - min)/(max + min),
      max and min over all channels of the block.

    [UNVERIFIED — check: equations against the original paper; the stored constants match the
    commonly used implementation, which is enough for comparing photos within this project.]
    """
    x = rgb.astype(np.float64)
    return float(0.0282 * _uicm(x) + 0.2953 * _uism(x, block) + 3.5753 * _uiconm(x, block))


def _uicm(x: np.ndarray) -> float:
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    rg, yb = r - g, (r + g) / 2 - b
    mu_rg, mu_yb = _trimmed_mean(rg), _trimmed_mean(yb)
    sig_rg, sig_yb = ((rg - mu_rg) ** 2).mean(), ((yb - mu_yb) ** 2).mean()
    return float(-0.0268 * np.sqrt(mu_rg**2 + mu_yb**2) + 0.1586 * np.sqrt(sig_rg + sig_yb))


def _uism(x: np.ndarray, block: int) -> float:
    total = 0.0
    for c, weight in enumerate((0.299, 0.587, 0.114)):
        ch = x[..., c]
        edges = np.hypot(cv2.Sobel(ch, cv2.CV_64F, 1, 0), cv2.Sobel(ch, cv2.CV_64F, 0, 1))
        total += weight * _eme(edges * ch / 255.0, block)
    return total


def _uiconm(x: np.ndarray, block: int) -> float:
    blocks = np.concatenate([_blocks(x[..., c], block) for c in range(3)], axis=1)
    if not len(blocks):
        return 0.0
    mx, mn = blocks.max(1), blocks.min(1)
    top, bot = mx - mn, mx + mn
    ok = (top > 0) & (bot > 0)
    ratio = top[ok] / bot[ok]
    return float(-(ratio * np.log(ratio)).sum() / len(blocks))


_LIN = srgb_to_linear(np.arange(256) / 255.0)  # linear light of each 8-bit value


def _clipped(img: np.ndarray) -> np.ndarray:
    """True where any channel is 0 or 255."""
    m = (img == 0) | (img == 255)
    return m[..., 0] | m[..., 1] | m[..., 2]


def quality_features(rgb: np.ndarray, long_side: int = 1024, dark_window: int = 15,
                     uiqm_block: int = 10, indices: bool = True) -> dict[str, float]:  # fmt: skip
    """All quality features of one RGB uint8 image (H x W x 3). ``indices=False`` leaves out
    the two published indices (UCIQE, UIQM), which the pair model does not use and which take
    most of the time; the other values are unchanged."""
    img = resize_long_side(rgb, long_side)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lin = _LIN[img]  # = srgb_to_linear(img / 255.0), looked up
    lab = _lab(img)
    a, b = float(lab[..., 1].mean()), float(lab[..., 2].mean())
    gb_min = np.minimum(img[..., 1], img[..., 2])
    dark = cv2.erode(gb_min, np.ones((dark_window, dark_window), np.uint8))  # local minimum
    g_mean = float(lin[..., 1].mean())
    out = {
        "log_lapvar": float(np.log(cv2.Laplacian(gray, cv2.CV_64F).var() + EPS)),
        "r_rg": float(lin[..., 0].mean() / (g_mean + EPS)),
        "r_bg": float(lin[..., 2].mean() / (g_mean + EPS)),
        "lab_a": a,
        "lab_b": b,
        "cast_lab": float(np.hypot(a, b)),
        "lum_mean": float(gray.mean() / 255.0),
        "clip_frac": float(_clipped(img).mean()),
        "haze_gb": float(dark.mean() / 255.0),
    }
    if indices:
        out |= {"uciqe": uciqe(img), "uiqm": uiqm(img, uiqm_block)}
    return out


def pair_features(q1: dict[str, float], q2: dict[str, float]) -> dict[str, float]:
    """Pair features: absolute difference of every feature (``d_<name>``), plus the worst image
    of the pair for sharpness (``min_log_lapvar``) and exposure (``max_clip_frac``)."""
    out = {f"d_{k}": abs(q1[k] - q2[k]) for k in q1}
    out["min_log_lapvar"] = min(q1["log_lapvar"], q2["log_lapvar"])
    out["max_clip_frac"] = max(q1["clip_frac"], q2["clip_frac"])
    return out
