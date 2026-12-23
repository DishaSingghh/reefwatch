"""Small image helpers shared by the quality features and the stress test.

sRGB images (what cameras save) are gamma-encoded: pixel values are not proportional to light.
Physical operations (attenuation, adding light) must happen in linear RGB, so convert first and
encode again afterwards. Formulas: IEC 61966-2-1 (the sRGB standard).
"""

from __future__ import annotations

import cv2
import numpy as np


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """sRGB values in [0, 1] -> linear light in [0, 1]."""
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """Linear light in [0, 1] -> sRGB values in [0, 1]."""
    x = np.clip(np.asarray(x, dtype=np.float32), 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def resize_long_side(rgb: np.ndarray, long_side: int) -> np.ndarray:
    """Resize so the longer side is ``long_side`` px (aspect ratio kept).

    Features are computed at one fixed size so that values from different cameras compare.
    INTER_AREA when shrinking (no aliasing), INTER_CUBIC when enlarging.
    """
    h, w = rgb.shape[:2]
    scale = long_side / max(h, w)
    if scale == 1:
        return rgb
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(rgb, size, interpolation=interp)
