"""Image transforms for patch training.

Stored patches are 256 px squares with the labelled point exactly in the centre. Training crops
224 px with the centre moved by at most ``max_shift`` px, so the labelled pixel never leaves the
middle of the crop (a default RandomResizedCrop could cut it out and teach the wrong class).
Top-down reef photos have no "up", so flips and 90 degree turns are safe. Colour changes are kept
mild on purpose: robustness to colour and haze is measured later, so the model must not be
trained on strong versions of it.

``FastTrainTransform`` gives exactly the same output as ``train_transform`` (same random draws in
the same order, same pixels; tested), at about a third of the CPU time. On Colab's two CPU cores
the augmentation, not the GPU, limits training speed. Three steps are faster:

- the hue shift uses PIL's own RGB <-> HSV conversions, read from two tables computed once over
  all 2^24 colours, instead of converting every patch (2.4 ms -> 0.5 ms per patch);
- the blur runs on the uint8 tensor directly, which is what torchvision does internally after
  converting the PIL image to a tensor and back;
- it returns uint8 tensors; ``ToModelInput`` scales and normalises the batch on the GPU with the
  same torchvision functions (elementwise float32, so the values are identical).
"""

from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F


class CenterJitterCrop(torch.nn.Module):
    """Square crop of ``size`` whose centre is within ``max_shift`` px of the image centre."""

    def __init__(self, size: int, max_shift: int, seed: int | None = None):
        super().__init__()
        self.size, self.max_shift = size, max_shift
        self.rng = random.Random(seed)

    def offsets(self, w: int, h: int) -> tuple[int, int]:
        """Top-left corner (left, top) of the crop."""
        if w < self.size or h < self.size:
            raise ValueError(f"image {w}x{h} smaller than crop {self.size}")
        left0, top0 = (w - self.size) // 2, (h - self.size) // 2
        # The shift can never push the crop outside the image.
        dx = self.rng.randint(
            -min(self.max_shift, left0), min(self.max_shift, w - self.size - left0)
        )
        dy = self.rng.randint(-min(self.max_shift, top0), min(self.max_shift, h - self.size - top0))
        return left0 + dx, top0 + dy

    def forward(self, img: Image.Image) -> Image.Image:
        left, top = self.offsets(*img.size)
        return img.crop((left, top, left + self.size, top + self.size))


class RandomRot90(torch.nn.Module):
    """Turn by 0, 90, 180 or 270 degrees."""

    def forward(self, img: Image.Image) -> Image.Image:
        k = random.randint(0, 3)
        return img.rotate(90 * k) if k else img


# The training augmentation (both implementations use these values).
JITTER = {"brightness": 0.2, "contrast": 0.2, "hue": 0.02}
BLUR_KERNEL, BLUR_SIGMA, BLUR_P = 5, (0.1, 1.0), 0.2


def train_transform(size: int, max_shift: int, mean, std) -> v2.Compose:
    return v2.Compose(
        [
            CenterJitterCrop(size, max_shift),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            RandomRot90(),
            v2.ColorJitter(**JITTER),
            v2.RandomApply(
                [v2.GaussianBlur(kernel_size=BLUR_KERNEL, sigma=BLUR_SIGMA)], p=BLUR_P
            ),  # fmt: skip
            v2.PILToTensor(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std),
        ]
    )


_HUE_TABLES: tuple[np.ndarray, np.ndarray] | None = None


def _pack(a: np.ndarray) -> np.ndarray:
    """(..., 3) uint8 -> (...) uint32 holding the three bytes."""
    a = a.astype(np.uint32)
    return (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]


def hue_tables(rows_per_chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """PIL's RGB -> HSV and HSV -> RGB conversions for every 24-bit colour, as packed uint32
    tables (64 MB each). Built once per process in about a second, by PIL itself.

    The 2^24 colours are converted ``rows_per_chunk`` x 4096 at a time (1M colours, about 30 MB
    of scratch), so building needs little memory beyond the two tables themselves. PIL converts
    every pixel on its own, so the chunks give exactly the values of one big conversion."""
    global _HUE_TABLES
    if _HUE_TABLES is None:
        side = 4096
        to_hsv = np.empty(side * side, dtype=np.uint32)
        to_rgb = np.empty(side * side, dtype=np.uint32)
        for start in range(0, side, rows_per_chunk):
            rows = min(rows_per_chunk, side - start)
            c = np.arange(start * side, (start + rows) * side, dtype=np.uint32)
            c = c.reshape(rows, side)
            every = np.stack([c >> 16, (c >> 8) & 255, c & 255], -1).astype(np.uint8)
            sl = slice(start * side, (start + rows) * side)
            to_hsv[sl] = _pack(np.asarray(Image.fromarray(every, "RGB").convert("HSV"))).ravel()
            h, s, v = (Image.fromarray(np.ascontiguousarray(every[..., k])) for k in range(3))
            to_rgb[sl] = _pack(np.asarray(Image.merge("HSV", (h, s, v)).convert("RGB"))).ravel()
        _HUE_TABLES = (to_hsv, to_rgb)
    return _HUE_TABLES


def adjust_hue(img: Image.Image, hue_factor: float) -> Image.Image:
    """Same output as torchvision's ``adjust_hue`` for an RGB PIL image: convert to HSV, add
    ``int(hue_factor * 255)`` to H with wrap-around, convert back. Uses ``hue_tables``."""
    to_hsv, to_rgb = hue_tables()
    shift = np.uint32(int(np.int32(hue_factor * 255).astype(np.uint8)) << 16)
    hsv = np.take(to_hsv, _pack(np.asarray(img)))
    hsv = ((hsv + shift) & np.uint32(0xFF0000)) | (hsv & np.uint32(0xFFFF))
    rgb = np.take(to_rgb, hsv)
    out = np.empty((*rgb.shape, 3), dtype=np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = rgb >> 16, (rgb >> 8) & 255, rgb & 255
    return Image.fromarray(out, "RGB")


class FastTrainTransform:
    """``train_transform`` without its last two steps (scaling and normalising, done on the GPU by
    ``ToModelInput``), computed faster. Returns a uint8 tensor (3, size, size).

    The random draws are the same calls in the same order as ``train_transform``, so with the same
    seeds both give the same image."""

    def __init__(self, size: int, max_shift: int):
        self.crop = CenterJitterCrop(size, max_shift)
        self.rot = RandomRot90()
        self.jitter = v2.ColorJitter(**JITTER)
        self.blur = v2.GaussianBlur(kernel_size=BLUR_KERNEL, sigma=BLUR_SIGMA)
        hue_tables()  # built before the data-loading workers start, so they share it

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = self.crop(img)
        if torch.rand(1) < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if torch.rand(1) < 0.5:
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        img = self.rot(img)
        p = self.jitter.make_params([])
        for fn_id in p["fn_idx"].tolist():
            if fn_id == 0:
                img = F.adjust_brightness(img, p["brightness_factor"])
            elif fn_id == 1:
                img = F.adjust_contrast(img, p["contrast_factor"])
            elif fn_id == 3:
                img = adjust_hue(img, p["hue_factor"])
        x = F.pil_to_tensor(img)
        if torch.rand(1) < BLUR_P:
            x = F.gaussian_blur(x, [BLUR_KERNEL, BLUR_KERNEL], self.blur.make_params([])["sigma"])
        return x


class ToModelInput:
    """A batch from ``FastTrainTransform`` (uint8) to the model's input: the same scaling and
    normalisation as ``train_transform``. Float batches pass through unchanged."""

    def __init__(self, mean, std):
        self.mean, self.std = list(mean), list(std)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.uint8:
            return x
        return F.normalize(F.to_dtype(x, torch.float32, scale=True), self.mean, self.std)


def eval_transform(size: int, mean, std) -> v2.Compose:
    """Deterministic centre crop only: val, cal and test never see augmentation."""
    return v2.Compose(
        [
            v2.CenterCrop(size),
            v2.PILToTensor(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std),
        ]
    )
