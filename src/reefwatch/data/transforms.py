"""Image transforms for patch training.

Stored patches are 256 px squares with the labelled point exactly in the centre. Training crops
224 px with the centre moved by at most ``max_shift`` px, so the labelled pixel never leaves the
middle of the crop (a default RandomResizedCrop could cut it out and teach the wrong class).
Top-down reef photos have no "up", so flips and 90 degree turns are safe. Colour changes are kept
mild on purpose: robustness to colour and haze is measured later, so the model must not be
trained on strong versions of it.
"""

from __future__ import annotations

import random

import torch
from PIL import Image
from torchvision.transforms import v2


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


def train_transform(size: int, max_shift: int, mean, std) -> v2.Compose:
    return v2.Compose(
        [
            CenterJitterCrop(size, max_shift),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            RandomRot90(),
            v2.ColorJitter(brightness=0.2, contrast=0.2, hue=0.02),
            v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.0))], p=0.2),
            v2.PILToTensor(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std),
        ]
    )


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
