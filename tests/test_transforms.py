"""The training crop must keep the labelled pixel near the centre."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from reefwatch.data.transforms import CenterJitterCrop, eval_transform, train_transform  # noqa: E402


def test_centre_stays_within_max_shift():
    crop = CenterJitterCrop(size=224, max_shift=16, seed=0)
    for _ in range(500):
        left, top = crop.offsets(256, 256)
        # The original centre (128, 128) seen from inside the crop:
        cx, cy = 128 - left, 128 - top
        assert abs(cx - 112) <= 16 and abs(cy - 112) <= 16
        assert 0 <= left <= 32 and 0 <= top <= 32  # never outside the image


def test_shift_is_used():
    crop = CenterJitterCrop(size=224, max_shift=16, seed=0)
    lefts = {crop.offsets(256, 256)[0] for _ in range(200)}
    assert len(lefts) > 10


def test_too_small_image_raises():
    with pytest.raises(ValueError):
        CenterJitterCrop(224, 16).offsets(200, 200)


def test_output_shapes():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8))
    mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    assert tuple(train_transform(224, 16, mean, std)(img).shape) == (3, 224, 224)
    out = eval_transform(224, mean, std)
    assert (out(img) == out(img)).all()  # eval is deterministic
