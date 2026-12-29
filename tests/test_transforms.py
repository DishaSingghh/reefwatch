"""The training crop must keep the labelled pixel near the centre."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

import random  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.transforms.v2 import functional as F  # noqa: E402

from reefwatch.data.transforms import (  # noqa: E402
    CenterJitterCrop,
    FastTrainTransform,
    ToModelInput,
    adjust_hue,
    eval_transform,
    train_transform,
)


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


def reef_like(seed: int, size: int = 256) -> Image.Image:
    """Smooth random colours, so hue and blur have something to act on."""
    import cv2

    rng = np.random.default_rng(seed)
    a = rng.normal(110, 45, (size, size, 3)).clip(0, 255).astype(np.uint8)
    return Image.fromarray(cv2.GaussianBlur(a, (0, 0), 2))


def test_hue_tables_match_torchvision():
    for seed, img in enumerate([reef_like(0, 64), Image.fromarray(
            np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8))]):  # fmt: skip
        for hf in (-0.02, -0.0137, 0.0, 0.004, 0.0199, 0.3):
            assert np.array_equal(np.asarray(adjust_hue(img, hf)),
                                  np.asarray(F.adjust_hue(img, hf))), (seed, hf)  # fmt: skip


def test_fast_transform_gives_the_same_images():
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    slow = train_transform(224, 16, mean, std)
    fast, to_input = FastTrainTransform(224, 16), ToModelInput(mean, std)
    blurs = []
    make_params = fast.blur.make_params
    fast.blur.make_params = lambda flat: blurs.append(1) or make_params(flat)
    for seed in range(40):
        img = reef_like(seed)
        outs = []
        for t, crop in ((slow, slow.transforms[0]), (fast, fast.crop)):
            torch.manual_seed(seed)
            random.seed(seed)
            crop.rng.seed(seed)
            outs.append(t(img))
        assert outs[1].dtype == torch.uint8 and tuple(outs[1].shape) == (3, 224, 224)
        assert torch.equal(to_input(outs[1].unsqueeze(0))[0], outs[0]), seed
    assert 0 < len(blurs) < 40  # both branches of the random blur were compared
    # A batch of floats passes through unchanged.
    x = torch.rand(2, 3, 4, 4)
    assert to_input(x) is x


def test_hue_tables_built_in_chunks_match_pil(monkeypatch):
    import reefwatch.data.transforms as T

    monkeypatch.setattr(T, "_HUE_TABLES", None)
    to_hsv, to_rgb = T.hue_tables(rows_per_chunk=1000)  # last chunk is shorter (4096 rows)
    rgb = np.random.default_rng(0).integers(0, 256, (1, 5000, 3), dtype=np.uint8)
    rgb[0, :4] = [[0, 0, 0], [255, 255, 255], [255, 0, 0], [12, 200, 77]]
    hsv = np.asarray(Image.fromarray(rgb, "RGB").convert("HSV"))
    assert np.array_equal(to_hsv[T._pack(rgb)], T._pack(hsv))
    back = Image.merge(
        "HSV", [Image.fromarray(np.ascontiguousarray(hsv[..., k])) for k in range(3)]
    )
    assert np.array_equal(to_rgb[T._pack(hsv)], T._pack(np.asarray(back.convert("RGB"))))
