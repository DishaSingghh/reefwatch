"""Registration recovers a known shift/rotation and refuses unrelated photos."""

import cv2
import numpy as np
import pytest

from reefwatch.comparability.registration import (
    homography_checks,
    inlier_ratio_threshold,
    register,
)
from tests.test_quality import texture


def warp(img, angle=3.0, shift=(15, -10), scale=1.02):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[:, 2] += shift
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT_101), np.vstack(
        [m, [0, 0, 1]]
    )


def test_same_reef_moved_a_little_registers():
    img = texture(480, 640, seed=3)
    moved, true_h = warp(img)
    r = register(img, moved, {"long_side": 640})
    assert r["status"] == "OK"
    assert r["inlier_ratio"] > 0.5 and r["scale"] == pytest.approx(1.02, abs=0.02)
    # Recovered homography maps the image centre where the true one does (within 2 px).
    c = np.float32([[[320, 240]]])
    got = cv2.perspectiveTransform(c, r["homography"])
    want = cv2.perspectiveTransform(c, true_h)
    assert np.abs(got - want).max() < 2


def test_different_reef_fails():
    r = register(texture(480, 640, seed=4), texture(480, 640, seed=5), {"long_side": 640})
    assert r["status"] == "FAIL"


def test_flat_image_fails_cleanly():
    flat = np.full((200, 200, 3), 90, np.uint8)
    r = register(flat, flat)
    assert r["status"] == "FAIL" and r["n_inliers"] == 0


def test_homography_checks():
    eye = np.eye(3)
    assert homography_checks(eye, (100, 200), (100, 200)) == pytest.approx((1.0, 1.0))
    shifted = np.array([[1, 0, 100], [0, 1, 0], [0, 0, 1]], float)  # half the width off-frame
    assert homography_checks(shifted, (100, 200), (100, 200))[1] == pytest.approx(0.5)


def test_threshold_rejects_95_percent_of_negatives():
    neg = np.linspace(0, 0.2, 101)
    t = inlier_ratio_threshold(neg)
    assert (neg > t).mean() <= 0.05


def test_register_from_cached_keypoints_is_identical():
    from reefwatch.comparability.registration import keypoints, register, register_keypoints

    a = texture(300, 400, seed=3)
    b = np.roll(a, 9, axis=1)
    r1 = register(a, b)
    r2 = register_keypoints(keypoints(a), keypoints(b))
    assert {k: r1[k] for k in ("n_matches", "n_inliers", "status")} == {
        k: r2[k] for k in ("n_matches", "n_inliers", "status")
    }
