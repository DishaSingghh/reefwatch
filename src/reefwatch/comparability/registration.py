"""Do two photos show the same patch of reef? ORB keypoints + RANSAC homography.

Steps (both images resized to ``long_side`` px first):

1. ORB finds corner-like keypoints and a binary descriptor for each.
2. Each keypoint in A is matched to its two nearest descriptors in B (Hamming distance); a match
   is kept only if the best is clearly better than the second best (Lowe's ratio test).
3. RANSAC (OpenCV's MAGSAC++ variant) fits the homography that most matches agree with; the
   agreeing matches are the inliers.
4. The homography must be plausible: scale between 0.8 and 1.25 and at least 60% overlap.

Status: ``OK`` (strong match), ``WEAK`` (some evidence), ``FAIL`` (no usable alignment). FAIL does
not by itself mean "send to review": real change (coral dying, algae growing) also changes
texture, so registration gets worse exactly when change is real. The pair model sees the
registration numbers as features instead.

Thresholds are starting points (configs/comparability.yaml); ``inlier_ratio_threshold``
calibrates the ratio on negative-control pairs (different quadrats, which should fail).
"""

from __future__ import annotations

import cv2
import numpy as np

from reefwatch.imaging import resize_long_side

DEFAULTS = {
    "long_side": 1024,
    "n_features": 5000,
    "ratio": 0.75,
    "ransac_px": 5.0,
    "ok_min_inliers": 50,
    "ok_min_ratio": 0.25,
    "weak_min_inliers": 20,
    "weak_min_ratio": 0.10,
    "scale_min": 0.8,
    "scale_max": 1.25,
    "min_overlap": 0.6,
    "mask_border_frac": 0.0,
}


def _gray(rgb: np.ndarray, long_side: int) -> np.ndarray:
    return cv2.cvtColor(resize_long_side(rgb, long_side), cv2.COLOR_RGB2GRAY)


def _border_mask(shape: tuple[int, int], frac: float) -> np.ndarray | None:
    """Mask that ignores a border of ``frac`` x side, e.g. where a quadrat frame sits (matches
    on the frame look perfect but say nothing about the reef)."""
    if frac <= 0:
        return None
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    dy, dx = int(h * frac), int(w * frac)
    m[dy : h - dy, dx : w - dx] = 255
    return m


def homography_checks(h_mat: np.ndarray, shape_a, shape_b) -> tuple[float, float]:
    """(scale, overlap) of a homography mapping image A (shape_a) into image B (shape_b).

    scale = sqrt(|det| of the linear part); overlap = area of A's warped outline inside B,
    divided by B's area. A warped outline that is not convex (a folded, impossible mapping)
    gets overlap 0.
    """
    ha, wa = shape_a
    hb, wb = shape_b
    scale = float(np.sqrt(abs(np.linalg.det(h_mat[:2, :2] / h_mat[2, 2]))))
    corners = np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, h_mat).reshape(-1, 2).astype(np.float32)
    if not cv2.isContourConvex(warped):
        return scale, 0.0
    frame = np.float32([[0, 0], [wb, 0], [wb, hb], [0, hb]])
    area, _ = cv2.intersectConvexConvex(warped, frame)
    return scale, float(area / (wb * hb))


def keypoints(img: np.ndarray, cfg: dict | None = None) -> tuple:
    """ORB keypoints and descriptors of one photo, plus the resized grey image's shape. Computed
    once, they can be reused for every registration of that photo (``register_keypoints``)."""
    c = DEFAULTS | dict(cfg or {})
    g = _gray(img, c["long_side"])
    orb = cv2.ORB_create(nfeatures=int(c["n_features"]))
    k, d = orb.detectAndCompute(g, _border_mask(g.shape, c["mask_border_frac"]))
    return k, d, g.shape


def register(img_a: np.ndarray, img_b: np.ndarray, cfg: dict | None = None) -> dict:
    """Align photo A onto photo B. Returns n_matches, n_inliers, inlier_ratio, scale, overlap,
    status ("OK" / "WEAK" / "FAIL") and the 3x3 homography (A -> B, resized pixels) or None."""
    return register_keypoints(keypoints(img_a, cfg), keypoints(img_b, cfg), cfg)


def register_keypoints(kp_a: tuple, kp_b: tuple, cfg: dict | None = None) -> dict:
    """``register`` from the output of ``keypoints`` for each photo."""
    c = DEFAULTS | dict(cfg or {})
    (ka, da, shape_a), (kb, db, shape_b) = kp_a, kp_b
    out = {"n_matches": 0, "n_inliers": 0, "inlier_ratio": 0.0, "scale": float("nan"),
           "overlap": 0.0, "status": "FAIL", "homography": None}  # fmt: skip
    if da is None or db is None or len(ka) < 4 or len(kb) < 4:
        return out
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < c["ratio"] * m[1].distance]
    out["n_matches"] = len(good)
    if len(good) < 4:
        return out
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    h_mat, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, c["ransac_px"],
                                     maxIters=10000, confidence=0.999)  # fmt: skip
    if h_mat is None or mask is None:
        return out
    n_in = int(mask.sum())
    ratio = n_in / len(good)
    scale, overlap = homography_checks(h_mat, shape_a, shape_b)
    sane = c["scale_min"] <= scale <= c["scale_max"] and overlap >= c["min_overlap"]
    if sane and n_in >= c["ok_min_inliers"] and ratio >= c["ok_min_ratio"]:
        status = "OK"
    elif sane and n_in >= c["weak_min_inliers"] and ratio >= c["weak_min_ratio"]:
        status = "WEAK"
    else:
        status = "FAIL"
    out |= {"n_inliers": n_in, "inlier_ratio": float(ratio), "scale": scale, "overlap": overlap,
            "status": status, "homography": h_mat}  # fmt: skip
    return out


def inlier_ratio_threshold(negative_ratios: np.ndarray, reject: float = 0.95) -> float:
    """Inlier-ratio threshold that rejects ``reject`` of the negative-control pairs (photos of
    different quadrats from the same site and year, which should never register)."""
    return float(np.quantile(np.asarray(negative_ratios, dtype=float), reject))
