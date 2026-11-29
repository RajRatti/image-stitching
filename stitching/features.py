"""
Harris corner detection + simple patch descriptors.

Harris detector
---------------
For a small window around each pixel, form the 2x2 structure tensor

        M = sum_w [ Ix^2   IxIy ]
                  [ IxIy   Iy^2 ]

Its eigenvalues l1 <= l2 describe how the intensity changes when the window
moves:   both small -> flat,   one large -> edge,   both large -> corner.
Harris' score  R = det(M) - k tr(M)^2 = l1 l2 - k (l1 + l2)^2
Shi-Tomasi score  R = l1 (the smaller eigenvalue).
"""
import numpy as np

from .filters import gaussian_blur, sobel, max_filter, bilinear_sample
from .linalg import eig2x2_sym


def harris_response(gray, sigma_d=1.0, sigma_i=2.0, k=0.05, score="harris"):
    g = gaussian_blur(gray, sigma_d)
    Ix, Iy = sobel(g)
    Sxx = gaussian_blur(Ix * Ix, sigma_i)
    Sxy = gaussian_blur(Ix * Iy, sigma_i)
    Syy = gaussian_blur(Iy * Iy, sigma_i)
    lam_min, lam_max = eig2x2_sym(Sxx, Sxy, Syy)
    if score == "harris":
        R = lam_min * lam_max - k * (lam_min + lam_max) ** 2
    elif score == "shi-tomasi":
        R = lam_min
    else:
        raise ValueError(score)
    return R


def detect_corners(gray, n_corners=1500, border=24, nms_radius=3,
                   rel_threshold=0.001, score="harris", anms=True):
    """
    Returns an (N, 2) array of corner locations as (x, y) = (col, row).
    Steps: response -> local-max NMS -> threshold -> adaptive NMS (spread points out).
    """
    R = harris_response(gray, score=score)
    H, W = R.shape
    local_max = (R == max_filter(R, nms_radius)) & (R > rel_threshold * R.max())
    local_max[:border] = False
    local_max[-border:] = False
    local_max[:, :border] = False
    local_max[:, -border:] = False
    ys, xs = np.nonzero(local_max)
    strength = R[ys, xs]
    order = np.argsort(-strength)[:4000]          # cap for O(n^2) ANMS
    ys, xs, strength = ys[order], xs[order], strength[order]

    if anms and len(xs) > n_corners:
        # Adaptive non-maximal suppression (Brown, Szeliski & Winder 2005):
        # radius_i = distance to the nearest point that is clearly stronger.
        pts = np.stack([xs, ys], 1).astype(float)
        d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=2)
        stronger = strength[None, :] * 0.9 > strength[:, None]
        d2 = np.where(stronger, d2, np.inf)
        radius = d2.min(axis=1)
        keep = np.argsort(-radius)[:n_corners]
        xs, ys = xs[keep], ys[keep]
    else:
        xs, ys = xs[:n_corners], ys[:n_corners]
    return np.stack([xs, ys], 1).astype(float)


def describe(gray, pts, patch=8, spacing=5):
    """
    MOPS-style descriptor: sample an 8x8 grid (spacing 5 px -> 40x40 window) from
    a blurred image, then normalise to zero mean / unit variance so the
    descriptor ignores brightness and contrast changes (bias/gain).
    Returns (descriptors (N, 64), kept_points (N, 2)).
    """
    blurred = gaussian_blur(gray, spacing / 2.0)
    offs = (np.arange(patch) - (patch - 1) / 2.0) * spacing
    ox, oy = np.meshgrid(offs, offs)
    X = pts[:, 0, None, None] + ox[None]
    Y = pts[:, 1, None, None] + oy[None]
    vals, valid = bilinear_sample(blurred, X, Y)
    vals = vals.reshape(len(pts), -1)
    ok = valid.reshape(len(pts), -1).all(axis=1)
    mu = vals.mean(axis=1, keepdims=True)
    sd = vals.std(axis=1, keepdims=True)
    ok &= sd[:, 0] > 1e-4
    desc = (vals - mu) / np.maximum(sd, 1e-8)
    return desc[ok], pts[ok]
