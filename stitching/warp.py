"""
Inverse warping onto a common canvas.

Forward-mapping every source pixel through H leaves holes, so instead we loop
over canvas pixels p and look up where they came from:  q = H^{-1} p,
then bilinearly interpolate the source image at q.
"""
import numpy as np

from .filters import bilinear_sample
from .homography import apply_homography
from .linalg import inv3x3


def image_corners(shape):
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float)


def canvas_bounds(shapes, homographies):
    pts = np.vstack([apply_homography(H, image_corners(s)) for s, H in zip(shapes, homographies)])
    xmin, ymin = np.floor(pts.min(0)).astype(int)
    xmax, ymax = np.ceil(pts.max(0)).astype(int)
    return xmin, ymin, xmax, ymax


def feather_weight(shape):
    """Weight that is 1 at the image centre and falls linearly to 0 at the borders."""
    h, w = shape[:2]
    wx = 1.0 - np.abs(np.linspace(-1, 1, w))
    wy = 1.0 - np.abs(np.linspace(-1, 1, h))
    return np.outer(wy, wx) + 1e-6


def warp_image(img, H, canvas_hw, offset, chunk_rows=256):
    """
    img      : (h, w, C) source image
    H        : maps source pixel coords -> panorama coords
    canvas_hw: (Hc, Wc) canvas size
    offset   : (xmin, ymin) of the canvas in panorama coords
    Returns warped image (Hc, Wc, C), feather weight (Hc, Wc), valid mask (Hc, Wc).
    """
    Hc, Wc = canvas_hw
    T = np.array([[1, 0, -offset[0]], [0, 1, -offset[1]], [0, 0, 1.0]])
    Hinv = inv3x3(T @ H)             # canvas -> source

    src = np.concatenate([img, feather_weight(img.shape)[..., None]], axis=2)
    out = np.zeros((Hc, Wc, src.shape[2]))
    valid = np.zeros((Hc, Wc), dtype=bool)
    xs = np.arange(Wc, dtype=float)
    for r0 in range(0, Hc, chunk_rows):            # chunked to limit memory
        r1 = min(Hc, r0 + chunk_rows)
        X, Y = np.meshgrid(xs, np.arange(r0, r1, dtype=float))
        w = Hinv[2, 0] * X + Hinv[2, 1] * Y + Hinv[2, 2]
        sx = (Hinv[0, 0] * X + Hinv[0, 1] * Y + Hinv[0, 2]) / w
        sy = (Hinv[1, 0] * X + Hinv[1, 1] * Y + Hinv[1, 2]) / w
        vals, ok = bilinear_sample(src, sx, sy)
        ok &= w > 0
        out[r0:r1] = vals * ok[..., None]
        valid[r0:r1] = ok
    return out[..., :-1], out[..., -1], valid
