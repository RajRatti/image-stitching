"""
Blending warped images into one panorama.

feather_blend   : weighted average, weights fall off toward each image's border.
laplacian_blend : multi-band blending (Burt & Adelson 1983). Each image is split
                  into frequency bands (a Laplacian pyramid); low frequencies are
                  blended over a wide region, high frequencies over a narrow one.
                  This hides exposure differences without ghosting fine detail.
"""
import numpy as np

from .filters import correlate1d

_BINOMIAL = np.array([1, 4, 6, 4, 1], dtype=float) / 16.0


def _blur(img, k=_BINOMIAL):
    return correlate1d(correlate1d(img, k, 0), k, 1)


def pyr_down(img):
    return _blur(img)[::2, ::2]


def pyr_up(img, shape):
    """Upsample to `shape` (H, W): insert zeros, then blur with 2x the kernel per axis."""
    up = np.zeros(tuple(shape[:2]) + img.shape[2:])
    up[::2, ::2] = img[: (shape[0] + 1) // 2, : (shape[1] + 1) // 2]
    return _blur(up, 2 * _BINOMIAL)


def gaussian_pyramid(img, levels):
    pyr = [img]
    for _ in range(levels - 1):
        pyr.append(pyr_down(pyr[-1]))
    return pyr


def laplacian_pyramid(img, levels):
    g = gaussian_pyramid(img, levels)
    lap = [g[i] - pyr_up(g[i + 1], g[i].shape) for i in range(levels - 1)]
    lap.append(g[-1])
    return lap


def collapse(lap):
    img = lap[-1]
    for band in reversed(lap[:-1]):
        img = band + pyr_up(img, band.shape)
    return img


def push_pull_fill(img, valid):
    """
    Fill the invalid (black) region of a warped image by smooth extrapolation,
    so the pyramid does not drag black borders into the overlap at coarse levels.
    """
    if valid.all() or min(img.shape[:2]) < 4:
        if not valid.all():
            mean = img[valid].mean(0) if valid.any() else 0.0
            img = np.where(valid[..., None], img, mean)
        return img
    v = valid.astype(float)
    num = pyr_down(img * v[..., None])
    den = pyr_down(v)
    small = num / np.maximum(den, 1e-8)[..., None]
    small = push_pull_fill(small, den > 1e-3)
    up = pyr_up(small, img.shape)
    # pyr_up on a dense image is a smooth upsample; use it for the holes
    return np.where(valid[..., None], img, up)


def feather_blend(images, weights, valids):
    num = np.zeros_like(images[0])
    den = np.zeros(images[0].shape[:2])
    for img, w, v in zip(images, weights, valids):
        w = w * v
        num += img * w[..., None]
        den += w
    return num / np.maximum(den, 1e-8)[..., None], den > 0


def laplacian_blend(images, weights, valids, levels=6):
    H, W = images[0].shape[:2]
    levels = int(max(1, min(levels, np.floor(np.log2(min(H, W))) - 2)))
    union = np.any(valids, axis=0)

    # hard seam: each pixel belongs to the image whose centre it is closest to
    stack = np.stack([w * v for w, v in zip(weights, valids)])
    owner = np.argmax(stack, axis=0)

    out_pyr, mask_sum = None, None
    for i, (img, v) in enumerate(zip(images, valids)):
        mask = ((owner == i) & v).astype(float)
        lap = laplacian_pyramid(push_pull_fill(img, v), levels)
        gm = gaussian_pyramid(mask, levels)        # smoothed seam per band
        if out_pyr is None:
            out_pyr = [np.zeros_like(b) for b in lap]
            mask_sum = [np.zeros_like(m) for m in gm]
        for l in range(levels):
            out_pyr[l] += lap[l] * gm[l][..., None]
            mask_sum[l] += gm[l]
    for l in range(levels):
        out_pyr[l] /= np.maximum(mask_sum[l], 1e-8)[..., None]
    pano = collapse(out_pyr)
    return np.clip(pano, 0, 1) * union[..., None], union
