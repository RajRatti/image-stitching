"""
Basic image filtering written with NumPy slicing (no scipy.ndimage / OpenCV).
Images are float arrays, shape (H, W) or (H, W, C), values in [0, 1].
"""
import numpy as np


def to_gray(img):
    if img.ndim == 2:
        return img
    return img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114


def gaussian_kernel1d(sigma, radius=None):
    if radius is None:
        radius = max(1, int(3.0 * sigma + 0.5))
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum()


def correlate1d(img, kernel, axis):
    """1-D correlation along `axis` with reflect padding: out[x] = sum_i k[i] img[x + i - r]."""
    kernel = np.asarray(kernel, dtype=float)
    r = len(kernel) // 2
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r, r)
    padded = np.pad(img, pad, mode="reflect")
    n = img.shape[axis]
    out = np.zeros(img.shape, dtype=float)
    for i, w in enumerate(kernel):
        if w == 0:
            continue
        sl = [slice(None)] * img.ndim
        sl[axis] = slice(i, i + n)
        out += w * padded[tuple(sl)]
    return out


def separable(img, kernel):
    return correlate1d(correlate1d(img, kernel, 0), kernel, 1)


def gaussian_blur(img, sigma):
    if sigma <= 0:
        return img.astype(float)
    return separable(img, gaussian_kernel1d(sigma))


def sobel(gray):
    """Image gradients (Ix, Iy) with the Sobel operator (smooth x derivative)."""
    smooth = np.array([1.0, 2.0, 1.0]) / 4.0
    deriv = np.array([-1.0, 0.0, 1.0]) / 2.0
    Ix = correlate1d(correlate1d(gray, smooth, 0), deriv, 1)
    Iy = correlate1d(correlate1d(gray, deriv, 0), smooth, 1)
    return Ix, Iy


def max_filter(img, radius):
    """Square max filter (separable, since max over a box = max of row-maxes)."""
    out = img
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (radius, radius)
        p = np.pad(out, pad, mode="constant", constant_values=-np.inf)
        n = out.shape[axis]
        acc = np.full(out.shape, -np.inf)
        for i in range(2 * radius + 1):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(i, i + n)
            acc = np.maximum(acc, p[tuple(sl)])
        out = acc
    return out


def bilinear_sample(img, x, y):
    """
    Sample img at real-valued coordinates (x = column, y = row).
    Returns (values, valid) where valid marks points inside the image.
    Works for (H, W) and (H, W, C) images; x, y can be any (same) shape.
    """
    H, W = img.shape[:2]
    valid = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    xc = np.clip(x, 0, W - 1)
    yc = np.clip(y, 0, H - 1)
    x0 = np.floor(xc).astype(int)
    y0 = np.floor(yc).astype(int)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    ax = xc - x0
    ay = yc - y0
    if img.ndim == 3:
        ax = ax[..., None]
        ay = ay[..., None]
    top = img[y0, x0] * (1 - ax) + img[y0, x1] * ax
    bot = img[y1, x0] * (1 - ax) + img[y1, x1] * ax
    return top * (1 - ay) + bot * ay, valid


def resize(img, scale):
    """Downscale/upscale by `scale` (anti-aliased with a Gaussian when shrinking)."""
    if scale == 1.0:
        return img
    if scale < 1.0:
        img = gaussian_blur(img, 0.5 / scale) if img.ndim == 2 else \
            np.stack([gaussian_blur(img[..., c], 0.5 / scale) for c in range(img.shape[2])], -1)
    H, W = img.shape[:2]
    nh, nw = max(1, int(round(H * scale))), max(1, int(round(W * scale)))
    ys = (np.arange(nh) + 0.5) / scale - 0.5
    xs = (np.arange(nw) + 0.5) / scale - 0.5
    X, Y = np.meshgrid(xs, ys)
    out, _ = bilinear_sample(img, X, Y)
    return out
