"""Image I/O and debug drawing. Pillow is used ONLY to decode/encode files."""
import numpy as np
from PIL import Image


def load_image(path, max_side=None):
    img = Image.open(path).convert("RGB")
    if max_side and max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return np.asarray(img, dtype=float) / 255.0


def save_image(path, img):
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


def _draw_line(canvas, p, q, color):
    n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1]))) + 1
    xs = np.linspace(p[0], q[0], n).round().astype(int)
    ys = np.linspace(p[1], q[1], n).round().astype(int)
    ok = (xs >= 0) & (xs < canvas.shape[1]) & (ys >= 0) & (ys < canvas.shape[0])
    canvas[ys[ok], xs[ok]] = color


def _draw_box(canvas, p, color, r=2):
    x, y = int(round(p[0])), int(round(p[1]))
    canvas[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = color


def draw_corners(img, pts):
    out = img.copy()
    for p in pts:
        _draw_box(out, p, (1, 0, 0))
    return out


def draw_matches(img_a, img_b, pts_a, pts_b, inliers, max_lines=150):
    """Side-by-side view: green = RANSAC inlier, red = rejected outlier."""
    h = max(img_a.shape[0], img_b.shape[0])
    canvas = np.zeros((h, img_a.shape[1] + img_b.shape[1], 3))
    canvas[:img_a.shape[0], :img_a.shape[1]] = img_a * 0.7
    canvas[:img_b.shape[0], img_a.shape[1]:] = img_b * 0.7
    off = np.array([img_a.shape[1], 0])
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(pts_a))[:max_lines]
    for i in idx:
        color = (0, 1, 0) if inliers[i] else (1, 0, 0)
        _draw_line(canvas, pts_a[i], pts_b[i] + off, color)
        _draw_box(canvas, pts_a[i], color)
        _draw_box(canvas, pts_b[i] + off, color)
    return canvas
