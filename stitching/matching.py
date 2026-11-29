"""Descriptor matching: nearest neighbour + Lowe ratio test + mutual check."""
import numpy as np


def pairwise_sq_dists(a, b):
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b   (all pairs at once)
    d = np.sum(a * a, 1)[:, None] + np.sum(b * b, 1)[None, :] - 2.0 * a @ b.T
    return np.maximum(d, 0.0)


def match_descriptors(d1, d2, ratio=0.8, mutual=True):
    """Returns an (M, 2) int array of index pairs (i into d1, j into d2)."""
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), dtype=int)
    D = pairwise_sq_dists(d1, d2)
    two = np.argpartition(D, 1, axis=1)[:, :2]
    rows = np.arange(len(d1))
    a, b = D[rows, two[:, 0]], D[rows, two[:, 1]]
    best = np.where(a <= b, two[:, 0], two[:, 1])
    d_best, d_second = np.minimum(a, b), np.maximum(a, b)
    keep = np.sqrt(d_best) < ratio * np.sqrt(d_second)
    if mutual:
        keep &= np.argmin(D, axis=0)[best] == rows
    return np.stack([rows[keep], best[keep]], 1)
