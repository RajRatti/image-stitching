"""
Homography estimation.

A homography H (3x3, defined up to scale) maps a point (x, y) to (u, v):

    [u']   [h1 h2 h3] [x]
    [v'] = [h4 h5 h6] [y] ,   u = u'/w',  v = v'/w'
    [w']   [h7 h8 h9] [1]

Clearing denominators, each correspondence gives two LINEAR equations in
h = (h1..h9):

    -x h1 - y h2 - h3                + u x h7 + u y h8 + u h9 = 0
                 -x h4 - y h5 - h6   + v x h7 + v y h8 + v h9 = 0

Stacking n >= 4 matches gives the homogeneous system A h = 0 (A is 2n x 9).
With noisy data there is no exact solution, so we minimise ||A h|| subject
to ||h|| = 1. The minimiser is the right singular vector of A with the
smallest singular value (the DLT algorithm).
"""
import numpy as np

from .linalg import inv3x3, null_vector, solve_batched


def to_homogeneous(pts):
    return np.hstack([pts, np.ones((len(pts), 1))])


def apply_homography(H, pts):
    p = to_homogeneous(pts) @ H.T
    return p[:, :2] / p[:, 2:3]


def normalization_matrix(pts):
    """
    Hartley normalisation: translate the centroid to the origin and scale so the
    mean distance from it is sqrt(2). This makes A well-conditioned.
    """
    c = pts.mean(axis=0)
    d = np.sqrt(np.sum((pts - c) ** 2, axis=1)).mean()
    s = np.sqrt(2.0) / max(d, 1e-12)
    return np.array([[s, 0, -s * c[0]],
                     [0, s, -s * c[1]],
                     [0, 0, 1.0]])


def build_dlt_matrix(src, dst):
    x, y = src[:, 0], src[:, 1]
    u, v = dst[:, 0], dst[:, 1]
    n = len(src)
    z, o = np.zeros(n), np.ones(n)
    rows_u = np.stack([-x, -y, -o, z, z, z, u * x, u * y, u], 1)
    rows_v = np.stack([z, z, z, -x, -y, -o, v * x, v * y, v], 1)
    A = np.empty((2 * n, 9))
    A[0::2] = rows_u
    A[1::2] = rows_v
    return A


def homography_dlt(src, dst):
    """Least-squares homography from >= 4 correspondences (normalised DLT + SVD)."""
    if len(src) < 4:
        raise ValueError("need at least 4 correspondences")
    Ts, Td = normalization_matrix(src), normalization_matrix(dst)
    src_n = apply_homography(Ts, src)
    dst_n = apply_homography(Td, dst)
    A = build_dlt_matrix(src_n, dst_n)
    h, _ = null_vector(A)
    Hn = h.reshape(3, 3)
    H = inv3x3(Td) @ Hn @ Ts          # undo the normalisation
    return H / H[2, 2]


def _minimal_homographies(src4, dst4):
    """
    Exact homographies from batches of 4 matches. Fixing h9 = 1 turns the
    8 equations into a square 8x8 system M h' = b, solved by Gauss-Jordan
    elimination for all samples at once.
    src4, dst4 : (K, 4, 2)  ->  H : (K, 3, 3), ok : (K,)
    """
    K = src4.shape[0]
    x, y = src4[..., 0], src4[..., 1]
    u, v = dst4[..., 0], dst4[..., 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    ru = np.stack([x, y, o, z, z, z, -u * x, -u * y], -1)   # = u
    rv = np.stack([z, z, z, x, y, o, -v * x, -v * y], -1)   # = v
    M = np.empty((K, 8, 8))
    M[:, 0::2] = ru
    M[:, 1::2] = rv
    b = np.empty((K, 8))
    b[:, 0::2] = u
    b[:, 1::2] = v
    sol, singular = solve_batched(M, b)
    H = np.concatenate([sol, np.ones((K, 1))], 1).reshape(K, 3, 3)
    ok = ~singular & np.all(np.isfinite(H), axis=(1, 2))
    return H, ok


def reprojection_error(H, src, dst):
    return np.sqrt(np.sum((apply_homography(H, src) - dst) ** 2, axis=1))


def ransac_homography(src, dst, thresh=3.0, max_iters=5000, confidence=0.999,
                      batch=500, seed=0):
    """
    RANSAC: repeatedly fit H to 4 random matches, count how many matches agree
    (reprojection error < thresh px), keep the best consensus set, then refit
    with least squares (SVD) on all its inliers.

    The required number of iterations N satisfies 1 - (1 - w^4)^N = confidence,
    where w is the current best inlier ratio, so N shrinks as better models appear.
    """
    n = len(src)
    if n < 4:
        raise ValueError("RANSAC needs at least 4 matches")
    rng = np.random.default_rng(seed)

    # work in normalised coordinates for the minimal solves (better conditioning)
    Ts, Td = normalization_matrix(src), normalization_matrix(dst)
    src_n, dst_n = apply_homography(Ts, src), apply_homography(Td, dst)
    Td_inv = inv3x3(Td)
    src_h = to_homogeneous(src)

    best_inliers = np.zeros(n, dtype=bool)
    needed, done = max_iters, 0
    while done < min(needed, max_iters):
        k = min(batch, max_iters - done)
        idx = np.array([rng.choice(n, 4, replace=False) for _ in range(k)])
        Hn, ok = _minimal_homographies(src_n[idx], dst_n[idx])
        H = np.einsum("ij,kjl,lm->kim", Td_inv, Hn, Ts)      # back to pixels
        proj = np.einsum("kij,nj->kni", H, src_h)
        w = proj[..., 2]
        ok &= np.all(np.abs(w) > 1e-9, axis=1)
        proj = proj[..., :2] / np.where(np.abs(w) > 1e-12, w, 1e-12)[..., None]
        err = np.sqrt(np.sum((proj - dst[None]) ** 2, axis=2))
        inl = (err < thresh) & ok[:, None]
        counts = inl.sum(axis=1)
        j = int(np.argmax(counts))
        if counts[j] > best_inliers.sum():
            best_inliers = inl[j]
            wr = counts[j] / n
            denom = np.log(max(1e-12, 1.0 - wr ** 4))
            needed = int(np.ceil(np.log(1 - confidence) / denom)) if denom < 0 else 0
        done += k

    if best_inliers.sum() < 4:
        raise RuntimeError("RANSAC failed: fewer than 4 inliers")

    # least-squares refinement on the consensus set (iterate twice so the set can grow)
    H = homography_dlt(src[best_inliers], dst[best_inliers])
    for _ in range(2):
        inliers = reprojection_error(H, src, dst) < thresh
        if inliers.sum() < 4:
            break
        H = homography_dlt(src[inliers], dst[inliers])
    inliers = reprojection_error(H, src, dst) < thresh
    return H, inliers, done
