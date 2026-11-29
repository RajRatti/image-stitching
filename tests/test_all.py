"""
Sanity tests. numpy.linalg appears ONLY here, as an independent answer key
to check the hand-written routines against.  Run:  python tests/test_all.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from stitching.linalg import eig2x2_sym, inv3x3, solve_batched, svd_jacobi, null_vector  # noqa: E402
from stitching.homography import (apply_homography, homography_dlt,  # noqa: E402
                                  ransac_homography)

rng = np.random.default_rng(42)


def test_eig2x2():
    for _ in range(200):
        a, b, c = rng.normal(size=3)
        lo, hi = eig2x2_sym(a, b, c)
        ref = np.linalg.eigvalsh([[a, b], [b, c]])
        assert np.allclose([lo, hi], ref)


def test_inv3x3():
    for _ in range(200):
        M = rng.normal(size=(3, 3))
        assert np.allclose(inv3x3(M) @ M, np.eye(3), atol=1e-8)


def test_solve_batched():
    A = rng.normal(size=(100, 8, 8))
    x = rng.normal(size=(100, 8))
    b = np.einsum("kij,kj->ki", A, x)
    sol, singular = solve_batched(A, b)
    assert not singular.any()
    assert np.allclose(sol, x, atol=1e-7)


def test_svd():
    for shape in [(8, 9), (20, 9), (50, 9), (6, 6)]:
        A = rng.normal(size=shape)
        U, s, V = svd_jacobi(A)
        s_ref = np.linalg.svd(A, compute_uv=False)
        assert np.allclose(s[:len(s_ref)], s_ref, atol=1e-9)
        assert np.allclose(V.T @ V, np.eye(V.shape[0]), atol=1e-9)
        assert np.allclose((U * s[:U.shape[1]]) @ V.T, A, atol=1e-9)
        h, _ = null_vector(A)
        h_ref = np.linalg.svd(A)[2][-1]
        if shape[0] >= shape[1]:
            assert np.isclose(abs(h @ h_ref), 1.0, atol=1e-6)


def random_homography():
    H = np.eye(3) + rng.normal(scale=[[0.1, 0.1, 30], [0.1, 0.1, 30], [1e-4, 1e-4, 0]], size=(3, 3))
    return H / H[2, 2]


def test_dlt_exact_and_noisy():
    H = random_homography()
    src = rng.uniform(0, 500, size=(60, 2))
    dst = apply_homography(H, src)
    Hest = homography_dlt(src, dst)
    assert np.allclose(Hest, H, atol=1e-6)
    noisy = dst + rng.normal(scale=0.5, size=dst.shape)
    err = np.abs(apply_homography(homography_dlt(src, noisy), src) - dst).mean()
    assert err < 0.5


def test_ransac_with_outliers():
    H = random_homography()
    src = rng.uniform(0, 500, size=(300, 2))
    dst = apply_homography(H, src) + rng.normal(scale=0.5, size=(300, 2))
    out = rng.random(300) < 0.5                       # 50% outliers
    dst[out] = rng.uniform(0, 500, size=(out.sum(), 2))
    Hest, inliers, _ = ransac_homography(src, dst, thresh=3.0)
    assert (inliers & out).sum() < 5                  # rejected nearly all outliers
    assert inliers[~out].mean() > 0.95
    corners = np.array([[0, 0], [500, 0], [500, 500], [0, 500]], float)
    assert np.abs(apply_homography(Hest, corners) - apply_homography(H, corners)).max() < 2.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
