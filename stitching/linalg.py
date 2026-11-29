"""
Hand-written linear algebra used by the stitcher.

Nothing in here calls numpy.linalg (or scipy, OpenCV, ...). NumPy is only used
as an array container and for elementwise arithmetic / matrix products.

Contents
--------
eig2x2_sym      closed-form eigenvalues of a symmetric 2x2 matrix  (Harris)
inv3x3          inverse of a 3x3 matrix via the adjugate            (warping)
solve_batched   Gauss-Jordan elimination w/ partial pivoting,
                vectorised over many small systems                  (RANSAC)
svd_jacobi      one-sided Jacobi (Hestenes) SVD                     (DLT)
null_vector     right singular vector of the smallest singular value
"""
import numpy as np


# --------------------------------------------------------------------------- #
# 2x2 symmetric eigenvalues
# --------------------------------------------------------------------------- #
def eig2x2_sym(a, b, c):
    """
    Eigenvalues of M = [[a, b], [b, c]], computed elementwise so a, b, c may be
    whole images (one structure tensor per pixel).

    Characteristic polynomial: l^2 - (a + c) l + (ac - b^2) = 0
      => l = (a + c)/2  +/-  sqrt( ((a - c)/2)^2 + b^2 )
    The form under the square root is always >= 0, as it must be for a
    symmetric matrix (real eigenvalues).

    Returns (lam_min, lam_max).
    """
    half_trace = 0.5 * (a + c)
    disc = np.sqrt(0.25 * (a - c) ** 2 + b ** 2)
    return half_trace - disc, half_trace + disc


# --------------------------------------------------------------------------- #
# 3x3 inverse
# --------------------------------------------------------------------------- #
def det3x3(M):
    a, b, c = M[0]
    d, e, f = M[1]
    g, h, i = M[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def inv3x3(M):
    """A^{-1} = adj(A) / det(A), where adj(A) is the transposed cofactor matrix."""
    M = np.asarray(M, dtype=float)
    a, b, c = M[0]
    d, e, f = M[1]
    g, h, i = M[2]
    # cofactors C_ij
    C00 = e * i - f * h
    C01 = -(d * i - f * g)
    C02 = d * h - e * g
    C10 = -(b * i - c * h)
    C11 = a * i - c * g
    C12 = -(a * h - b * g)
    C20 = b * f - c * e
    C21 = -(a * f - c * d)
    C22 = a * e - b * d
    det = a * C00 + b * C01 + c * C02
    if abs(det) < 1e-15:
        raise ValueError("matrix is (numerically) singular")
    adj = np.array([[C00, C10, C20],
                    [C01, C11, C21],
                    [C02, C12, C22]])
    return adj / det


# --------------------------------------------------------------------------- #
# Batched Gauss-Jordan elimination
# --------------------------------------------------------------------------- #
def solve_batched(A, b, eps=1e-12):
    """
    Solve K independent n x n systems A[k] x[k] = b[k] by Gauss-Jordan
    elimination with partial pivoting (row reduce [A | b] to RREF).

    A : (K, n, n)   b : (K, n)
    Returns x : (K, n) and a boolean mask `singular` : (K,)
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    K, n, _ = A.shape
    M = np.concatenate([A, b[:, :, None]], axis=2)     # augmented matrix
    rows = np.arange(K)
    singular = np.zeros(K, dtype=bool)

    for col in range(n):
        # partial pivoting: largest |entry| in this column at/below the diagonal
        piv = col + np.argmax(np.abs(M[:, col:, col]), axis=1)
        tmp = M[rows, col].copy()
        M[rows, col] = M[rows, piv]
        M[rows, piv] = tmp

        pivot = M[:, col, col]
        bad = np.abs(pivot) < eps
        singular |= bad
        pivot = np.where(bad, 1.0, pivot)

        M[:, col] /= pivot[:, None]                     # scale pivot row to 1
        factors = M[:, :, col].copy()
        factors[:, col] = 0.0
        M -= factors[:, :, None] * M[:, col][:, None, :]  # eliminate column

    return M[:, :, n], singular


# --------------------------------------------------------------------------- #
# SVD by one-sided Jacobi rotations
# --------------------------------------------------------------------------- #
def svd_jacobi(A, tol=1e-12, max_sweeps=60):
    """
    Thin SVD  A = U diag(s) V^T  using the one-sided Jacobi (Hestenes) method.

    Idea: repeatedly apply plane rotations J to the *columns* of A, i.e.
    A <- A J, chosen so that columns p and q become orthogonal. Accumulate the
    same rotations in V. When every pair of columns is orthogonal,
    A V = U diag(s): the column norms are the singular values.

    This works on A directly (it never forms A^T A, which would square the
    condition number).

    Returns U (m x n), s (n,) sorted descending, V (n x n).
    """
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    if m < n:                       # pad with zero rows: same V and s
        A = np.vstack([A, np.zeros((n - m, n))])
    W = A.copy()
    V = np.eye(n)

    for _ in range(max_sweeps):
        rotated = False
        for p in range(n - 1):
            for q in range(p + 1, n):
                wp, wq = W[:, p], W[:, q]
                alpha = wp @ wp
                beta = wq @ wq
                gamma = wp @ wq
                if abs(gamma) <= tol * np.sqrt(alpha * beta) or abs(gamma) < 1e-200:
                    continue
                rotated = True
                # choose the rotation angle that zeroes the (p, q) entry of W^T W
                zeta = (beta - alpha) / (2.0 * gamma)
                if abs(zeta) > 1e100:          # avoid overflow in zeta^2
                    t = 0.5 / zeta
                else:
                    t = (1.0 if zeta >= 0 else -1.0) / (abs(zeta) + np.sqrt(1.0 + zeta * zeta))
                c = 1.0 / np.sqrt(1.0 + t * t)
                s = c * t
                Wp = wp.copy()
                W[:, p] = c * Wp - s * wq
                W[:, q] = s * Wp + c * wq
                Vp = V[:, p].copy()
                V[:, p] = c * Vp - s * V[:, q]
                V[:, q] = s * Vp + c * V[:, q]
        if not rotated:
            break

    sing = np.sqrt(np.sum(W * W, axis=0))
    order = np.argsort(-sing)
    sing = sing[order]
    V = V[:, order]
    W = W[:, order]
    U = np.zeros_like(W)
    nz = sing > 1e-300
    U[:, nz] = W[:, nz] / sing[nz]
    return U[:m], sing, V


def null_vector(A):
    """
    Least-squares solution of A h = 0 subject to ||h|| = 1:
    the right singular vector belonging to the smallest singular value.
    Also returns the singular values (useful for diagnostics).
    """
    _, s, V = svd_jacobi(A)
    return V[:, -1], s
