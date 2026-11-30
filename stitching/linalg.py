import numpy as np


def eig2x2_sym(a, b, c):
    half_trace = 0.5 * (a + c)
    disc = np.sqrt(0.25 * (a - c) ** 2 + b ** 2)
    return half_trace - disc, half_trace + disc


def det3x3(M):
    a, b, c = M[0]
    d, e, f = M[1]
    g, h, i = M[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def inv3x3(M):
    M = np.asarray(M, dtype=float)
    a, b, c = M[0]
    d, e, f = M[1]
    g, h, i = M[2]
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


def solve_batched(A, b, eps=1e-12):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    K, n, _ = A.shape
    M = np.concatenate([A, b[:, :, None]], axis=2)
    rows = np.arange(K)
    singular = np.zeros(K, dtype=bool)

    for col in range(n):
        piv = col + np.argmax(np.abs(M[:, col:, col]), axis=1)
        tmp = M[rows, col].copy()
        M[rows, col] = M[rows, piv]
        M[rows, piv] = tmp

        pivot = M[:, col, col]
        bad = np.abs(pivot) < eps
        singular |= bad
        pivot = np.where(bad, 1.0, pivot)

        M[:, col] /= pivot[:, None]
        factors = M[:, :, col].copy()
        factors[:, col] = 0.0
        M -= factors[:, :, None] * M[:, col][:, None, :]

    return M[:, :, n], singular


def svd_jacobi(A, tol=1e-12, max_sweeps=60):
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    if m < n:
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
                zeta = (beta - alpha) / (2.0 * gamma)
                if abs(zeta) > 1e100:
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
    _, s, V = svd_jacobi(A)
    return V[:, -1], s
