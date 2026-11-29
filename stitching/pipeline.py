"""
End-to-end pipeline:

  images -> grayscale -> Harris corners -> descriptors -> matches
         -> RANSAC + SVD homographies (pairwise, chained to a reference image)
         -> inverse warp onto one canvas -> feather or Laplacian blending
"""
import time

import numpy as np
import pandas as pd

from .blend import feather_blend, laplacian_blend
from .features import describe, detect_corners
from .filters import resize, to_gray
from .homography import ransac_homography, reprojection_error
from .linalg import inv3x3
from .matching import match_descriptors
from .warp import canvas_bounds, warp_image


def find_features(img, n_corners=1500):
    gray = to_gray(img)
    pts = detect_corners(gray, n_corners=n_corners)
    desc, pts = describe(gray, pts)
    return pts, desc


def pairwise_homography(feat_a, feat_b, ratio=0.8, thresh=3.0, seed=0):
    """Homography mapping image B coordinates -> image A coordinates."""
    (pa, da), (pb, db) = feat_a, feat_b
    m = match_descriptors(db, da, ratio=ratio)
    if len(m) < 8:
        raise RuntimeError(f"only {len(m)} matches; images may not overlap")
    src, dst = pb[m[:, 0]], pa[m[:, 1]]
    H, inliers, iters = ransac_homography(src, dst, thresh=thresh, seed=seed)
    info = dict(corners_a=len(pa), corners_b=len(pb), matches=len(m),
                inliers=int(inliers.sum()), inlier_ratio=inliers.mean(),
                ransac_iters=iters,
                rms_reproj_px=float(np.sqrt(np.mean(reprojection_error(H, src[inliers], dst[inliers]) ** 2))))
    return H, info, (src, dst, inliers)


def stitch(images, blend="laplacian", reference=None, n_corners=1500,
           ratio=0.8, ransac_thresh=3.0, max_canvas_pixels=40e6,
           feature_scale=1.0, levels=6, verbose=True):
    """
    images : list of float RGB arrays in [0, 1], ordered left-to-right
             (consecutive images must overlap).
    Returns (panorama, stats DataFrame, details dict).
    """
    log = print if verbose else (lambda *a, **k: None)
    n = len(images)
    if n < 2:
        raise ValueError("need at least two images")
    ref = n // 2 if reference is None else reference
    t0 = time.time()

    # 1) features (optionally on a downscaled copy for speed)
    feats = []
    for i, img in enumerate(images):
        small = resize(img, feature_scale) if feature_scale != 1.0 else img
        pts, desc = find_features(small, n_corners)
        feats.append((pts / feature_scale, desc))
        log(f"[features] image {i}: {len(pts)} corners")

    # 2) pairwise homographies H_{i+1 -> i}
    rows, pair_H, match_data = [], [], []
    for i in range(n - 1):
        H, info, md = pairwise_homography(feats[i], feats[i + 1], ratio, ransac_thresh)
        pair_H.append(H)
        match_data.append(md)
        rows.append(dict(pair=f"{i + 1}->{i}", **info))
        log(f"[match] {i + 1}->{i}: {info['matches']} matches, {info['inliers']} inliers, "
            f"rms {info['rms_reproj_px']:.2f}px")

    # 3) chain everything into the reference frame
    to_ref = [None] * n
    to_ref[ref] = np.eye(3)
    for i in range(ref - 1, -1, -1):            # left of ref: invert H_{i+1->i}
        to_ref[i] = to_ref[i + 1] @ inv3x3(pair_H[i])
    for i in range(ref + 1, n):                 # right of ref
        to_ref[i] = to_ref[i - 1] @ pair_H[i - 1]
    to_ref = [H / H[2, 2] for H in to_ref]

    # 4) canvas + warping
    xmin, ymin, xmax, ymax = canvas_bounds([im.shape for im in images], to_ref)
    Hc, Wc = ymax - ymin + 1, xmax - xmin + 1
    if Hc * Wc > max_canvas_pixels:
        raise RuntimeError(f"canvas {Wc}x{Hc} too large; a homography is probably wrong")
    log(f"[warp] canvas {Wc} x {Hc}")
    warped, weights, valids = [], [], []
    for img, H in zip(images, to_ref):
        w_img, w_wt, w_ok = warp_image(img, H, (Hc, Wc), (xmin, ymin))
        warped.append(w_img)
        weights.append(w_wt)
        valids.append(w_ok)

    # 5) blending
    if blend == "laplacian":
        pano, mask = laplacian_blend(warped, weights, valids, levels=levels)
    elif blend == "feather":
        pano, mask = feather_blend(warped, weights, valids)
    elif blend == "none":            # last image wins: shows raw seams
        pano = np.zeros_like(warped[0])
        for img, v in zip(warped, valids):
            pano[v] = img[v]
        mask = np.any(valids, axis=0)
    else:
        raise ValueError(blend)
    log(f"[done] {time.time() - t0:.1f}s")

    stats = pd.DataFrame(rows)
    details = dict(features=feats, pair_homographies=pair_H, to_reference=to_ref,
                   matches=match_data, offset=(xmin, ymin), mask=mask)
    return np.clip(pano, 0, 1), stats, details
