#!/usr/bin/env python3
"""
Self-checking demo: build a synthetic "scene", photograph it three times with
known homographies (different viewpoints + exposure), stitch the photos, and
compare the recovered homographies with the ground truth.

    python demo_synthetic.py            # writes into demo_out/
"""
import os

import numpy as np
import pandas as pd

from stitching import save_image, stitch
from stitching.filters import bilinear_sample, gaussian_blur
from stitching.homography import apply_homography
from stitching.io import draw_matches
from stitching.linalg import inv3x3

OUT = "demo_out"
rng = np.random.default_rng(7)


def make_scene(h=520, w=1300):
    # smooth colourful background
    img = np.stack([gaussian_blur(rng.random((h, w)), 25) for _ in range(3)], -1)
    img = (img - img.min()) / (img.max() - img.min()) * 0.5 + 0.25
    Y, X = np.mgrid[:h, :w]
    # lots of shapes -> lots of corners for Harris
    for _ in range(450):
        color = rng.random(3)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        if rng.random() < 0.6:
            rw, rh = rng.uniform(6, 45, 2)
            m = (np.abs(X - cx) < rw) & (np.abs(Y - cy) < rh)
        else:
            r = rng.uniform(5, 30)
            m = (X - cx) ** 2 + (Y - cy) ** 2 < r * r
        img[m] = color
    img += rng.normal(scale=0.01, size=img.shape)
    return np.clip(img, 0, 1)


def camera(tx, angle_deg, persp, scale=1.0):
    """Homography G mapping VIEW pixel coords -> SCENE coords."""
    a = np.deg2rad(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    S = np.diag([scale, scale, 1.0])
    P = np.array([[1, 0, 0], [0, 1, 0], [persp, 0, 1]])
    T = np.array([[1, 0, tx], [0, 1, 40], [0, 0, 1.0]])
    return T @ R @ S @ P


def photograph(scene, G, h=440, w=560, gain=1.0):
    Y, X = np.mgrid[:h, :w].astype(float)
    p = np.stack([X.ravel(), Y.ravel()], 1)
    q = apply_homography(G, p)
    vals, _ = bilinear_sample(scene, q[:, 0].reshape(h, w), q[:, 1].reshape(h, w))
    return np.clip(vals * gain, 0, 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    scene = make_scene()
    cams = [camera(30, -2.0, 1.5e-4), camera(370, 0.0, 0.0), camera(700, 2.5, -1.5e-4, 1.03)]
    gains = [0.85, 1.0, 1.15]          # exposure differences -> visible seams without blending
    photos = [photograph(scene, G, gain=g) for G, g in zip(cams, gains)]
    save_image(f"{OUT}/scene.png", scene)
    for i, p in enumerate(photos):
        save_image(f"{OUT}/view_{i}.png", p)

    results = {}
    for mode in ["none", "feather", "laplacian"]:
        pano, stats, det = stitch(photos, blend=mode, verbose=(mode == "none"))
        save_image(f"{OUT}/panorama_{mode}.png", pano)
        results[mode] = det
    stats.to_csv(f"{OUT}/pair_stats.csv", index=False)
    print(stats.to_string(index=False))

    # ground truth: H_{i+1 -> i} = G_i^{-1} G_{i+1}
    rows = []
    corners = np.array([[0, 0], [559, 0], [559, 439], [0, 439]], float)
    for i, H_est in enumerate(results["laplacian"]["pair_homographies"]):
        H_true = inv3x3(cams[i]) @ cams[i + 1]
        H_true /= H_true[2, 2]
        err = np.sqrt(np.sum((apply_homography(H_est, corners) - apply_homography(H_true, corners)) ** 2, 1))
        rows.append(dict(pair=f"{i + 1}->{i}", mean_corner_err_px=err.mean(), max_corner_err_px=err.max()))
    gt = pd.DataFrame(rows)
    gt.to_csv(f"{OUT}/ground_truth_check.csv", index=False)
    print("\nRecovered vs. true homography (image-corner displacement):")
    print(gt.to_string(index=False))

    src, dst, inl = results["laplacian"]["matches"][0]
    save_image(f"{OUT}/matches_0_1.png", draw_matches(photos[0], photos[1], dst, src, inl))
    print(f"\nimages written to {OUT}/")


if __name__ == "__main__":
    main()
