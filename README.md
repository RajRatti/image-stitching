# Image stitching from scratch (NumPy + pandas)

A complete panorama pipeline in which every linear-algebra step is hand-written.
`numpy.linalg`, SciPy and OpenCV are **not used** in the pipeline. NumPy only stores
arrays and does elementwise arithmetic and matrix products. pandas collects the
statistics, and Pillow only reads and writes image files.

```
images ─► Harris corners ─► patch descriptors ─► ratio-test matching
       ─► RANSAC (Gauss-Jordan on 4-point samples) ─► least-squares H (SVD)
       ─► chain H's to a reference image ─► inverse warp (H⁻¹) ─► Laplacian blend
```

## Quick start

```bash
pip install numpy pandas pillow
python tests/test_all.py          # checks hand-written routines against numpy.linalg
python demo_synthetic.py          # stitches 3 synthetic views, compares H to ground truth
python stitch.py left.jpg mid.jpg right.jpg -o pano.jpg --debug debug/
```

`stitch.py` options: `--blend {laplacian,feather,none}`, `--max-side 900` (downscale
inputs for speed), `--corners`, `--ratio`, `--ransac-thresh`, `--levels`.
`--debug` saves the detected corners, the match pictures (green = inlier,
red = outlier) and `pair_stats.csv`.

**Taking photos that stitch well:** rotate the camera about its own centre (don't walk
sideways), overlap neighbours by about 30–50%, lock the exposure if you can, and pass the
files in left-to-right order.

## Where each MATH 214 idea lives

| Concept | File / function | What happens |
|---|---|---|
| Eigenvalues of a 2×2 symmetric matrix | `linalg.eig2x2_sym`, `features.harris_response` | Closed-form λ = tr/2 ± √(((a−c)/2)² + b²) of the structure tensor at every pixel. Harris R = λ₁λ₂ − k(λ₁+λ₂)². Shi–Tomasi R = λ_min is also available. |
| Homogeneous coordinates | `homography.apply_homography` | (x, y) → (x, y, 1), multiply by H, divide by the third coordinate. |
| Homogeneous system Ah = 0 | `homography.build_dlt_matrix` | Each match gives 2 rows, so A is 2n × 9. |
| Least squares via SVD | `linalg.svd_jacobi`, `linalg.null_vector`, `homography.homography_dlt` | One-sided Jacobi SVD written from scratch. h is the right singular vector with the smallest σ. Hartley normalisation keeps A well-conditioned. |
| Row reduction | `linalg.solve_batched` | Gauss–Jordan elimination with partial pivoting gives the exact H from 4 points (h₉ = 1, 8×8 system). It is vectorised over hundreds of RANSAC samples at once. |
| RANSAC | `homography.ransac_homography` | Random 4-point fits and inlier counting. The iteration count adapts using N = log(1−p)/log(1−w⁴). The best inlier set is then refit by SVD least squares. |
| Matrix inverse | `linalg.inv3x3`, `warp.warp_image` | Adjugate / determinant. Each canvas pixel p samples the source image at H⁻¹p (inverse warping leaves no holes). |
| Composition = matrix product | `pipeline.stitch` | H_{i→ref} = H_{i+1→ref} · H_{i→i+1}. Going the other way uses the inverse. |
| Laplacian (multi-band) blending | `blend.laplacian_blend` | Self-written Gaussian/Laplacian pyramids. Low frequencies are blended over a wide band and high frequencies over a narrow one, which hides exposure seams. |

## Layout

```
stitching/
  linalg.py      eig2x2, inv3x3, Gauss-Jordan, Jacobi SVD
  filters.py     convolution, Gaussian blur, Sobel, max filter, bilinear sampling
  features.py    Harris response, NMS + adaptive NMS, MOPS-style descriptors
  matching.py    nearest neighbour + Lowe ratio test + mutual check
  homography.py  normalised DLT, minimal 4-point solver, RANSAC
  warp.py        canvas bounds, inverse warping, feather weights
  blend.py       feather blend, Laplacian pyramid blend, push-pull hole filling
  pipeline.py    stitch(): glues everything together, returns pandas stats
  io.py          Pillow load/save + debug drawing
stitch.py        command-line interface
demo_synthetic.py  ground-truth experiment
tests/test_all.py  numpy.linalg used ONLY here, as an answer key
```

## Known limitations (possible extensions)

- Descriptors are not rotation- or scale-invariant. That is fine for handheld panoramas,
  but not for photos taken with very different zoom or rotation. An extension is to
  orient each patch along its dominant gradient.
- Images must be given in order. Automatic ordering would match every pair and keep the
  pairs with the most inliers.
- Chaining homographies accumulates error over long sequences, and a planar projection
  stretches very wide (>120°) panoramas. Extensions are cylindrical warping and
  bundle adjustment.
- Pure Python loops in the Jacobi SVD are slow for big matrices, but here A is only 9 columns wide.
