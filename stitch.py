#!/usr/bin/env python3
"""
Stitch overlapping photos into a panorama.

    python stitch.py left.jpg middle.jpg right.jpg -o pano.jpg
    python stitch.py imgs/*.jpg -o pano.jpg --blend feather --max-side 800 --debug out/

Images must be given in left-to-right order and neighbours must overlap (~30%+).
"""
import argparse
import os

from stitching import load_image, save_image, stitch
from stitching.io import draw_corners, draw_matches


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("-o", "--output", default="panorama.jpg")
    ap.add_argument("--blend", choices=["laplacian", "feather", "none"], default="laplacian")
    ap.add_argument("--max-side", type=int, default=900,
                    help="downscale inputs so the longest side is at most this (speed)")
    ap.add_argument("--corners", type=int, default=1500)
    ap.add_argument("--ratio", type=float, default=0.8, help="Lowe ratio-test threshold")
    ap.add_argument("--ransac-thresh", type=float, default=3.0, help="inlier threshold in px")
    ap.add_argument("--levels", type=int, default=6, help="Laplacian pyramid levels")
    ap.add_argument("--debug", metavar="DIR", help="save corners, matches and stats here")
    args = ap.parse_args()

    images = [load_image(p, args.max_side) for p in args.images]
    pano, stats, details = stitch(images, blend=args.blend, n_corners=args.corners,
                                  ratio=args.ratio, ransac_thresh=args.ransac_thresh,
                                  levels=args.levels)
    save_image(args.output, pano)
    print(stats.to_string(index=False))
    print(f"saved {args.output}")

    if args.debug:
        os.makedirs(args.debug, exist_ok=True)
        stats.to_csv(os.path.join(args.debug, "pair_stats.csv"), index=False)
        for i, (img, (pts, _)) in enumerate(zip(images, details["features"])):
            save_image(os.path.join(args.debug, f"corners_{i}.jpg"), draw_corners(img, pts))
        for i, (src, dst, inl) in enumerate(details["matches"]):
            vis = draw_matches(images[i], images[i + 1], dst, src, inl)
            save_image(os.path.join(args.debug, f"matches_{i}_{i + 1}.jpg"), vis)
        print(f"debug output in {args.debug}/")


if __name__ == "__main__":
    main()
