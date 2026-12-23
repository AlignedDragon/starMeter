"""Step 4 checks: did the editor keep the layout, the crossings and the grain?

  iou / edge   dark area vs the known star masks; edge = only within 8 px of an edge
  lost, extra  largest vanished / invented dark piece, px
  crossing     darkness of crossings relative to the composite (1 = kept)
  grain        background std, and correlation between pixels 4 px apart
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def blur(img, s):
    return cv2.GaussianBlur(img.astype(np.float32), (0, 0), s)


def biggest(mask):
    """Largest connected piece after removing slivers along edges."""
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    stats = cv2.connectedComponentsWithStats(mask)[2]
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if len(stats) > 1 else 0


def grain(grey, empty):
    residual = grey - blur(grey, 12)
    both = empty[:, 4:] & empty[:, :-4]
    a, b = residual[:, 4:][both], residual[:, :-4][both]
    return float(residual[empty].std()), float(np.corrcoef(a, b)[0, 1])


def check(out, ref, masks):
    out, ref, stars = out.astype(np.float32), ref.astype(np.float32), masks.any(0)
    empty = cv2.dilate(stars.astype(np.uint8), np.ones((41, 41))) == 0
    level, ref_level = np.median(out[empty]), np.median(ref[empty])
    # Same local threshold rule for both images: halfway between background and nearby star.
    weight = np.maximum(blur(stars, 20), 1e-3)
    dark, ref_dark = [blur(img, 3) < (lv + np.where(weight > 0.02, blur(img * stars, 20) / weight, np.median(img[stars]))) / 2
                      for img, lv in ((out, level), (ref, ref_level))]
    band = cv2.dilate(stars.astype(np.uint8), np.ones((17, 17))) != cv2.erode(stars.astype(np.uint8), np.ones((17, 17)))
    iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))
    crossing = masks.sum(0) > 1
    depth = lambda img, lv: 1 - img[crossing].mean() / lv
    std, corr = grain(out, empty)
    return dict(iou=iou(dark, ref_dark), edge=iou(dark & band, ref_dark & band),
                lost=biggest(ref_dark & ~dark), extra=biggest(dark & ~ref_dark),
                crossing=float(depth(out, level) / depth(ref, ref_level)) if crossing.sum() > 50 else None,
                level=float(level - ref_level), grain_std=std, grain_corr=corr)


def check_file(path, composites):
    cv2.setNumThreads(1)
    i = path.stem.split("_")[0]
    ref = cv2.imread(str(composites / f"{i}.png"), 0)
    return check(cv2.imread(str(path), 0), ref, np.load(composites / f"{i}.npz")["masks"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--composites", type=Path, required=True)
    p.add_argument("--outputs", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    paths = [*sorted(args.composites.glob("[0-9]*.png")), *sorted(args.outputs.glob("[0-9]*_s*.png"))]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = dict(zip((q.stem for q in paths), pool.map(check_file, paths, [args.composites] * len(paths))))
    for name, r in rows.items():
        print(f"{name:16s}", " ".join(f"{k} {'-' if v is None else round(v, 3)}" for k, v in r.items()))
    (args.outputs / "checks.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
