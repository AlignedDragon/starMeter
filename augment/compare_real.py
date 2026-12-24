"""Compare composites with real training images: statistics and a contact sheet.

Both are read on the same bar-free 3800 px square.
"""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from compose import SIZE, fill_poly

LOW = 4


def load(coco_path, folder, n, seed=0):
    coco = json.loads(coco_path.read_text())
    polys = defaultdict(list)
    for a in coco["annotations"]:
        polys[a["image_id"]].append(a["segmentation"])
    images = [im for im in coco["images"] if polys[im["id"]]]
    pick = np.random.default_rng(seed).permutation(len(images))[:n]
    return [(folder / images[i]["file_name"], polys[images[i]["id"]]) for i in pick]


def measure(item):
    cv2.setNumThreads(1)
    path, stars = item
    full = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)[:SIZE, :SIZE]
    grey = cv2.resize(full, None, fx=1 / LOW, fy=1 / LOW, interpolation=cv2.INTER_AREA).astype(np.float32)
    masks = np.array([m for m in (fill_poly(s, SIZE // LOW, 1 / LOW) > 0 for s in stars) if m.sum() > 16])
    if not len(masks):
        return None
    count = masks.sum(0)
    empty = cv2.dilate((count > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) == 0
    level = np.median(grey[empty])
    centres = np.array([np.argwhere(m).mean(0) for m in masks]) * LOW
    gaps = np.linalg.norm(centres[:, None] - centres[None], axis=-1) + np.eye(len(masks)) * 1e9
    box = [max(np.ptp(np.argwhere(m), 0)) * LOW for m in masks]
    patch = full[empty.repeat(LOW, 0).repeat(LOW, 1)[:SIZE, :SIZE]].astype(np.float32)
    smooth = cv2.GaussianBlur(grey, (0, 0), 25)
    return dict(stars=[len(masks)], overlap=[(m & (count > 1)).sum() / m.sum() for m in masks],
                cover=[(count > 0).mean()], size=box, spacing=gaps.min(1) if len(masks) > 1 else [],
                background=[level], unevenness=[np.ptp(np.percentile(smooth[empty], [2, 98]))],
                pixel_spread=[patch.std()], star_brightness=[np.median(grey[m]) / level for m in masks],
                crossing_brightness=[np.median(grey[count > 1]) / level] if (count > 1).sum() > 50 else [])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real", type=Path, required=True, help="sharpened train json")
    p.add_argument("--real-images", type=Path, required=True)
    p.add_argument("--fake", type=Path, required=True, help="output folder of compose.py")
    p.add_argument("--n", type=int, default=366)
    p.add_argument("--save", required=True, help="contact sheet: real rows, then composite rows")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    sets = dict(real=load(args.real, args.real_images, args.n), fake=load(args.fake / "train.json", args.fake / "images", args.n))
    stats = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for name, items in sets.items():
            rows = [r for r in pool.map(measure, items) if r]
            stats[name] = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    print(f"{'':20s}{'real 10/50/90%':>28s}{'composite 10/50/90%':>28s}")
    for k in stats["real"]:
        q = ["  ".join(f"{v:7.2f}" for v in np.percentile(stats[s][k], [10, 50, 90])) for s in sets]
        print(f"{k:20s}{q[0]:>28s}{q[1]:>28s}")
    tiles = {}
    for name, items in sets.items():
        tiles[name] = []
        for path, _ in items[:16]:
            t = cv2.resize(cv2.imread(str(path), 0)[:SIZE, :SIZE], (360, 360), interpolation=cv2.INTER_AREA)
            cv2.putText(t, f"{name} {path.stem}", (6, 18), 0, 0.5, 0, 2)
            tiles[name].append(t)
    rows = [np.hstack(tiles[s][i:i + 8]) for s in sets for i in (0, 8)]
    cv2.imwrite(args.save, np.vstack(rows))


if __name__ == "__main__":
    main()
