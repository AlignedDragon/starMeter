"""Measure nanostar arms: length, width, direction and the angle to the next arm.

The method is in src/branches.py. Each arm is one straight line in its star's color, from the
edge of the core (circle: its largest inscribed disk) to the tip. Lengths are in pixels of the
--size square; the CSV also gives them in nm when the scale bar of the image can be read
(src/scale_bar.py), and the straight distance from the core's centre to each tip, which does
not depend on where the core ends. The column "doubtful" says why a length may be wrong
(cut, bent, short or base; see src/branches.py).

Only the top-left square without the scale bar is measured.

Examples:
    python utils/branch_length.py --all --csv lengths.csv
    python utils/branch_length.py --image 5.jpg --labels
    python utils/branch_length.py --coco data/annotations/predictions_overlap.json --all
"""
from __future__ import annotations

import argparse
import colorsys
import csv as _csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from branches import measure
from scale_bar import read as read_scale


def color_for(idx: int) -> tuple[int, int, int]:
    h = (idx * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.95, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def instance_mask(segmentation: list[list[float]], size: int, sc: float) -> np.ndarray:
    """Rasterize one instance's polygon(s) into a (size, size) uint8 mask."""
    m = np.zeros((size, size), np.uint8)
    for poly in segmentation:
        pts = (np.array(poly, np.float32).reshape(-1, 2) * sc).round().astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    return m


def render(img_path: Path, anns: list[dict], size: int, frac: float, thickness: int,
           min_area: int, dim: float, min_branch: float, labels: bool):
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    side = min(int(H * (1 - frac)), W)
    sc = size / side
    nm = read_scale(np.array(img.convert("L")))["nm_per_px"]      # of the original image, or None
    nm = nm / sc if nm else None                                   # of the --size square
    base = np.array(img.crop((0, 0, side, side)).resize((size, size), Image.BILINEAR))
    if dim < 1.0:
        base = (base * dim).astype(np.uint8)

    rows = []
    for i, ann in enumerate(anns):
        m = instance_mask(ann.get("segmentation", []), size, sc)
        if int(m.sum()) < max(min_area, 1):
            continue
        col = color_for(i)
        star = measure(m)
        if star is None:
            continue
        x, y = star["center"]
        cv2.circle(base, (round(x), round(y)), round(star["radius"]), col, 1, cv2.LINE_AA)
        for arm in star["arms"]:
            if arm["length"] < min_branch:
                continue
            cv2.line(base, *(tuple(round(v) for v in arm[k]) for k in ("base", "tip")), col, thickness)
            rows.append((i, *(round(arm[k], 1) for k in ("length", "width", "angle", "gap")),
                         round(star["radius"], 1), int(arm["flag"] == "cut"), round(arm["reach"], 1),
                         *((round(nm, 4), round(arm["length"] * nm, 1)) if nm else ("", "")), arm["flag"]))
            if labels:
                cv2.putText(base, str(round(arm["length"])), tuple(round(v) for v in arm["tip"]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return Image.fromarray(base), rows


def process(im: dict, anns: list[dict], args: argparse.Namespace) -> list[tuple]:
    out, rows = render(args.images_dir / im["file_name"], anns, args.size, args.frac, args.thickness,
                       args.min_area, args.dim, args.min_branch, args.labels)
    out.save(args.out / im["file_name"], quality=88)
    return [(im["file_name"], *row) for row in rows]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coco", type=Path, default=REPO / "data/annotations/train.json")
    p.add_argument("--images-dir", type=Path, default=REPO / "data/images")
    p.add_argument("--out", type=Path, default=REPO / "data/branch_length")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--frac", type=float, default=0.10)
    p.add_argument("--thickness", type=int, default=2)
    p.add_argument("--min-area", type=int, default=16)
    p.add_argument("--dim", type=float, default=0.85)
    p.add_argument("--min-branch", type=float, default=0, help="also drop arms shorter than this (px)")
    p.add_argument("--labels", action="store_true", help="print each branch length")
    p.add_argument("--csv", type=Path, help="also write per-branch lengths to this CSV")
    p.add_argument("--num", type=int, default=8)
    p.add_argument("--image", type=str)
    p.add_argument("--all", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    coco = json.loads(args.coco.read_text())
    by_img: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)

    images = [im for im in coco["images"] if im["id"] in by_img]
    if args.image:
        images = [im for im in coco["images"] if im["file_name"] == args.image]
    elif not args.all:
        images = images[: args.num]

    args.out.mkdir(parents=True, exist_ok=True)
    images = [im for im in images if (args.images_dir / im["file_name"]).exists()]
    anns = [by_img.get(im["id"], []) for im in images]
    with ProcessPoolExecutor(args.workers) as pool:
        csv_rows = [row for rows in pool.map(process, images, anns, repeat(args)) for row in rows]

    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["file_name", "star_index", "branch_length_px", "branch_width_px", "angle_deg",
                        "angle_to_next_deg", "core_radius_px", "cut_by_border", "centre_to_tip_px", "nm_per_px",
                        "branch_length_nm", "doubtful"])
            w.writerows(csv_rows)
        print(f"wrote {len(csv_rows)} branch measurements -> {args.csv}")
    print(f"wrote {len(images)} branch-length overlays -> {args.out}")


if __name__ == "__main__":
    main()
