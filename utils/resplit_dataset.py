"""Derive a reproducible train/valid COCO split from the master VIA annotations.

The repo keeps annotations in a single editable VIA3 project
(``data/all_annotations_via.json``) and treats the COCO jsons as *derived*
products. This script reads
that master project (every annotated image, one polygon per instance) and emits:

    data/annotations/train.json   -- COCO, training split (with annotations)
    data/annotations/valid.json   -- COCO, validation split (with annotations)

The split is a seeded shuffle over all images, so it is deterministic and
re-runnable: same master + same seed/fraction => byte-identical splits.

Any other VIA3 project, such as one corrected in annotator/, can be given with --via.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
ANN_DIR = DATA_DIR / "annotations"
IMAGES_DIR = DATA_DIR / "images"
MASTER_VIA = DATA_DIR / "all_annotations_via.json"
CATEGORY = {"id": 1, "name": "nanostar", "supercategory": "particle"}


def _img_num(fname: str) -> int:
    return int(fname.split(".")[0])


def via_xy_to_polygons(xy: list[float]) -> list[list[float]]:
    """Return a list of flat [x1,y1,x2,y2,...] polygons for a VIA region."""
    if not xy:
        return []
    shape = int(xy[0])
    coords = xy[1:]
    if shape in (7, 4):  # polygon, polyline
        if len(coords) < 6:
            return []
        return [[float(c) for c in coords]]
    if shape == 2 and len(coords) >= 4:  # rect: x,y,w,h
        x, y, w, h = coords[:4]
        return [[x, y, x + w, y, x + w, y + h, x, y + h]]
    if shape == 5 and len(coords) >= 3:  # circle: cx,cy,r
        cx, cy, r = coords[:3]
        n = 32
        return [[
            v
            for i in range(n)
            for v in (cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n))
        ]]
    if shape == 3 and len(coords) >= 4:  # ellipse: cx,cy,rx,ry
        cx, cy, rx, ry = coords[:4]
        n = 32
        return [[
            v
            for i in range(n)
            for v in (cx + rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n))
        ]]
    return []


def polygon_bbox_area(poly: list[float]) -> tuple[list[float], float]:
    xs = poly[0::2]
    ys = poly[1::2]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    bbox = [x0, y0, x1 - x0, y1 - y0]
    # Shoelace
    area = 0.0
    for i in range(len(xs)):
        j = (i + 1) % len(xs)
        area += xs[i] * ys[j] - xs[j] * ys[i]
    return bbox, abs(area) / 2.0


def via_polygons_by_fname(via_path: Path) -> dict[str, list[list[float]]]:
    """fname -> list of flat [x1,y1,...] polygons (one per VIA region)."""
    d = json.loads(via_path.read_text())
    vid_to_fname = {fid: rec["fname"] for fid, rec in d["file"].items()}
    by_vid: dict[str, list] = {}
    for entry in d["metadata"].values():
        by_vid.setdefault(entry["vid"], []).append(entry["xy"])
    out: dict[str, list[list[float]]] = {}
    for vid, fname in vid_to_fname.items():
        polys: list[list[float]] = []
        for xy in by_vid.get(vid, []):
            polys.extend(via_xy_to_polygons(xy))
        out[fname] = polys
    return out


def build_coco(fnames: list[str], polys_by_fname: dict[str, list[list[float]]],
               sizes: dict[str, tuple[int, int]]) -> dict:
    coco = {"images": [], "annotations": [], "categories": [CATEGORY]}
    ann_id = 1
    for img_id, fname in enumerate(fnames, start=1):
        w, h = sizes[fname]
        coco["images"].append({"id": img_id, "file_name": fname, "width": w, "height": h})
        for poly in polys_by_fname[fname]:
            bbox, area = polygon_bbox_area(poly)
            if area <= 0:
                continue
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": CATEGORY["id"],
                "segmentation": [poly],
                "bbox": bbox,
                "area": area,
                "iscrowd": 0,
            })
            ann_id += 1
    return coco


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--via", type=Path, default=MASTER_VIA,
                   help="master VIA3 project to split (default: data/all_annotations_via.json)")
    p.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    p.add_argument("--out-dir", type=Path, default=ANN_DIR,
                   help="where train.json / valid.json are written")
    p.add_argument("--valid-frac", type=float, default=0.10,
                   help="fraction of images held out for validation")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    polys_by_fname = via_polygons_by_fname(args.via)

    on_disk = {p.name for p in args.images_dir.glob("*.jpg")}
    missing = set(polys_by_fname) - on_disk
    if missing:
        raise SystemExit(f"{len(missing)} master images missing on disk, e.g. {sorted(missing)[:5]}")
    sizes = {f: Image.open(args.images_dir / f).size for f in polys_by_fname}

    fnames = sorted(polys_by_fname, key=_img_num)
    rng = random.Random(args.seed)
    rng.shuffle(fnames)
    n_valid = round(len(fnames) * args.valid_frac)
    valid_fnames = sorted(fnames[:n_valid], key=_img_num)
    train_fnames = sorted(fnames[n_valid:], key=_img_num)

    train_coco = build_coco(train_fnames, polys_by_fname, sizes)
    valid_coco = build_coco(valid_fnames, polys_by_fname, sizes)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "train.json").write_text(json.dumps(train_coco))
    (args.out_dir / "valid.json").write_text(json.dumps(valid_coco))

    print(f"master: {len(polys_by_fname)} images, "
          f"{sum(len(v) for v in polys_by_fname.values())} regions")
    print(f"train:  {len(train_coco['images'])} images, "
          f"{len(train_coco['annotations'])} annotations -> {args.out_dir / 'train.json'}")
    print(f"valid:  {len(valid_coco['images'])} images, "
          f"{len(valid_coco['annotations'])} annotations -> {args.out_dir / 'valid.json'}")


if __name__ == "__main__":
    main()
