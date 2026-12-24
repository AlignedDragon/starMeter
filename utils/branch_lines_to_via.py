"""Export nanostar branch lines as a VIA3 project.

Each arm becomes a VIA polyline (xy = [6, x1, y1, x2, y2, ...]) from the core edge to the
tip, so you can open the project in the VGG Image Annotator and edit the lines -- drag
points, add or delete branches -- then re-export. Same VIA3 schema this repo already
ingests (`file` / `view` / `metadata`).

Arms are measured with src/branches.py at `--size` and mapped back to ORIGINAL image
coordinates (the top-left bar-free square shares the source origin).

Examples:
    python utils/branch_lines_to_via.py                                   # GT train.json
    python utils/branch_lines_to_via.py --coco data/annotations/predictions_overlap.json
    python utils/branch_lines_to_via.py --min-branch 18
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from branch_lines import instance_mask
from branches import measure


def build_via3(images: list[dict], by_img: dict[int, list[dict]], size: int, frac: float,
               min_branch: float, score_thresh: float,
               label: str, pname: str) -> tuple[dict, int]:
    project = {
        "pid": "__VIA_PROJECT_ID__", "rev": "__VIA_PROJECT_REV_ID__",
        "rev_timestamp": "__VIA_PROJECT_REV_TIMESTAMP__", "pname": pname,
        "creator": "starMeter utils/branch_lines_to_via.py", "created": 0, "vid_list": [],
    }
    config = {
        "file": {"loc_prefix": {"1": "", "2": "", "3": "", "4": ""}},
        "ui": {"file_content_align": "center", "file_metadata_editor_visible": True,
               "spatial_metadata_editor_visible": True,
               "spatial_region_label_attribute_id": "", "gtimeline_visible_row_count": "4"},
    }
    attribute = {"1": {"aname": "class", "anchor_id": "FILE1_Z0_XY1", "type": 3,
                       "desc": "", "options": {label: label}, "default_option_id": ""}}

    file: dict[str, dict] = {}
    view: dict[str, dict] = {}
    metadata: dict[str, dict] = {}
    kept = 0
    for i, im in enumerate(images, start=1):
        fid = str(i)
        file[fid] = {"fid": fid, "fname": im["file_name"], "type": 2, "loc": 1,
                     "src": im["file_name"]}
        view[fid] = {"fid_list": [fid]}
        project["vid_list"].append(fid)

        W, H = im["width"], im["height"]
        side = min(int(H * (1 - frac)), W)         # bar-free square crop (shared origin)
        sc = size / side                            # polygon coords -> compute-size pixels
        ri = 0
        for ann in by_img.get(im["id"], []):
            if ann.get("score", 1.0) < score_thresh:
                continue
            m = instance_mask(ann.get("segmentation", []), size, sc)
            for arm in (measure(m) or {"arms": []})["arms"]:
                if arm["length"] < min_branch:
                    continue
                line = cv2.approxPolyDP(np.array(arm["path"], np.float32), 1.0, False)
                xy = [6] + [round(float(v) / sc, 1) for v in line.ravel()]     # 6 == polyline
                metadata[f"{fid}_{ri}"] = {"vid": fid, "flg": 0, "z": [], "xy": xy,
                                           "av": {"1": label}}
                ri += 1
                kept += 1
    return {"project": project, "config": config, "attribute": attribute,
            "file": file, "view": view, "metadata": metadata}, kept


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coco", type=Path, default=REPO / "data/annotations/train.json")
    p.add_argument("--out", type=Path, default=REPO / "data/annotations/branch_lines_via.json")
    p.add_argument("--size", type=int, default=1024, help="resolution the lines are computed at")
    p.add_argument("--frac", type=float, default=0.10)
    p.add_argument("--min-branch", type=float, default=0, help="also drop arms shorter than this (px)")
    p.add_argument("--core-radius", type=int, help="no longer used: the core follows from the star")
    p.add_argument("--score-thresh", type=float, default=0.5)
    p.add_argument("--label", default="branch")
    p.add_argument("--pname", default="starmeter branch lines")
    args = p.parse_args()

    coco = json.loads(args.coco.read_text())
    by_img: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    images = [im for im in coco["images"] if im["id"] in by_img]

    via, kept = build_via3(images, by_img, args.size, args.frac, args.min_branch,
                           args.score_thresh, args.label, args.pname)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(via))
    print(f"{len(images)} images, {kept} branch polylines -> {args.out}")
    print("Open in VIA3 (https://www.robots.ox.ac.uk/~vgg/software/via/), add the image "
          "folder, edit the lines, then re-export.")


if __name__ == "__main__":
    main()
