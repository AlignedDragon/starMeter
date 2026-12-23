"""Contact sheet of stars: old outline orange, new outline blue (red if it failed)."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def outline(img, ann, x0, y0, s, colour):
    pts = (np.reshape(ann["segmentation"][0], (-1, 2)) - (x0, y0)) * s
    cv2.polylines(img, [np.round(pts).astype(np.int32)], True, colour, 1, cv2.LINE_AA)


def tile(grey, old, new, size):
    x, y, w, h = old["bbox"]
    side = int(max(w, h) * 1.2 + 40)
    x0, y0 = int(x + w / 2 - side / 2), int(y + h / 2 - side / 2)
    pad = cv2.copyMakeBorder(grey, side, side, side, side, cv2.BORDER_CONSTANT, value=255)
    crop = cv2.resize(pad[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side], (size, size), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    outline(img, old, x0, y0, size / side, (0, 120, 255))
    shown = {"segmentation": [new.get("rejected", new["segmentation"][0])]}
    outline(img, shown, x0, y0, size / side, (255, 60, 0) if new["qc"]["ok"] else (0, 0, 255))
    q = new["qc"]
    cv2.putText(img, f"#{new['id']} iou {q['iou']:.2f} miss {q['pos_missed']} neg {q['neg_hit']}", (4, 14), 0, 0.42, (0, 0, 0), 1)
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True, help="json from sharpen_masks.py")
    p.add_argument("--save", required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--only", choices=["ok", "failed"])
    p.add_argument("--size", type=int, default=440)
    args = p.parse_args()
    new = json.loads(args.masks.read_text())
    old = json.loads((args.data / "annotations" / args.masks.name).read_text())
    old = {a["id"]: a for a in old["annotations"]}
    names = {im["id"]: im["file_name"] for im in new["images"]}
    anns = [a for a in new["annotations"] if args.only is None or a["qc"]["ok"] == (args.only == "ok")]
    pick = np.random.default_rng(0).permutation(len(anns))[:args.n]
    tiles = [tile(cv2.imread(str(args.data / "trainable" / names[anns[i]["image_id"]]), 0),
                  old[anns[i]["id"]], anns[i], args.size) for i in pick]
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 5)
    cv2.imwrite(args.save, np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))


if __name__ == "__main__":
    main()
