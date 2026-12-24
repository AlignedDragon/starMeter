"""Step 2: style references and star cutouts, from the training split only.

Style references: whole images (scale bar cropped off) with sharp focus and an even
background, shared equally between isolated, touching and crossing scenes.
Cutouts: every complete star whose mask passed step 1 and that is isolated or only
touches a neighbour, as an RGBA PNG (alpha = mask) with its source and background
level in cutouts.json. Stars near the image border or the scale bar are left out,
because they may be cut off.

  python augment/pick_examples.py --data DATA --masks OUT/train.json --out OUT/step2
"""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

BAR_NM = 100          # length of the burned-in scale bar
BAR_FRAC = 0.10       # bottom band holding the bar, as in src/dataset.py
GAP = 12              # px of clear background a star needs to count as isolated
PAD = 40              # px kept around a cutout
BORDER = 40           # px a cutout must stay away from the border and the scale bar
MAX_SHARED = 0.005    # overlap / star area up to which a star "only touches"
MAX_CONTACT = 0.10    # share of the outline that may lie against a neighbour
CROSSING = 0.02       # overlap / star area above which two stars cross


def fill(ann, shape):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(np.reshape(ann["segmentation"][0], (-1, 2))).astype(np.int32)], 1)
    return mask


def study(path, anns):
    """Scene type, quality numbers and isolated stars of one image."""
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    H, W = grey.shape
    side = int(H * (1 - BAR_FRAC))
    bar_px = int((grey[side:] > 250).sum(1).max())
    masks = [fill(a, grey.shape) for a in anns]
    count = np.sum(masks, 0, dtype=np.uint8)
    wide = [cv2.dilate(m, np.ones((2 * GAP + 1,) * 2, np.uint8)) for m in masks]
    wide_count = np.sum(wide, 0, dtype=np.uint8)

    background = np.where(cv2.dilate(count, np.ones((61, 61), np.uint8)) > 0, np.nan, grey.astype(np.float32))[:side, :side]
    tiles = [np.nanmedian(t) for row in np.array_split(background, 8) for t in np.array_split(row, 8, 1)
             if np.isfinite(t).mean() > 0.3]
    level, noise = np.nanmedian(background), np.nanstd(background)

    stars, crossing, touching = [], False, False
    for ann, mask, ring in zip(anns, masks, wide):
        crossing |= (count[mask > 0] > 1).mean() > CROSSING
        alone = not (wide_count[ring > 0] > 1).any()
        touching |= not alone
        x, y, w, h = ann["bbox"]
        inside = min(x, y) > BORDER and x + w < W - BORDER and y + h < side - BORDER
        shared = (count[mask > 0] > 1).mean()
        outline = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > mask
        contact = (count[outline] > 0).mean()
        if not (inside and ann["qc"]["ok"] and shared <= MAX_SHARED and contact <= MAX_CONTACT):
            continue
        # Something dark in the ring, away from known stars, is an unannotated neighbour.
        ring = (ring > 0) & ~outline & (mask == 0) & (wide_count < 2)
        smooth = cv2.GaussianBlur(grey, (0, 0), 4)
        if (smooth[ring] < level - 0.4 * (level - np.median(grey[mask > 0]))).mean() > 0.03:
            continue
        x0, y0 = max(int(x) - PAD, 0), max(int(y) - PAD, 0)
        x1, y1 = min(int(x + w) + PAD, W), min(int(y + h) + PAD, H)
        crop, alpha = grey[y0:y1, x0:x1], mask[y0:y1, x0:x1] * 255
        stars.append((np.dstack([crop, crop, crop, alpha]),
                      dict(ann_id=ann["id"], source=path.name, isolated=bool(alone), box=[x0, y0, x1, y1],
                           nm_per_px=BAR_NM / bar_px,
                           background=float(np.median(grey[ring])), iou=ann["qc"]["iou"])))
    contrast = [a["qc"]["contrast_after"] for a in anns if a["qc"]["contrast_after"]]
    info = dict(file=path.name, kind="crossing" if crossing else "touching" if touching else "isolated",
                n_stars=len(anns), nm_per_px=BAR_NM / bar_px, unevenness=float(np.ptp(tiles)) if tiles else 255.0,
                sharpness=float(np.median(contrast) / noise) if contrast else 0.0, background=float(level))
    return info, stars


def pick_styles(infos, n):
    """Best focus among the evenest half of each scene type, varied in star count."""
    chosen = []
    for kind in ("isolated", "touching", "crossing"):
        group = sorted((i for i in infos if i["kind"] == kind), key=lambda i: i["unevenness"])
        group = sorted(group[:max(n, len(group) // 2)], key=lambda i: i["n_stars"])
        for part in np.array_split(np.array(group, object), min(n // 3, len(group)) or 1):
            if len(part):
                chosen.append(max(part, key=lambda i: i["sharpness"]))
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True, help="train json from sharpen_masks.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--styles", type=int, default=24)
    p.add_argument("--limit", type=int, help="only look at this many images")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    coco = json.loads(args.masks.read_text())
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    images = coco["images"]
    if args.limit:
        images = [images[i] for i in np.random.default_rng(0).permutation(len(images))[:args.limit]]
    for sub in ("styles", "cutouts"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    def work(im):
        info, stars = study(args.data / "trainable" / im["file_name"], anns[im["id"]])
        for rgba, meta in stars:
            cv2.imwrite(str(args.out / f"cutouts/{meta['ann_id']}.png"), rgba)
        return info, [meta for _, meta in stars]

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(args.workers) as pool:
        infos, metas = zip(*pool.map(work, images))
    cutouts = [m for ms in metas for m in ms]
    styles = pick_styles(infos, args.styles)
    for s in styles:
        grey = cv2.imread(str(args.data / "trainable" / s["file"]), cv2.IMREAD_GRAYSCALE)
        side = int(grey.shape[0] * (1 - BAR_FRAC))
        cv2.imwrite(str(args.out / "styles" / Path(s["file"]).with_suffix(".png")), grey[:side, :side])
    (args.out / "cutouts.json").write_text(json.dumps(cutouts, indent=1))
    (args.out / "styles.json").write_text(json.dumps(styles, indent=1))
    print(f"{len(images)} images: {len(styles)} style references, {len(cutouts)} cutouts "
          f"from {len({c['source'] for c in cutouts})} images")


if __name__ == "__main__":
    main()
