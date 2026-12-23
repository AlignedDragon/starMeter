"""Step 1: sharpen hand-drawn nanostar masks with SAM point prompts.

Each star is prompted alone, in an enlarged crop, with its box, its rough mask and:
  positive   core + points along every arm's centre line, outside other stars
  negative   ring around the annotation, clear of its edge, + core/arms of touching stars
  no point   where two annotations overlap (those pixels belong to both stars)
Where annotations overlap SAM may give the pixels to one star only, so the shared
area is added back to both. Finally the edge is snapped to the brightness step
between star and background.

Writes <out>/<split>.json (COCO polygons, plus a `qc` dict per star). Stars that
fail a check keep their original polygon and have qc.ok = false.

  python augment/sharpen_masks.py --data DATA --out OUT --split train
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from transformers import Sam3TrackerModel, Sam3TrackerProcessor

MODEL = "facebook/sam3"
LOGIT = 6.0          # strength of the rough mask when used as a prompt
CROP = 1024          # crop size fed to SAM
MARGIN = 0.12        # context around the star's box
RING = (24, 44)      # negatives: distance from the annotation, crop px
LEAK = 8             # how far SAM's mask may leave the annotation, crop px
N_POS, N_BG, N_NEIGHBOUR = 16, 24, 3   # points per star
MIN_IOU = 0.8
BAND = 10            # how far brightness may move an edge, image px
STEP = 4             # shrink factor for skeletons
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def grow(mask, r):
    """Dilate (r > 0) or erode (r < 0) by |r| pixels."""
    if r > 0:
        return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) <= r
    return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5) > -r


def draw(poly, x0, y0, scale):
    pts = (np.reshape(poly, (-1, 2)) - (x0, y0)) * scale
    mask = np.zeros((CROP, CROP), np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask.astype(bool)


def spread(points, n, first=None):
    """Pick n well-separated points (farthest-point sampling), starting from `first`."""
    points = points[:: max(1, len(points) // 4000)]
    if first is not None:
        points = np.vstack([first, points])
    chosen, dist, i = [], np.full(len(points), np.inf), 0
    for _ in range(min(n, len(points))):
        chosen.append(points[i])
        dist = np.minimum(dist, np.linalg.norm(points - points[i], axis=1))
        i = dist.argmax()
    return chosen


def centre_points(mask, allowed, n):
    """(row, col) of the core, then points spread along the centre line of every arm.

    Works on a STEP-times smaller mask: skeletons are slow at full size."""
    mask, allowed = mask[::STEP, ::STEP], allowed[::STEP, ::STEP]
    depth = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    inner = np.where(allowed, depth, 0)
    if inner.max() < 1:
        return []
    core = np.unravel_index(inner.argmax(), inner.shape)
    line = np.argwhere(skeletonize(mask) & (inner >= min(2, inner.max())))
    return [p * STEP for p in spread(line, n, first=core)]


def prompts(grey, own, others):
    """Point prompts (x, y) and labels for one star."""
    taken = np.any(others, 0) if others else np.zeros_like(own)
    pos = centre_points(own, ~grow(taken, 3), N_POS)
    ring = grow(own, RING[1]) & ~grow(own, RING[0]) & ~grow(taken, 3)
    if pos and ring.any():
        # A loose annotation can put a point on background: keep only dark ones.
        smooth = cv2.GaussianBlur(grey, (0, 0), 4)
        limit = (np.median(grey[own]) + np.median(grey[ring])) / 2
        pos = [p for p in pos if smooth[tuple(p)] < limit] or pos[:1]
    neg = spread(np.argwhere(ring), N_BG)
    near = grow(own, RING[1])
    for i, other in enumerate(others):
        if (other & near).any():
            rest = [o for j, o in enumerate(others) if j != i]
            only = ~grow(own, RING[0]) & (~grow(np.any(rest, 0), 3) if rest else True)
            neg += centre_points(other, only, N_NEIGHBOUR)
    xy = np.array([p[::-1] for p in pos + neg], float).reshape(-1, 2)
    return xy, np.array([1] * len(pos) + [0] * len(neg))


def finish(sam, own, others):
    """Resolve crossings, then keep the largest piece without holes."""
    taken = np.any(others, 0) if others else np.zeros_like(own)
    mask = sam & grow(own, LEAK) & ~(taken & ~own) | (own & taken)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, KERNEL, iterations=2)
    labels, n = ndi.label(mask)
    if not n:
        return mask.astype(bool), 0.0
    sizes = np.bincount(labels.ravel())[1:]
    return ndi.binary_fill_holes(labels == sizes.argmax() + 1), sizes.max() / sizes.sum()


def edge_contrast(grey, mask, others):
    """Brightness just outside minus just inside the edge, away from other stars."""
    free = ~grow(np.any(others, 0), 10) if others else np.ones_like(mask)
    out, inn = grow(mask, 5) & ~grow(mask, 1) & free, mask & ~grow(mask, -4) & free
    return float(grey[out].mean() - grey[inn].mean()) if out.any() and inn.any() else None


def snap_to_brightness(grey, mask, others, scale):
    """Move the edge to halfway between star and background brightness, then smooth it."""
    def blur(img, sigma):
        return cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma * scale)

    def local_mean(where):
        return blur(grey * where, 25) / np.maximum(blur(where, 25), 1e-6)

    taken = np.any(others, 0) if others else np.zeros_like(mask)
    band = BAND * scale
    core = grow(mask, -band / 2)
    inside = local_mean(core if core.any() else mask)
    outside = local_mean(~grow(mask | taken, band))
    near_edge = grow(mask, band) & ~grow(mask, -band)
    dark = blur(grey, 3) < (inside + outside) / 2
    return blur(np.where(near_edge, dark, mask), 2) > 0.5


class Stars(torch.utils.data.Dataset):
    """One item per image: every star's crop, masks and prompts."""

    def __init__(self, coco, images_dir):
        self.images, self.dir = coco["images"], Path(images_dir)
        self.anns = {im["id"]: [] for im in self.images}
        for a in coco["annotations"]:
            self.anns[a["image_id"]].append(a)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        cv2.setNumThreads(1)
        grey = cv2.imread(str(self.dir / self.images[i]["file_name"]), cv2.IMREAD_GRAYSCALE)
        H, W = grey.shape
        anns, items = self.anns[self.images[i]["id"]], []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            side = int(min(max(w, h) * (1 + 2 * MARGIN) + 40, H, W))
            x0 = int(np.clip(x + w / 2 - side / 2, 0, W - side))
            y0 = int(np.clip(y + h / 2 - side / 2, 0, H - side))
            scale = CROP / side
            crop = cv2.resize(grey[y0:y0 + side, x0:x0 + side], (CROP, CROP), interpolation=cv2.INTER_AREA)
            own = draw(ann["segmentation"][0], x0, y0, scale)
            others = [draw(b["segmentation"][0], x0, y0, scale) for b in anns if b is not ann]
            others = [o for o in others if o.any()]
            xy, labels = prompts(crop, own, others)
            box = (np.array([x, y, x + w, y + h]) - (x0, y0, x0, y0)) * scale
            items.append(dict(ann=ann, crop=crop, own=own, others=others, xy=xy, labels=labels,
                              box=box.clip(0, CROP), x0=x0, y0=y0, scale=scale))
        return items


class Sam:
    def __init__(self):
        self.proc = Sam3TrackerProcessor.from_pretrained(MODEL)
        self.model = Sam3TrackerModel.from_pretrained(MODEL).cuda().eval()

    @torch.inference_mode()
    def __call__(self, items):
        """Highest-scoring mask and its score for each item."""
        x = self.proc(images=[np.repeat(s["crop"][..., None], 3, 2) for s in items],
                      input_points=[[s["xy"].tolist()] for s in items],
                      input_labels=[[s["labels"].tolist()] for s in items],
                      input_boxes=[[s["box"].tolist()] for s in items], return_tensors="pt").to("cuda")
        rough = torch.tensor(np.stack([s["own"] for s in items]), device="cuda").float()[:, None]
        rough = F.interpolate(rough, self.model.prompt_encoder.mask_input_size, mode="area")
        x["input_masks"] = (rough * 2 - 1) * LOGIT
        with torch.autocast("cuda", torch.float16):
            out = self.model(**x, multimask_output=True)
        scores, best = out.iou_scores[:, 0].float().max(-1)
        logits = out.pred_masks[torch.arange(len(items)), 0, best].float()
        logits = F.interpolate(logits[:, None], (CROP, CROP), mode="bilinear")[:, 0]
        return (logits > 0).cpu().numpy(), scores.tolist()


def refine(s, sam, score):
    """SAM's mask if it passes the checks, else the annotation with a snapped edge."""
    mask, qc = check(s, sam, score)
    if not qc["ok"]:
        mask2, qc2 = check(s, s["own"], score)
        if qc2["ok"]:
            return mask2, {**qc2, "source": "annotation"}
    return mask, {**qc, "source": "sam"}


def check(s, sam, score):
    """Resolve crossings, snap the edge and run the checks. Returns (mask, qc)."""
    own, others = s["own"], s["others"]
    mask, largest = finish(sam, own, others)
    if mask.any():
        mask, largest = finish(snap_to_brightness(s["crop"], mask, others, s["scale"]), own, others)
    c, r = s["xy"].round().astype(int).clip(0, CROP - 1).T
    pos = s["labels"] == 1
    hit = grow(mask, LEAK)[r, c]    # tolerant: points at arm tips sit close to the edge
    qc = dict(sam_score=score, iou=float((mask & own).sum() / max((mask | own).sum(), 1)),
              pos_missed=int((~hit[pos]).sum()), neg_hit=int(sam[r, c][~pos].sum()),
              n_pos=int(pos.sum()), n_neg=int((~pos).sum()), largest_piece=float(largest),
              shared=float(sum((own & o).sum() for o in others) / max(own.sum(), 1)),
              contrast_before=edge_contrast(s["crop"], own, others),
              contrast_after=edge_contrast(s["crop"], mask, others))
    qc["ok"] = bool(pos.any() and not qc["pos_missed"] and not qc["neg_hit"]
                    and largest > 0.98 and qc["iou"] >= MIN_IOU)
    return mask, qc


def to_ann(s, mask, qc):
    """COCO annotation in full-image coordinates; original polygon if it failed."""
    ann = {**s["ann"], "qc": qc}
    if not mask.any():
        return ann
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 0.7, True)[:, 0]
    pts = contour / s["scale"] + (s["x0"], s["y0"])
    (x, y), (x1, y1) = pts.min(0), pts.max(0)
    if not qc["ok"]:
        return {**ann, "rejected": pts.round(1).ravel().tolist()}
    ann.update(segmentation=[pts.round(1).ravel().tolist()], bbox=[x, y, x1 - x, y1 - y],
               area=float(cv2.contourArea(pts.astype(np.float32))))
    return ann


def process(s, sam, score):
    cv2.setNumThreads(1)
    return to_ann(s, *refine(s, sam, score))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="has trainable/ and annotations/")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--files", nargs="*", help="only these images")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()

    coco = json.loads((args.data / f"annotations/{args.split}.json").read_text())
    if args.files:
        coco["images"] = [im for im in coco["images"] if im["file_name"] in args.files]
        keep = {im["id"] for im in coco["images"]}
        coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in keep]
    loader = torch.utils.data.DataLoader(Stars(coco, args.data / "trainable"), batch_size=None, collate_fn=list,
                                         num_workers=args.workers)
    pool = ProcessPoolExecutor(args.workers, get_context("spawn"))
    sam, anns = Sam(), []
    for n, items in enumerate(loader, 1):
        jobs = []
        for i in range(0, len(items), args.batch):
            batch = items[i:i + args.batch]
            jobs.append(pool.map(process, batch, *sam(batch)))
        anns += chain.from_iterable(jobs)
        print(f"{n}/{len(loader)} images, {sum(a['qc']['ok'] for a in anns)}/{len(anns)} stars ok", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.split}.json").write_text(json.dumps({**coco, "annotations": anns}))


if __name__ == "__main__":
    main()
