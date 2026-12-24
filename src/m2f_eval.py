"""Score checkpoints on held-out frames, without the burned-in scale bar.

Runs on the top-left 3800 px square, which holds no "100 nm" label, so the score cannot
depend on it. Reports COCO-style mask AP, plus precision/recall/F1 at a confidence of
0.5, with recall split into stars that cross another star and stars that do not.
With several checkpoints, each is compared with the first by bootstrap over images.

  python src/m2f_eval.py --ckpt A B --coco valid.json --images-dir IMAGES --out scores.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor

from m2f_dataset import BAR_FREE_CROPS
from m2f_pipeline import overlapping_instances
from sam3_model import ImageProcessor, Sam3Stars

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIDE = BAR_FREE_CROPS[0][2]
RES = SIDE // 4                             # masks are compared at this resolution
IOUS = np.arange(0.5, 0.96, 0.05)
MIN_PIXELS = 16                             # = 256 px in the full frame
CROSSING = 0.02                             # shared area that makes a star "crossing"


def truth(anns):
    """(N, RES*RES) masks of the visible stars and which of them cross another."""
    masks = []
    for a in anns:
        m = np.zeros((RES, RES), np.uint8)
        for poly in a["segmentation"]:
            cv2.fillPoly(m, [np.round(np.reshape(poly, (-1, 2)) * RES / SIDE).astype(np.int32)], 1)
        if m.sum() >= MIN_PIXELS:
            masks.append(m.ravel() > 0)
    masks = np.array(masks).reshape(-1, RES * RES)
    shared = ((masks.sum(0) > 1) & masks).sum(1) / np.maximum(masks.sum(1), 1)
    return masks, shared > CROSSING


def match(iou, threshold):
    """Greedy COCO matching, predictions in score order. Ground-truth index or -1."""
    free, out = np.ones(iou.shape[1], bool), []
    for row in iou:
        best = np.where(free, row, -1).argmax() if free.any() else -1
        ok = best >= 0 and free[best] and row[best] >= threshold
        out.append(best if ok else -1)
        if ok:
            free[best] = False
    return np.array(out, int)


def load(ckpt, size):
    """Model and image processor of a Mask2Former or SAM 3 checkpoint."""
    if AutoConfig.from_pretrained(ckpt).model_type.startswith("sam3"):
        model = Sam3Stars(ckpt)
        return model.to(DEVICE).eval(), ImageProcessor(model.processor)
    processor = Mask2FormerImageProcessor.from_pretrained(ckpt)
    processor.size = {"height": size, "width": size}
    return Mask2FormerForUniversalSegmentation.from_pretrained(ckpt).to(DEVICE).eval(), processor


@torch.inference_mode()
def predict(model, processor, path):
    img = Image.open(path).convert("RGB").crop((0, 0, SIDE, SIDE))
    enc = processor(images=[img], return_tensors="pt").to(DEVICE)
    found = overlapping_instances(model(**enc), (RES, RES), 0.05)
    found = sorted((f for f in found if f[0].sum() >= MIN_PIXELS), key=lambda f: -f[1])
    return np.array([m.ravel() > 0 for m, _ in found]).reshape(-1, RES * RES), np.array([s for _, s in found])


def score_image(masks, scores, gt, crossing):
    inter = masks.astype(np.float32) @ gt.astype(np.float32).T
    iou = inter / np.maximum(masks.sum(1)[:, None] + gt.sum(1)[None] - inter, 1)
    sure = scores >= 0.5
    hit = match(iou[sure], 0.5)
    found = hit[hit >= 0]
    return dict(scores=scores, tp=np.array([match(iou, t) >= 0 for t in IOUS]).reshape(len(IOUS), -1),
                n_gt=len(gt), n_pred=int(sure.sum()), n_hit=len(found),
                iou=float(iou[sure][hit >= 0, found].sum()),
                n_cross=int(crossing.sum()), hit_cross=int(crossing[found].sum()))


def average_precision(rows):
    """COCO 101-point AP for each IoU threshold."""
    order = np.argsort(-np.concatenate([r["scores"] for r in rows]), kind="stable")
    tp = np.concatenate([r["tp"] for r in rows], 1)[:, order].cumsum(1)
    recall = tp / max(sum(r["n_gt"] for r in rows), 1)
    precision = np.maximum.accumulate((tp / np.arange(1, tp.shape[1] + 1))[:, ::-1], 1)[:, ::-1]
    out = []
    for rec, pre in zip(recall, precision):
        at = np.searchsorted(rec, np.linspace(0, 1, 101))
        out.append(np.where(at < len(pre), pre[np.minimum(at, len(pre) - 1)], 0).mean() if len(pre) else 0.0)
    return np.array(out)


def summary(rows):
    ap, total = average_precision(rows), lambda k: sum(r[k] for r in rows)
    p, r = total("n_hit") / max(total("n_pred"), 1), total("n_hit") / max(total("n_gt"), 1)
    return dict(AP=ap.mean(), AP50=ap[0], AP75=ap[5], precision=p, recall=r, F1=2 * p * r / max(p + r, 1e-9),
                recall_crossing=total("hit_cross") / max(total("n_cross"), 1),
                recall_separate=(total("n_hit") - total("hit_cross")) / max(total("n_gt") - total("n_cross"), 1),
                matched_iou=total("iou") / max(total("n_hit"), 1),
                count_error=np.mean([abs(x["n_pred"] - x["n_gt"]) for x in rows]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True, help="folders or Hugging Face names")
    ap.add_argument("--coco", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--resamples", type=int, default=1000)
    args = ap.parse_args()

    coco = json.loads(args.coco.read_text())
    truths = {im["id"]: truth([a for a in coco["annotations"] if a["image_id"] == im["id"]]) for im in coco["images"]}
    rows, report = {}, {}
    for ckpt in args.ckpt:
        model, processor = load(ckpt, args.size)
        rows[ckpt] = [score_image(*predict(model, processor, args.images_dir / im["file_name"]), *truths[im["id"]])
                      for im in coco["images"]]
        report[ckpt] = result = {k: float(v) for k, v in summary(rows[ckpt]).items()}
        print(ckpt, " ".join(f"{k} {v:.3f}" for k, v in result.items()), flush=True)

    base, rng = rows[args.ckpt[0]], np.random.default_rng(0)
    draws = rng.integers(len(base), size=(args.resamples, len(base)))
    for ckpt in args.ckpt[1:]:
        other, gain = rows[ckpt], []
        for d in draws:
            a, b = summary([base[i] for i in d]), summary([other[i] for i in d])
            gain.append([b[k] - a[k] for k in a])
        low, high = np.percentile(gain, [2.5, 97.5], axis=0)
        report[ckpt]["gain_95"] = {k: [float(x), float(y)] for k, x, y in zip(a, low, high)}
        print(f"{ckpt} minus {args.ckpt[0]}, 95% interval:",
              " ".join(f"{k} [{x:+.3f}, {y:+.3f}]" for k, x, y in zip(a, low, high)))
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
