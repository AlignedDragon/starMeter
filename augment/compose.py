"""Step 3: paste star cutouts onto real empty background, I = B x T_A x T_B.

Uses the RGBA cutouts of pick_examples.py. Everything stays at native resolution.
Writes per composite: <i>.png (real background grain), <i>_smooth.png (no grain)
and <i>.npz with the full mask of every star, including the hidden part.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

SIZE = 2048
SCENES = {"touching": (0.0, 0.01), "crossing": (0.02, 0.12)}   # overlap / smaller star


def transmission(rgba, background):
    """Star brightness / background without grain; 1 outside, with a soft edge."""
    grey, alpha = rgba[..., 0].astype(np.float32), rgba[..., 3] > 0
    weight = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 3)
    inside = cv2.GaussianBlur(grey * alpha, (0, 0), 3) / np.maximum(weight, 1e-3)
    soft = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 1.5)
    return 1 - soft * (1 - np.minimum(inside / background, 1)), alpha


def place(trans, alpha, centre, rng):
    """Random flip, rotation and shift onto the canvas; mask moves identically."""
    if rng.random() < 0.5:
        trans, alpha = trans[:, ::-1], alpha[:, ::-1]
    h, w = alpha.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), 1)
    m[:, 2] += centre - np.array([w / 2, h / 2])
    t = cv2.warpAffine(trans.copy(), m, (SIZE, SIZE), flags=cv2.INTER_CUBIC, borderValue=1)
    a = cv2.warpAffine(alpha.astype(np.float32), m, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    return t.clip(0, 1), a > 0.5


def empty_background(data, coco, rng):
    """A star-free, even SIZE x SIZE window of a real training image."""
    boxes = {im["id"]: [] for im in coco["images"]}
    for a in coco["annotations"]:
        boxes[a["image_id"]].append(a["bbox"])
    few = [im for im in coco["images"] if len(boxes[im["id"]]) <= 3]
    while True:
        im = few[rng.integers(len(few))]
        x0, y0 = rng.integers(0, 4096 - SIZE), rng.integers(0, 3686 - SIZE)
        if any(x < x0 + SIZE + 20 and x + w > x0 - 20 and y < y0 + SIZE + 20 and y + h > y0 - 20
               for x, y, w, h in boxes[im["id"]]):
            continue
        grey = cv2.imread(str(data / "trainable" / im["file_name"]), 0)[y0:y0 + SIZE, x0:x0 + SIZE].astype(np.float32)
        flat = cv2.GaussianBlur(grey, (0, 0), 15)
        if np.ptp(flat) < 14:    # no carbon edge, debris or unannotated star
            return grey, im["file_name"]


def layout(cutouts, folder, scene, n, rng):
    """Place n stars one by one, each overlapping the earlier ones as the scene asks."""
    low, high = SCENES[scene]
    placed = []
    while len(placed) < n:
        c = cutouts[rng.integers(len(cutouts))]
        trans, alpha = transmission(cv2.imread(str(folder / f"cutouts/{c['ann_id']}.png"), -1), c["background"])
        for _ in range(60):
            t, a = place(trans, alpha, rng.uniform(0.25, 0.75, 2) * SIZE, rng)
            if a[[0, -1]].any() or a[:, [0, -1]].any():
                continue
            others = [b for _, b, _ in placed]
            overlap = max(((a & b).sum() / min(a.sum(), b.sum()) for b in others), default=low)
            near = not others or (cv2.dilate(a.astype(np.uint8), np.ones((25, 25))) * np.any(others, 0)).any()
            if near and low <= overlap <= high:
                placed.append((t, a, c["ann_id"]))
                break
    return placed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--step2", type=Path, required=True, help="output of pick_examples.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--stars", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    coco = json.loads((args.data / "annotations/train.json").read_text())
    cutouts = json.loads((args.step2 / "cutouts.json").read_text())
    info = []
    for i in range(args.n):
        rng = np.random.default_rng([args.seed, i])
        scene = list(SCENES)[i % len(SCENES)]
        placed = layout(cutouts, args.step2, scene, args.stars, rng)
        background, source = empty_background(args.data, coco, rng)
        light = np.prod([t for t, _, _ in placed], 0)
        cv2.imwrite(str(args.out / f"{i}.png"), background * light)
        cv2.imwrite(str(args.out / f"{i}_smooth.png"), cv2.GaussianBlur(background, (0, 0), 15) * light)
        np.savez_compressed(args.out / f"{i}.npz", masks=np.array([a for _, a, _ in placed]))
        info.append(dict(id=i, scene=scene, background=source, stars=[c for _, _, c in placed]))
        print(info[-1])
    (args.out / "composites.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
