"""Step 3: build composites from star cutouts, I = background x T_A x T_B^0.45 x ...

T is the light a star lets through. Plain T_A x T_B made crossings darker than in the
real images (0.26 of background against 0.35), so the lighter star counts less.

Every composite copies the layout of one real training image: for each real star, a
cutout of similar size goes to the same place, turned so that it overlaps its
neighbours about as much as the real star did. So star count, spacing, clusters and
stars cut by the border follow the real data. Backgrounds are real frames with their
stars filled in, which keeps carbon edges, debris, dots and uneven brightness.

Everything is limited to the top-left 3800 px square, which holds no scale bar.
Writes <out>/images/*.jpg and <out>/train.json (COCO, full masks under crossings).
"""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SIZE = 3800           # = the bar-free crop A of src/m2f_dataset.py
LOW = 8               # shrink factor for choosing layouts
TRIES = 16            # cutouts and angles tried per star
MAX_COVER = 0.08      # star area a frame may have to serve as background
CROSS = 0.45          # weight of the lighter star where two cross
DARK = 0.72           # star-dark limit, relative to background


def fill_poly(polys, size, scale=1.0):
    mask = np.zeros((size, size), np.uint8)
    for poly in polys:
        cv2.fillPoly(mask, [np.round(np.reshape(poly, (-1, 2)) * scale).astype(np.int32)], 1)
    return mask


def blur(img, sigma):
    return cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)


def fill_stars(grey, mask, rng):
    """Replace stars by local background brightness plus grain from elsewhere in the frame."""
    hole = cv2.dilate(mask, np.ones((41, 41), np.uint8)) > 0
    small = cv2.resize(grey, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    known = (cv2.resize(hole.astype(np.uint8), small.shape[::-1], interpolation=cv2.INTER_NEAREST) == 0)
    smooth, weight = blur(small * known, 20), blur(known, 20)
    far = weight < 0.02                    # deep inside a hole: use the frame's median
    smooth = np.where(far, np.median(small[known]), smooth / np.maximum(weight, 1e-6))
    level = cv2.resize(blur(np.where(known, small, smooth), 3), grey.shape[::-1], interpolation=cv2.INTER_LINEAR)
    grain = grey - blur(grey, 6)
    ys, xs = np.nonzero(hole)
    for _ in range(20):                    # a shift that lands on background only
        dy, dx = rng.integers(-1500, 1500, 2)
        sy, sx = (ys + dy) % SIZE, (xs + dx) % SIZE
        if hole[sy, sx].mean() < 0.01:
            break
    filled = level[ys, xs] + grain[sy, sx]
    soft = blur(hole, 4)[ys, xs]
    out = grey.copy()
    out[ys, xs] = soft * filled + (1 - soft) * grey[ys, xs]
    return out


def background(path, polys, rng):
    """A star-free frame, or None if something star-like and unannotated remains."""
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)[:SIZE, :SIZE].astype(np.float32)
    out = fill_stars(grey, fill_poly(polys, SIZE), rng)
    small = cv2.resize(out, None, fx=1 / LOW, fy=1 / LOW, interpolation=cv2.INTER_AREA)
    dark = (blur(small, 1) < DARK * np.median(small)).astype(np.uint8)
    areas = cv2.connectedComponentsWithStats(dark)[2][1:, cv2.CC_STAT_AREA]
    return None if len(areas) and areas.max() * LOW ** 2 > 2000 else out


def transmission(rgba, level):
    """Star brightness / background without grain, and the star's mask."""
    grey, alpha = rgba[..., 0].astype(np.float32), rgba[..., 3] > 0
    inside = blur(grey * alpha, 2) / np.maximum(blur(alpha, 2), 1e-3)
    return np.minimum(inside / level, 1), alpha.astype(np.float32)


def turn(img, angle, flip, sx, sy):
    """Flip, stretch and rotate about the centre on a canvas that holds the result."""
    if flip:
        img = np.ascontiguousarray(img[:, ::-1])
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1) @ np.array(
        [[sx, 0, w / 2 * (1 - sx)], [0, sy, h / 2 * (1 - sy)], [0, 0, 1]])
    corners = m @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]])
    size = np.ceil(np.ptp(corners, 1)).astype(int) + 4
    m[:, 2] += size / 2 - corners.mean(1)
    return cv2.warpAffine(img, m, tuple(map(int, size)))


def paste(canvas, patch, centre, combine):
    """Combine a patch into the canvas around `centre` (x, y), clipped at the border."""
    (H, W), (h, w) = canvas.shape, patch.shape
    x0, y0 = int(round(centre[0] - w / 2)), int(round(centre[1] - h / 2))
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if xb > xa and yb > ya:
        view = canvas[ya:yb, xa:xb]
        view[:] = combine(view, patch[ya - y0:yb - y0, xa - x0:xb - x0])
    return canvas


def slots(polys, low):
    """Visible boxes (x0, y0, x1, y1) and overlap with earlier stars, in real order."""
    out, seen = [], np.zeros((low, low), bool)
    for poly in polys:
        mask = fill_poly([poly], low, 1 / LOW) > 0
        if mask.sum() < 20:
            continue
        ys, xs = np.nonzero(mask)
        out.append(((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), (mask & seen).sum() / mask.sum()))
        seen |= mask
    return out


def arrange(polys, cutouts, rng):
    """Choose cutout, pose and centre for every star of a real layout."""
    low, placed = SIZE // LOW, []
    seen = np.zeros((low, low), bool)
    size = np.array([c["size"] for c in cutouts])
    for (x0, y0, x1, y1), target in slots(polys, low):
        cut_x, cut_y = x0 <= 1 or x1 >= low - 1, y0 <= 1 or y1 >= low - 1
        wanted = max(x1 - x0, y1 - y0) * LOW
        # A star cut by the border was larger than its visible part.
        pool = np.nonzero(size >= wanted)[0] if cut_x or cut_y else np.argsort(abs(size - wanted))[:25]
        pool = pool if len(pool) else np.argsort(-size)[:10]
        best = None
        for _ in range(TRIES):
            c = cutouts[rng.choice(pool)]
            zoom, stretch = rng.uniform(0.92, 1.08), rng.uniform(0.95, 1.05)
            pose = dict(angle=rng.uniform(0, 360), flip=rng.random() < 0.5, sx=zoom * stretch, sy=zoom / stretch)
            star = turn(c["low"], **pose) > 0.5
            h, w = np.ptp(np.nonzero(star), 1) + 1
            cx = (x1 - w / 2 if x0 <= 1 else x0 + w / 2) if cut_x else (x0 + x1) / 2
            cy = (y1 - h / 2 if y0 <= 1 else y0 + h / 2) if cut_y else (y0 + y1) / 2
            cx, cy = np.array([cx, cy]) + rng.normal(0, 3, 2)
            mask = paste(np.zeros((low, low), bool), star, (cx, cy), np.logical_or)
            if mask.sum() < 20:
                continue
            miss = abs((mask & seen).sum() / mask.sum() - target)
            if best is None or miss < best[0]:
                best = miss, mask, dict(c=c, pose=pose, centre=(cx * LOW, cy * LOW))
        if best:
            seen |= best[1]
            placed.append(best[2])
    return placed


def render(back, placed, rng):
    """Multiply every star into the background; return image and polygons."""
    light, polygons = np.ones((SIZE, SIZE), np.float32), []
    gamma, soft = rng.uniform(0.85, 1.2), rng.uniform(0.8, 1.8)
    for star in placed:
        trans, alpha = transmission(cv2.imread(star["c"]["path"], cv2.IMREAD_UNCHANGED), star["c"]["background"])
        # Outside the star the smoothed brightness is meaningless, so blend with alpha.
        a = turn(alpha, **star["pose"])
        t = turn(trans * alpha, **star["pose"]) / np.maximum(a, 1e-3)
        mask = (a > 0.5).astype(np.float32)
        inside = blur(np.minimum(t, 1) * mask, 1) / np.maximum(blur(mask, 1), 1e-3)
        t = 1 - blur(mask, soft) * (1 - np.clip(inside, 0, 1) ** (gamma * rng.uniform(0.93, 1.07)))
        paste(light, t, star["centre"], cross)
        full = paste(np.zeros((SIZE, SIZE), np.uint8), mask.astype(np.uint8), star["centre"], np.maximum)
        contours, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        polys = [cv2.approxPolyDP(c, 0.7, True)[:, 0] for c in contours if cv2.contourArea(c) > 100]
        polygons.append([p.ravel().tolist() for p in polys if len(p) >= 3])
    return np.clip(back * light, 0, 255).astype(np.uint8), polygons


def make(i):
    cv2.setNumThreads(1)
    rng = np.random.default_rng([ARGS.seed, i])
    back = None
    while back is None:
        source = BACKGROUNDS[rng.integers(len(BACKGROUNDS))]
        back = background(ARGS.data / "trainable" / source, POLYS[source], rng)
    layout = LAYOUTS[i % len(LAYOUTS)]
    image, polygons = render(back, arrange(POLYS[layout], CUTOUTS, rng), rng)
    k, flip = rng.integers(4), rng.random() < 0.5       # a new view of the same layout
    image = np.rot90(image[:, ::-1] if flip else image, k)
    polygons = [[orient(p, k, flip) for p in polys] for polys in polygons]
    cv2.imwrite(str(ARGS.out / f"images/{i}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return dict(id=i + 1, file_name=f"{i}.jpg", width=SIZE, height=SIZE, layout=layout, background=source), polygons


def cross(a, b):
    return np.minimum(a, b) * np.maximum(a, b) ** CROSS


def orient(poly, k, flip):
    """Same flip and quarter turns as applied to the image."""
    x, y = np.reshape(poly, (-1, 2)).T
    if flip:
        x = SIZE - 1 - x
    for _ in range(k):
        x, y = y, SIZE - 1 - x
    return np.stack([x, y], 1).ravel().tolist()


def setup(args):
    """Load layouts, backgrounds and cutouts once per worker process."""
    global ARGS, POLYS, LAYOUTS, BACKGROUNDS, CUTOUTS
    ARGS = args
    coco = json.loads(args.masks.read_text())
    names, POLYS, area = {im["id"]: im["file_name"] for im in coco["images"]}, defaultdict(list), defaultdict(float)
    for a in coco["annotations"]:
        POLYS[names[a["image_id"]]].append(a["segmentation"][0])
        area[names[a["image_id"]]] += a["area"]
    LAYOUTS = list(np.random.default_rng(args.seed).permutation(sorted(POLYS)))
    BACKGROUNDS = sorted(n for n in POLYS if area[n] < MAX_COVER * SIZE ** 2)
    CUTOUTS = []
    for c in json.loads((args.step2 / "cutouts.json").read_text()):
        path = str(args.step2 / f"cutouts/{c['ann_id']}.png")
        alpha = (cv2.imread(path, cv2.IMREAD_UNCHANGED)[..., 3] > 0).astype(np.float32)
        ys, xs = np.nonzero(alpha)
        CUTOUTS.append(dict(c, path=path, size=max(np.ptp(xs), np.ptp(ys)),
                            low=cv2.resize(alpha, None, fx=1 / LOW, fy=1 / LOW, interpolation=cv2.INTER_AREA)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True, help="train json from sharpen_masks.py")
    p.add_argument("--step2", type=Path, required=True, help="output of pick_examples.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(args,)) as pool:
        images, polygons = zip(*pool.map(make, range(args.n)))
    anns = []
    for im, stars in zip(images, polygons):
        for polys in filter(None, stars):
            pts = np.concatenate([np.reshape(q, (-1, 2)) for q in polys])
            (x, y), (x1, y1) = pts.min(0), pts.max(0)
            area = sum(cv2.contourArea(np.reshape(q, (-1, 2)).astype(np.float32)) for q in polys)
            anns.append(dict(id=len(anns) + 1, image_id=im["id"], category_id=1, segmentation=polys, iscrowd=0,
                             bbox=[float(v) for v in (x, y, x1 - x, y1 - y)], area=float(area)))
    (args.out / "train.json").write_text(json.dumps(dict(
        images=images, annotations=anns, categories=[{"id": 1, "name": "nanostar"}])))
    print(f"{len(images)} composites, {len(anns)} stars")


if __name__ == "__main__":
    main()
