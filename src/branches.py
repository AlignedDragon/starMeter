"""Measure the core and the arms of one nanostar from its mask.

The core is the mask without anything thinner than CORE times its largest inscribed disk.
Arms are then found one by one: the mask point farthest from everything explained so far
(walking inside the mask) is the next tip, and the arm is the path along the middle of the
mask from the core to that tip. An arm starts at the edge of the core, or of the arm it
grows from, and ends at the outline. All thresholds are relative to the star itself.

`length` runs along the arm from the core's edge to the tip: the usual branch length, but
it depends on where the core ends, which a mask shows poorly where arms merge. `reach` is
the straight distance from the core's centre to the tip, which does not depend on that.
Both are in pixels; src/scale_bar.py gives the nanometres per pixel of an image.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from skimage.graph import MCP_Geometric

CORE = 0.7          # core: opening of the mask with a disk of this fraction of the largest one
MIN_LENGTH = 1.0    # an arm sticks out by at least this many of its own widths ...
MIN_REACH = 0.3     # ... and by this fraction of the core radius
HIDDEN = 0.5        # a foot hidden under another arm is at most this fraction of the arm seen
MIN_PIECE = 0.02    # ignore detached pieces smaller than this fraction of the mask
WORK_SIZE = 320     # larger stars are measured on a reduced mask


def to_outline(path: np.ndarray, half: float, mask: np.ndarray) -> np.ndarray:
    """Smooth a path and continue it straight to the outline.

    The farthest point is usually a corner of the arm's end, so the last half width of the
    path is replaced by an extension of the centre line."""
    path = gaussian_filter1d(path, max(1.0, half / 2), axis=0, mode="nearest")
    left = np.linalg.norm(path - path[-1], axis=1)
    line = path[:max(np.count_nonzero(left > half), min(3, len(path)))]
    end = straight(line, half, mask)
    return path if end is None else np.vstack([line, end])


def straight(line: np.ndarray, half: float, mask: np.ndarray, target: np.ndarray | None = None) -> np.ndarray | None:
    """Where `line`, continued straight, leaves the mask; with `target`, where it enters that
    region instead. None if the line has no direction or leaves the mask before the target."""
    behind = line[np.linalg.norm(line - line[-1], axis=1) <= 3 * half][0]
    step, end = line[-1] - behind, line[-1]
    if not step.any():
        return None
    step = 0.25 * step / np.linalg.norm(step)
    while mask[tuple(np.floor(end + step + 0.5).astype(int))]:
        end = end + step
        if target is not None and target[tuple(np.floor(end + 0.5).astype(int))]:
            return end
    return end if target is None else None


def measure(mask: np.ndarray) -> dict | None:
    """Core and arms in pixels of `mask`, as (x, y); None for an empty mask.

    {"center", "radius", "arms": [{"path", "base", "tip", "length", "width", "reach", "angle",
    "gap", "cut"}]}: `angle` is the direction in degrees, `gap` the angle to the next arm,
    `cut` marks arms that end at the image border. Arms are sorted by angle.
    """
    mask = np.asarray(mask) > 0
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    x0, y0 = xs.min(), ys.min()
    crop = mask[y0:ys.max() + 1, x0:xs.max() + 1].astype(np.uint8)
    scale = min(1.0, WORK_SIZE / max(crop.shape))
    if scale < 1:
        size = [max(1, round(s * scale)) for s in crop.shape[::-1]]
        crop = (cv2.resize(crop * 255, size, interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)
    m = np.pad(crop, 1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    small = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] < MIN_PIECE * m.sum()]
    m = (m > 0) & ~np.isin(labels, small)
    pieces = n - 1 - len(small)

    depth = distance_transform_edt(m)
    center = np.unravel_index(depth.argmax(), m.shape)
    radius = depth[center]
    core = m & (distance_transform_edt(depth < CORE * radius) < CORE * radius)
    parts = cv2.connectedComponents(core.astype(np.uint8))[1]
    core = parts == parts[center]
    outside = 5.0 if pieces > 1 else np.inf             # detached pieces are reached across the gap
    middle = MCP_Geometric(np.where(m, 1 + (radius / np.maximum(depth, 1)) ** 2, outside * radius ** 2))
    middle.find_costs([center])
    walk = np.where(m, 1.0, outside)

    erode = lambda a: cv2.erode(a.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    known, arms = core, []
    while len(arms) < 30:
        reach = MCP_Geometric(walk).find_costs(np.argwhere(known & ~erode(known)))[0]
        reach = np.where(m & ~known, reach, 0)
        tip = np.unravel_index(reach.argmax(), m.shape)
        if reach[tip] < max(MIN_REACH * radius, 1.5):
            break
        path = np.array(middle.traceback(tip))
        path = path[~known[tuple(path.T)]]
        half = depth[tuple(path.T)]
        cover = np.zeros(m.shape, np.uint8)
        for (y, x), h in zip(path, half):
            cv2.circle(cover, (int(x), int(y)), int(np.ceil(h)), 1, -1)
        known = known | (m & (cover > 0))
        known[tip] = True
        line = to_outline(path.astype(float), np.median(half), m)
        length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
        width = 2 * np.median(half[len(half) // 5: max(len(half) * 4 // 5, 1)]) - 0.5
        if length < MIN_LENGTH * width:
            continue
        # Smoothing shortened the start, and a foot may be hidden under another arm: go straight back to the core.
        foot = straight(line[::-1], np.median(half), m, core)
        if foot is not None and np.linalg.norm(foot - line[0]) <= HIDDEN * length:
            line, length = np.vstack([foot, line]), length + np.linalg.norm(foot - line[0])
        arms.append((line, length, width))

    def out(p):
        return [float((p[1] - 0.5) / scale + x0 - 0.5), float((p[0] - 0.5) / scale + y0 - 0.5)]

    result, (middle_x, middle_y) = [], out(center)
    for line, length, width in arms:
        path = [out(p) for p in line]
        (bx, by), (tx, ty) = path[0], path[-1]
        cut = min(tx, ty) < 2 or tx > mask.shape[1] - 3 or ty > mask.shape[0] - 3
        result.append(dict(path=path, base=path[0], tip=path[-1], length=float(length / scale), width=float(width / scale),
                           reach=float(np.hypot(tx - middle_x, ty - middle_y)),
                           angle=float(np.degrees(np.arctan2(ty - by, tx - bx)) % 360), cut=bool(cut)))
    result.sort(key=lambda a: a["angle"])
    for a, b in zip(result, result[1:] + result[:1]):
        a["gap"] = (b["angle"] - a["angle"]) % 360 or 360.0
    return dict(center=out(center), radius=float((radius - 0.5) / scale), arms=result)
