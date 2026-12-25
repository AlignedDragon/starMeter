"""Measure the core and the arms of one nanostar from its mask.

The core is the mask without anything thinner than a fraction of its largest inscribed disk.
Arms are found one by one: the mask point farthest from everything explained so far (walking
inside the mask) is the next tip, and the path along the middle of the mask from the core to
that tip gives the arm's foot. All thresholds are relative to the star itself.

`length` is one straight line: from the tip through the foot and on to the core's edge, where
the base is. This is the usual branch length (core surface to tip), but a mask cannot show
the core's edge under an arm, so every arm gets a `flag`:
    ""       nothing known against it
    "cut"    the tip is at the image border
    "bent"   the straight line does not follow the arm (it leaves the mask or the arm bends)
    "short"  shorter than SHORT of its own widths: stubs come and go with the outline
    "base"   moving the core's edge a little changes the length by more than DOUBT
`reach` is the straight distance from the core's centre to the tip, which needs no base.
Both are in pixels; src/scale_bar.py gives the nanometres per pixel of an image.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from skimage.graph import MCP_Geometric

CORES = 0.7, 0.8, 0.9   # core: opening of the mask with a disk of this fraction of the largest
                        # one. Arms are found outside the first, bases lie on the second, and
                        # the first and third tell how much a base depends on the choice
MIN_LENGTH = 1.0    # an arm sticks out by at least this many of its own widths ...
MIN_REACH = 0.5     # ... and by this fraction of the core radius
SHORT = 2.0         # flag "short": length below this many widths
DOUBT = 0.15        # flag "base": the cores disagree by more than this fraction of the length
BENT = 0.04         # flag "bent": the centre line is this much longer than the straight line ...
OUTSIDE = 0.05      # ... or this fraction of the straight line is outside the mask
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


def straight(line: np.ndarray, half: float, mask: np.ndarray) -> np.ndarray | None:
    """Where `line`, continued straight, leaves the mask. None if the line has no direction."""
    behind = line[np.linalg.norm(line - line[-1], axis=1) <= 3 * half][0]
    step, end = line[-1] - behind, line[-1]
    if not step.any():
        return None
    step = 0.25 * step / np.linalg.norm(step)
    while mask[tuple(np.floor(end + step + 0.5).astype(int))]:
        end = end + step
    return end


def back(start: np.ndarray, step: np.ndarray, limit: float, mask: np.ndarray, core: np.ndarray) -> np.ndarray | None:
    """Where the walk from `start` in quarter `step`s enters `core`; None if it leaves the mask
    or gets farther than `limit` first."""
    for k in range(int(4 * limit) + 1):
        at = tuple(np.floor(start + 0.25 * k * step + 0.5).astype(int))
        if not mask[at]:
            return None
        if core[at]:
            return start + 0.25 * k * step
    return None


def measure(mask: np.ndarray) -> dict | None:
    """Core and arms in pixels of `mask`, as (x, y); None for an empty mask.

    {"center", "radius", "arms": [{"base", "tip", "length", "width", "reach", "angle",
    "gap", "flag"}]}: `angle` is the direction in degrees, `gap` the angle to the next
    arm, `flag` says why a length is doubtful
    ("" if nothing does). Arms are sorted by angle.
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
    if not crop.any():                                  # too thin to survive the reduction
        return None
    m = np.pad(crop, 1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    small = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] < MIN_PIECE * m.sum()]
    m = (m > 0) & ~np.isin(labels, small)
    pieces = n - 1 - len(small)

    depth = distance_transform_edt(m)
    center = np.unravel_index(depth.argmax(), m.shape)
    radius = depth[center]
    cores = []
    for part in CORES:
        core = m & (distance_transform_edt(depth < part * radius) < part * radius)
        parts = cv2.connectedComponents(core.astype(np.uint8))[1]
        cores.append(parts == parts[center])
    core = cores[0]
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
        line = to_outline(path.astype(float), np.median(half), m)
        length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
        width = 2 * np.median(half[len(half) // 5: max(len(half) * 4 // 5, 1)]) - 0.5
        if length < MIN_LENGTH * width:
            continue
        # One straight line: from the tip through the start of the centre line and on to the core, at
        # most one core radius farther (the foot may be hidden under another arm).
        start, tip = line[0], line[-1]
        chord = np.linalg.norm(tip - start)
        step = (start - tip) / chord
        near, base, far = (back(start, step, radius, m, c) for c in cores)
        near, far = start if near is None else near, start + radius * step if far is None else far
        base = start if base is None else base
        on_line = base + np.linspace(0, 1, 50)[:, None] * (tip - base)
        off = 1 - m[tuple(np.floor(on_line + 0.5).astype(int).T)].mean()
        flag = ("bent" if length > (1 + BENT) * chord or off > OUTSIDE else
                "short" if np.linalg.norm(tip - base) < SHORT * width else
                "base" if np.linalg.norm(far - near) > DOUBT * np.linalg.norm(tip - base) else "")
        arms.append((base, tip, width, flag))

    def out(p):
        return [float((p[1] - 0.5) / scale + x0 - 0.5), float((p[0] - 0.5) / scale + y0 - 0.5)]

    result, (middle_x, middle_y) = [], out(center)
    for base, tip, width, flag in arms:
        (bx, by), (tx, ty) = base, tip = out(base), out(tip)
        cut = min(tx, ty) < 2 or tx > mask.shape[1] - 3 or ty > mask.shape[0] - 3
        result.append(dict(base=base, tip=tip, length=float(np.hypot(tx - bx, ty - by)), width=float(width / scale),
                           reach=float(np.hypot(tx - middle_x, ty - middle_y)),
                           angle=float(np.degrees(np.arctan2(ty - by, tx - bx)) % 360),
                           flag="cut" if cut else flag))
    result.sort(key=lambda a: a["angle"])
    for a, b in zip(result, result[1:] + result[:1]):
        a["gap"] = (b["angle"] - a["angle"]) % 360 or 360.0
    return dict(center=out(center), radius=float((radius - 0.5) / scale), arms=result)
