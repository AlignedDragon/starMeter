"""Read the burned-in scale bar: nanometres per pixel of an image, or None if unsure.

The bar is a long white rectangle with a black frame in the bottom band; its label
("100 nm") is white, black-framed text above it. Characters are matched against small
stored bitmaps, so a label with any other character, a second bar or no bar gives None
with a reason instead of a guess. The bar length is its white part (the 10 px frame on
each side is not counted; counting it would lower nm per pixel by 2.3%).

    python src/scale_bar.py --images data/images --out data/nm_per_px.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

BAND = 0.15                  # bottom part of the image searched for the bar
WHITE, BLACK = 250, 40       # grey levels of the overlay
GLYPHS = {"0": "3c6642c3c38181c3c342663c", "1": "030f3fe30303030303030303",     # 8 x 12 bitmaps
          "n": "9cfec3c3c3c3c3c3c3c3c3c3", "m": "b6ff99998981818181818181"}
UNITS = {"nm": 1.0}


def framed(white: np.ndarray, dark: np.ndarray, box, least: float = 0.5) -> bool:
    """Is the white part in `box` (x, y, w, h) surrounded by black? Skips one blurred edge pixel."""
    x, y, w, h = box
    area = slice(max(y - 3, 0), y + h + 3), slice(max(x - 3, 0), x + w + 3)
    ring = cv2.dilate(white[area], np.ones((5, 5), np.uint8)) > cv2.dilate(white[area], np.ones((3, 3), np.uint8))
    return dark[area][ring].mean() > least


def bitmap(part: np.ndarray) -> str:
    small = cv2.resize(part * 255, (8, 12), interpolation=cv2.INTER_AREA) > 127
    return np.packbits(small).tobytes().hex()


def char(part: np.ndarray) -> str:
    """The stored character that differs from `part` in under 10% of the bitmap, else '?'."""
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(bitmap(part)), np.uint8))
    for name, code in GLYPHS.items():
        if np.count_nonzero(bits != np.unpackbits(np.frombuffer(bytes.fromhex(code), np.uint8))) < 10:
            return name
    return "?"


def read(grey: np.ndarray) -> dict:
    """{"nm_per_px", "bar_px", "label", "reason"}; nm_per_px is None unless bar and label are clear."""
    band = grey[int(grey.shape[0] * (1 - BAND)):]
    white, dark = (band >= WHITE).astype(np.uint8), band <= BLACK
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    boxes = [stats[k, :4] for k in range(1, n) if stats[k, 4] >= 30]
    last = band.shape[1] - 1
    bars = [(x, y, w, h) for x, y, w, h in boxes if w >= 0.03 * last and w >= 8 * h and framed(white, dark, (x, y, w, h), 0.95)
            and white[y:y + h, x:x + w].mean() > 0.98
            and dark[y:y + h, [max(x - 3, 0), min(x + w + 2, last)]].all()]      # both ends are closed
    if len(bars) != 1:
        return dict(nm_per_px=None, bar_px=None, label="", reason=f"{len(bars)} bars found")
    bx, by, bw, bh = (int(v) for v in bars[0])
    # The label: every tall white part just above the bar. One without a frame is not text, so it reads as "?".
    text = sorted((b for b in boxes if by - 12 * bh <= b[1] and b[1] + b[3] <= by and b[3] >= 2 * bh
                   and bx - bh <= b[0] <= bx + bw), key=lambda b: b[0])
    label, last = "", None
    for x, y, w, h in text:
        if last is not None and x - last > 0.5 * h:
            label += " "
        label += char(white[y:y + h, x:x + w]) if framed(white, dark, (x, y, w, h)) else "?"
        last = x + w
    number, _, unit = label.partition(" ")
    if not number.isdigit() or number[0] == "0" or unit not in UNITS:
        return dict(nm_per_px=None, bar_px=bw, label=label, reason="label not read")
    return dict(nm_per_px=int(number) * UNITS[unit] / bw, bar_px=bw, label=label, reason="")


def read_file(path: Path) -> dict:
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return read(grey) if grey is not None else dict(nm_per_px=None, bar_px=None, label="", reason="not an image")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, required=True, help="folder of images")
    p.add_argument("--out", type=Path, required=True, help="JSON: file name -> scale")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    files = sorted(f for f in args.images.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
    with ProcessPoolExecutor(args.workers) as pool:
        scales = dict(zip((f.name for f in files), pool.map(read_file, files, chunksize=4)))
    args.out.write_text(json.dumps(scales, indent=1))
    unknown = [name for name, s in scales.items() if s["nm_per_px"] is None]
    print(f"{len(files) - len(unknown)} of {len(files)} scales read -> {args.out}")
    for name in unknown:
        print(f"  unknown: {name} ({scales[name]['reason']})")


if __name__ == "__main__":
    main()
