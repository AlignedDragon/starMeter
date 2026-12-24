"""Prepare the annotator's click tool: encode every image once and export the click decoder.

The browser then only runs the small decoder. SAM 3's released click ("tracker") model is
combined with the image backbone of our fine-tuned checkpoint.

  python annotator/encode.py --ckpt models/2026-12-24/seeds_real_3 --images-dir data/trainable --out data/encoded

Writes <out>/decoder.onnx and one <image stem>.bin per image: 352 float32 channel scales,
then the 32x288x288, 64x144x144 and 256x72x72 feature maps as int8. Existing files are kept.
scales.json holds each image's nm per pixel, read from its scale bar (null if unsure).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from torch import nn
from transformers import Sam3Processor, Sam3TrackerModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scale_bar import read_file

SIZE = 1008
BACKBONE = "vision_encoder.backbone."


def load_tracker(ckpt: Path) -> Sam3TrackerModel:
    model, info = Sam3TrackerModel.from_pretrained("facebook/sam3", output_loading_info=True, dtype=torch.float32)
    assert not info["missing_keys"] and not info["mismatched_keys"], info
    with safe_open(ckpt / "model.safetensors", "pt") as f:
        weights = {k.removeprefix(BACKBONE): f.get_tensor(k).float() for k in f.keys() if k.startswith(BACKBONE)}
    model.vision_encoder.backbone.load_state_dict(weights)
    return model.eval()


class Decoder(nn.Module):
    """Clicks (in 1008 px input units) and an optional previous mask -> 4 candidate masks and their scores."""

    def __init__(self, tracker):
        super().__init__()
        self.prompt, self.mask = tracker.prompt_encoder, tracker.mask_decoder
        self.register_buffer("position", tracker.get_image_wide_positional_embeddings().detach())

    def forward(self, f0, f1, f2, points, labels, previous, has_previous):
        sparse, no_mask = self.prompt(input_points=points, input_labels=labels, input_boxes=None, input_masks=None)
        dense = has_previous * self.prompt.mask_embed(previous) + (1 - has_previous) * no_mask
        kept = {}

        def keep_all(masks, scores):                   # candidate choice happens in the browser
            kept["out"] = masks[0, 0], scores[0, 0]
            return masks[:, :, :1], scores[:, :, :1]

        self.mask._dynamic_multimask_via_stability = keep_all
        self.mask(image_embeddings=f2, image_positional_embeddings=self.position, sparse_prompt_embeddings=sparse,
                  dense_prompt_embeddings=dense, multimask_output=False, high_resolution_features=[f0, f1])
        return kept["out"]


def export(tracker, path: Path) -> None:
    f = [torch.zeros(1, 32, 288, 288), torch.zeros(1, 64, 144, 144), torch.zeros(1, 256, 72, 72)]
    example = (*f, torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, dtype=torch.int64),
               torch.zeros(1, 1, 288, 288), torch.zeros(1))
    names = ["f0", "f1", "f2", "points", "labels", "previous", "has_previous"]
    torch.onnx.export(Decoder(tracker).eval(), example, path, input_names=names, output_names=["masks", "scores"],
                      dynamic_axes={"points": {2: "n"}, "labels": {2: "n"}}, opset_version=17, dynamo=False)


def pack(features) -> bytes:
    scales, maps = [], []
    for f in features:
        f = f[0].float()
        scale = f.abs().amax((1, 2)).clamp(min=1e-6) / 127
        scales.append(scale)
        maps.append((f / scale[:, None, None]).round().to(torch.int8).cpu().numpy().tobytes())
    return torch.cat(scales).cpu().numpy().astype("<f4").tobytes() + b"".join(maps)


def unpack(data: bytes):
    scales = np.frombuffer(data, "<f4", 352)
    out, at, first = [], 352 * 4, 0
    for channels, side in ((32, 288), (64, 144), (256, 72)):
        n = channels * side * side
        maps = np.frombuffer(data, np.int8, n, at).reshape(channels, side, side)
        out.append(torch.from_numpy(maps * scales[first:first + channels, None, None])[None])
        at, first = at + n, first + channels
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in args.images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif"))
    (args.out / "scales.json").write_text(json.dumps({p.name: read_file(p)["nm_per_px"] for p in images}))

    tracker = load_tracker(args.ckpt)
    if not (args.out / "decoder.onnx").exists():
        export(tracker, args.out / "decoder.onnx")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tracker.to(device)
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    size = {"height": SIZE, "width": SIZE}
    for path in images:
        out = args.out / f"{path.stem}.bin"
        if out.exists():
            continue
        pixels = processor(images=[Image.open(path).convert("RGB")], size=size, return_tensors="pt")["pixel_values"]
        with torch.inference_mode():
            data = pack(tracker.get_image_embeddings(pixels.to(device)))
        part = out.with_suffix(".part")
        part.write_bytes(data)
        part.rename(out)
        print(out.name, flush=True)


if __name__ == "__main__":
    main()
