"""Step 4: noise each composite, then let Qwen-Image-2.1 denoise it (SDEdit).

The pipeline starts from pure noise by default. Here it starts from the composite's
latent mixed with noise, x = (1 - s) * latent + s * noise, and only runs the part of
the noise schedule below s. Style references go in as ordinary condition images.
s = 0 only passes the composite through the VAE, as a control.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

PROMPT = ("A grayscale transmission electron microscopy image of gold nanostars. Match the grain, blur and "
          "contrast of the reference images. Do not move, add or remove any particle.")


def schedule(strength, steps):
    """Sigmas from `strength` down to 0.02, about `steps` for a full run."""
    n = max(4, round(steps * strength))
    return np.linspace(strength, 0.02, n).tolist()


def style_crops(folder, coco_boxes, n, size, rng):
    """Native-resolution crops centred on a star, so the grain is not rescaled."""
    files = sorted((folder / "styles").glob("*.png"))
    crops = []
    for i in rng.permutation(len(files))[:n]:
        grey = cv2.imread(str(files[i]), 0)
        boxes = coco_boxes[files[i].stem + ".jpg"]
        x, y, w, h = boxes[rng.integers(len(boxes))]
        x0 = int(np.clip(x + w / 2 - size / 2, 0, grey.shape[1] - size))
        y0 = int(np.clip(y + h / 2 - size / 2, 0, grey.shape[0] - size))
        crops.append(Image.fromarray(grey[y0:y0 + size, x0:x0 + size]).convert("RGB"))
    return crops


class Editor:
    def __init__(self, offload):
        self.offload = offload
        self.pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", torch_dtype=torch.bfloat16)
        # Our sigmas are final: switch off the resolution-dependent shift.
        self.pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            self.pipe.scheduler.config, use_dynamic_shifting=False, shift=1.0, shift_terminal=None)
        if offload:
            self.pipe.enable_model_cpu_offload()
            self.pipe.vae.enable_tiling(1024, 1024, 768, 768)
        else:
            self.pipe.to("cuda")

    @torch.no_grad()
    def __call__(self, image, refs, strength, steps, seed):
        pipe, (w, h) = self.pipe, image.size
        x = pipe.image_processor.preprocess(image.convert("RGBA"), width=w, height=h).unsqueeze(2)
        pipe.vae.to("cuda")
        clean = pipe._encode_vae_image(x.to("cuda", pipe.vae.dtype), None)
        if strength == 0:
            mean, std = (torch.tensor(v).view(1, -1, 1, 1, 1).to(clean) for v in
                         (pipe.vae.config.latents_mean, pipe.vae.config.latents_std))
            out = pipe.vae.decode(clean * std + mean, return_dict=False)[0][:, :, 0]
            return pipe.image_processor.postprocess(out)[0]
        if self.offload:
            pipe.vae.to("cpu")
            torch.cuda.empty_cache()
        generator = torch.Generator("cuda").manual_seed(seed)
        noise = randn_tensor(clean.shape, generator=generator, device=clean.device, dtype=clean.dtype)
        noisy = (1 - strength) * clean + strength * noise
        latents = pipe._pack_latents(noisy, 1, clean.shape[1], *clean.shape[-2:])
        return pipe(PROMPT, image=refs, latents=latents, sigmas=schedule(strength, steps),
                    width=w, height=h, generator=generator, use_kv_cache=not self.offload).images[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--step2", type=Path, required=True)
    p.add_argument("--composites", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--strengths", type=float, nargs="+", default=[0, 0.1, 0.2, 0.3, 0.4])
    p.add_argument("--inputs", nargs="+", default=["", "_smooth"], help="composite file suffixes")
    p.add_argument("--refs", type=int, default=3)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--offload", action="store_true", help="for GPUs under 40 GB")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    coco = json.loads((args.data / "annotations/train.json").read_text())
    names, boxes = {im["id"]: im["file_name"] for im in coco["images"]}, {}
    for a in coco["annotations"]:
        boxes.setdefault(names[a["image_id"]], []).append(a["bbox"])
    editor = Editor(args.offload)
    for info in json.loads((args.composites / "composites.json").read_text()):
        i = info["id"]
        refs = style_crops(args.step2, boxes, args.refs, 1024, np.random.default_rng(i))
        for suffix in args.inputs:
            image = Image.open(args.composites / f"{i}{suffix}.png")
            for s in args.strengths:
                result = editor(image, refs, s, args.steps, seed=i)
                result.convert("RGB").convert("L").save(args.out / f"{i}{suffix}_s{s:g}.png")
                print(f"{i}{suffix} strength {s:g} done", flush=True)


if __name__ == "__main__":
    main()
