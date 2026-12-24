"""Fine-tune SAM 3's detector on nanostars with the same data pipeline as m2f_train.py.

The text encoder and image backbone stay frozen; the backbone is adapted with LoRA, and
the rest (feature pyramid, detector and mask decoder) is trained in full.
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from m2f_dataset import Mask2FormerDataset, m2f_collate
from sam3_model import ImageProcessor, Sam3Stars


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="facebook/sam3")
    ap.add_argument("--coco", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, help="input side, a multiple of 336 (default: as in the checkpoint)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--samples-per-epoch", type=int, default=600)
    ap.add_argument("--save-at", type=int, nargs="*", default=[], help="also keep these epochs in <out>/epoch_<n>")
    ap.add_argument("--decay", action="store_true", help="cosine decay of the learning rates to zero")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for seed_all in (random.seed, np.random.seed, torch.manual_seed):
        seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Sam3Stars(args.model, args.size)
    model.add_lora(args.lora_rank)
    model.to(device)
    model.save_memory()
    ds = Mask2FormerDataset(args.coco, args.images_dir, ImageProcessor(model), size=model.size)
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=m2f_collate,
                    sampler=RandomSampler(ds, num_samples=args.samples_per_epoch))
    backbone = model.sam.vision_encoder.backbone
    lora = [p for p in backbone.parameters() if p.requires_grad]
    rest = [p for n, p in model.sam.named_parameters() if p.requires_grad and not n.startswith("vision_encoder.backbone.")]
    print(f"trainable: LoRA {sum(p.numel() for p in lora) / 1e6:.1f} M, rest {sum(p.numel() for p in rest) / 1e6:.1f} M")
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lora_lr}, {"params": rest, "lr": args.lr}])
    steps = args.epochs * len(dl)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: (1 + math.cos(math.pi * step / steps)) / 2 if args.decay else 1.0)

    model.train()
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for step, batch in enumerate(dl, 1):
            with torch.autocast(device, torch.bfloat16):
                loss = model(batch["pixel_values"].to(device), mask_labels=[m.to(device) for m in batch["mask_labels"]])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            total += loss.item()
            if step % 25 == 0:
                print(f"epoch {epoch} step {step}/{len(dl)} loss {total / step:.3f}", flush=True)
        model.save(args.out)
        if epoch in args.save_at:
            model.save(args.out / f"epoch_{epoch}")
        print(f"epoch {epoch}: avg loss {total / len(dl):.4f}", flush=True)


if __name__ == "__main__":
    main()
