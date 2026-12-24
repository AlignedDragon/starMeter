"""Fine-tune Mask2Former on the nanostar COCO dataset (single class).

Mask2Former predicts instance masks end-to-end, so unlike the two-stage SAM
pipeline there is no separate centroid model. We start from a COCO-instance
checkpoint and reset the classification head to a single class (`nanostar`).
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm
from transformers import Mask2FormerImageProcessor

from m2f_dataset import Mask2FormerDataset, m2f_collate
from m2f_denoise import Mask2FormerDN

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="facebook/mask2former-swin-tiny-coco-instance")
    ap.add_argument("--coco", type=Path, default=REPO / "data/annotations/train.json")
    ap.add_argument("--images-dir", type=Path, default=REPO / "data/images")
    ap.add_argument("--out", type=Path, default=REPO / "checkpoints/mask2former-nanostar")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=1024,
                    help="downscale the full image to size² (no tiling)")
    ap.add_argument("--samples-per-epoch", type=int, default=600)
    ap.add_argument("--dn", action="store_true",
                    help="enable mask-denoising training (see docs/mask_denoising.md)")
    ap.add_argument("--lambda-p", type=float, default=0.2,
                    help="fraction of GT mask pixels flipped to build noised dn masks")
    ap.add_argument("--keep-every", type=int, default=0,
                    help="also keep a checkpoint every N epochs in <out>/epoch_<n>")
    ap.add_argument("--decay", action="store_true", help="cosine decay of the learning rate to zero")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for seed_all in (random.seed, np.random.seed, torch.manual_seed):
        seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = Mask2FormerImageProcessor.from_pretrained(args.model)
    # Force the processor to keep images square at the chosen resolution. Use
    # height/width (exact resize); shortest_edge==longest_edge is rejected for
    # square inputs ("max_size must be strictly greater than ... smaller edge").
    processor.size = {"height": args.size, "width": args.size}
    processor.do_resize = True

    model = Mask2FormerDN.from_pretrained(
        args.model,
        id2label={0: "nanostar"},
        label2id={"nanostar": 0},
        ignore_mismatched_sizes=True,
    ).to(device)

    ds = Mask2FormerDataset(
        args.coco, args.images_dir, processor,
        size=args.size,
        dn_lambda=args.lambda_p if args.dn else 0.0,
    )
    dl = DataLoader(
        ds, batch_size=args.batch_size,
        # Draw from all crops, so no image is left out when an epoch is shorter.
        sampler=RandomSampler(ds, replacement=args.samples_per_epoch > len(ds),
                              num_samples=args.samples_per_epoch),
        num_workers=args.num_workers, collate_fn=m2f_collate,
        pin_memory=device == "cuda",
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = args.epochs * len(dl)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: (1 + math.cos(math.pi * step / steps)) / 2 if args.decay else 1.0)

    def save(out: Path) -> None:
        # Strip the training-only dn params so the checkpoint is a plain
        # Mask2Former that m2f_pipeline.py loads unchanged.
        out.mkdir(parents=True, exist_ok=True)
        model.export_base().save_pretrained(out)
        processor.save_pretrained(out)

    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        pbar = tqdm(dl, desc=f"epoch {epoch + 1}/{args.epochs}")
        for batch in pbar:
            out = model(
                pixel_values=batch["pixel_values"].to(device),
                pixel_mask=batch["pixel_mask"].to(device),
                mask_labels=[m.to(device) for m in batch["mask_labels"]],
                class_labels=[c.to(device) for c in batch["class_labels"]],
                dn_masks=([d.to(device) for d in batch["dn_masks"]]
                          if args.dn else None),
            )
            loss = out.loss
            opt.zero_grad(); loss.backward(); opt.step(); schedule.step()
            total += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        # Save after every epoch so a long unattended run that times out or
        # crashes still leaves the latest usable checkpoint in args.out.
        save(args.out)
        if args.keep_every and (epoch + 1) % args.keep_every == 0:
            save(args.out / f"epoch_{epoch + 1}")
        print(f"epoch {epoch + 1}: avg loss {total / len(dl):.4f}  (saved -> {args.out})")

    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
