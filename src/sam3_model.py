"""SAM 3's text-prompted detector with Mask2Former-style outputs and loss.

Every query gives one mask and one score, so stars may overlap. The score is
sigmoid(query) * sigmoid(presence), written as two-class logits [logit, 0] so that
m2f_pipeline.overlapping_instances and the Mask2Former loss work unchanged.
"""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import Mask2FormerConfig, Sam3Config, Sam3Model, Sam3Processor
from transformers.models.mask2former.modeling_mask2former import Mask2FormerLoss

PROMPT = "star"      # SAM 3 does not know "nanostar"
BOX_WEIGHT = 5.0


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update, zero at the start."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


class ImageProcessor:
    """Turns PIL images into SAM 3 inputs with the call signature the dataset expects."""

    def __init__(self, model):
        self.processor, self.size = model.processor, model.size

    def __call__(self, images, return_tensors="pt", **_):
        size = {"height": self.size, "width": self.size}
        pixels = self.processor(images=images, size=size, return_tensors=return_tensors)["pixel_values"]
        return SimpleBatch(pixel_values=pixels, pixel_mask=torch.ones_like(pixels[:, 0], dtype=torch.long))


class SimpleBatch(dict):
    def to(self, device):
        return SimpleBatch({k: v.to(device) for k, v in self.items()})


class Sam3Stars(nn.Module):
    """`size` is the input side in pixels; by default the one the checkpoint was trained with."""

    def __init__(self, path="facebook/sam3", size=None):
        super().__init__()
        config = Sam3Config.from_pretrained(path)
        config.image_size = self.size = size or config.image_size
        self.sam = Sam3Model.from_pretrained(path, config=config)
        self.processor = Sam3Processor.from_pretrained(path)
        self.sam.text_encoder.requires_grad_(False)
        text = self.processor(text=PROMPT, return_tensors="pt")
        self.register_buffer("input_ids", text["input_ids"])
        self.register_buffer("attention_mask", text["attention_mask"])
        config = Mask2FormerConfig(num_labels=1)
        self.weights = {"loss_cross_entropy": config.class_weight, "loss_mask": config.mask_weight,
                        "loss_dice": config.dice_weight}
        self.loss = Mask2FormerLoss(config, self.weights)

    def add_lora(self, rank):
        """Freeze the image backbone and train low-rank updates of its attention and MLP layers."""
        backbone = self.sam.vision_encoder.backbone.requires_grad_(False)
        for layer in backbone.layers:
            for block, names in ((layer.attention, ("q_proj", "k_proj", "v_proj", "o_proj")), (layer.mlp, ("fc1", "fc2"))):
                for name in names:
                    setattr(block, name, LoRALinear(getattr(block, name), rank))

    def merged_state(self):
        """Weights of the plain SAM 3 model, with the LoRA updates added in."""
        state = self.sam.state_dict()
        for name, module in self.sam.named_modules():
            if isinstance(module, LoRALinear):
                update = module.up.weight @ module.down.weight
                state[f"{name}.weight"] = state.pop(f"{name}.base.weight") + update.detach()
                state[f"{name}.bias"] = state.pop(f"{name}.base.bias")
                del state[f"{name}.up.weight"], state[f"{name}.down.weight"]
        return state

    def save_memory(self):
        """Recompute the backbone's activations in the backward pass instead of storing them."""
        for layer in self.sam.vision_encoder.backbone.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)

    def save(self, out):
        self.sam.save_pretrained(out, state_dict=self.merged_state())
        self.processor.save_pretrained(out)

    def forward(self, pixel_values, pixel_mask=None, mask_labels=None):
        n = len(pixel_values)
        out = self.sam(pixel_values=pixel_values, input_ids=self.input_ids.expand(n, -1),
                       attention_mask=self.attention_mask.expand(n, -1))
        masks, logits, presence = out.pred_masks.float(), out.pred_logits.float(), out.presence_logits.float().view(n, 1)
        if mask_labels is not None:
            with torch.autocast(pixel_values.device.type, enabled=False):
                return self.training_loss(masks, logits, presence, out.pred_boxes.float(), mask_labels)
        # log-odds of the product of the two probabilities
        log_p = F.logsigmoid(logits) + F.logsigmoid(presence)
        logits = log_p - torch.log1p(-log_p.exp().clamp(max=1 - 1e-6))
        return SimpleNamespace(class_queries_logits=torch.stack([logits, torch.zeros_like(logits)], -1),
                               masks_queries_logits=masks)

    def training_loss(self, masks, logits, presence, boxes, mask_labels):
        classes = [torch.zeros(len(m), dtype=torch.long, device=m.device) for m in mask_labels]
        two_class = torch.stack([logits, torch.zeros_like(logits)], -1)
        pairs = self.loss.matcher(masks, two_class, mask_labels, classes)
        count = self.loss.get_num_masks(classes, device=masks.device)
        parts = {**self.loss.loss_masks(masks, mask_labels, pairs, count),
                 **self.loss.loss_labels(two_class, classes, pairs)}
        total = sum(self.weights[k] * v for k, v in parts.items())
        # Every training crop holds at least one star.
        total = total + F.binary_cross_entropy_with_logits(presence, torch.ones_like(presence))
        for b, (query, star) in enumerate(pairs):
            target = mask_boxes(mask_labels[b][star.to(masks.device)])
            total = total + BOX_WEIGHT * F.l1_loss(boxes[b][query.to(masks.device)], target, reduction="sum") / count
        return total


def mask_boxes(masks):
    """Normalised x0, y0, x1, y1 of each binary mask."""
    h, w = masks.shape[-2:]
    out = []
    for m in masks:
        ys, xs = torch.nonzero(m > 0.5, as_tuple=True)
        out.append(torch.stack([xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h]))
    return torch.stack(out)
