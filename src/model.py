"""Pretrained backbone and classification head (Stages 3-4).

Run directly to inspect which parameters train in each mode:
    uv run python -m src.model
"""

from pathlib import Path

import timm
import torch
import torch.nn as nn

from src import config

# What trains in each mode. Everything else is frozen.
#   head:       only the new Linear(768 -> 6)                       (Stage 3)
#   last_stage: ConvNeXt stage 3 + head LayerNorm + head Linear     (Stage 4)
TRAINABLE_MODES = ("head", "last_stage")


def build_model(trainable: str = "head", pretrained: bool = True, init_from: Path | None = None) -> nn.Module:
    """ConvNeXt-Tiny with a new 6-class linear head.

    timm.create_model(..., num_classes=6) keeps every pretrained layer and replaces
    only the final Linear(768 -> 1000 ImageNet classes) with a freshly initialized
    Linear(768 -> 6). The rest of ConvNeXt's head (global average pooling, then a
    LayerNorm) stays pretrained, so the 768-dim vector entering the new layer is
    the same embedding the backbone was trained to produce.

    trainable="head": the model is exactly multinomial logistic regression on
    fixed 768-dim embeddings:
        logits = W @ embedding + b,  W: 6 x 768,  b: 6
        P(class k) = softmax(logits)_k

    init_from: a checkpoint (.pt) whose weights replace the starting weights,
    e.g. Stage 3's best model as the starting point for Stage 4.
    """
    if trainable not in TRAINABLE_MODES:
        raise ValueError(f"trainable must be one of {TRAINABLE_MODES}, got {trainable!r}")
    model = timm.create_model(config.BACKBONE, pretrained=pretrained, num_classes=config.NUM_CLASSES)

    if init_from is not None:
        ckpt = torch.load(init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])  # strict: every tensor must match

    for p in model.parameters():
        p.requires_grad = False  # freeze everything, then unfreeze by mode
    unfreeze = [model.get_classifier()]
    if trainable == "last_stage":
        unfreeze += [model.stages[3], model.head.norm]
    for module in unfreeze:
        for p in module.parameters():
            p.requires_grad = True
    return model


def head_and_backbone_params(model: nn.Module) -> tuple[list, list]:
    """Split trainable parameters into (head Linear, everything else trainable).

    Used to give the two groups different learning rates.
    """
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    head = [p for p in model.parameters() if p.requires_grad and id(p) in head_ids]
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    return head, backbone


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main() -> None:
    for mode in TRAINABLE_MODES:
        model = build_model(trainable=mode)
        trainable, total = count_parameters(model)
        head, backbone = head_and_backbone_params(model)
        print(f"\n=== trainable='{mode}' ===")
        print(f"Trainable parameters: {trainable:,} of {total:,} ({trainable / total:.3%})")
        print(f"  head Linear: {sum(p.numel() for p in head):,}   backbone: {sum(p.numel() for p in backbone):,}")
        print("Trainable modules:", sorted({n.rsplit('.', 1)[0].split('.blocks')[0]
                                            for n, p in model.named_parameters() if p.requires_grad}))


if __name__ == "__main__":
    main()
