"""Pretrained backbone and classification head (Stages 3-4).

Run directly to inspect the model (downloads ~110 MB of weights the first time):
    uv run python -m src.model
"""

import timm
import torch.nn as nn

from src import config


def build_model(freeze_backbone: bool = True, pretrained: bool = True) -> nn.Module:
    """ConvNeXt-Tiny with a new 6-class linear head.

    timm.create_model(..., num_classes=6) keeps every pretrained layer and replaces
    only the final Linear(768 -> 1000 ImageNet classes) with a freshly initialized
    Linear(768 -> 6). The rest of ConvNeXt's head (global average pooling, then a
    LayerNorm) stays pretrained, so the 768-dim vector entering the new layer is
    the same embedding the backbone was trained to produce.

    freeze_backbone=True: only that new Linear layer trains (Stage 3). The model
    is then exactly multinomial logistic regression on fixed 768-dim embeddings:
        logits = W @ embedding + b,  W: 6 x 768,  b: 6
        P(class k) = softmax(logits)_k
    """
    model = timm.create_model(config.BACKBONE, pretrained=pretrained, num_classes=config.NUM_CLASSES)

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False  # no gradients computed, so the optimizer can't change them
        for p in model.get_classifier().parameters():  # the new Linear(768 -> 6)
            p.requires_grad = True
    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main() -> None:
    model = build_model(freeze_backbone=True)
    trainable, total = count_parameters(model)
    print(f"Backbone: {config.BACKBONE}")
    print(f"Embedding size: {model.num_features}")
    print(f"Head: {model.get_classifier()}")
    print(f"Trainable parameters: {trainable:,} of {total:,} ({trainable / total:.3%})")
    print("Trainable tensors:")
    for name, p in model.named_parameters():
        if p.requires_grad:
            print(f"  {name:<12} {tuple(p.shape)}")


if __name__ == "__main__":
    main()
