"""Training loop, validation, and checkpointing (Stages 3-4).

Modes so far:
    uv run python -m src.train --overfit-batch    # sanity check: memorize one batch
"""

import argparse
import math

import torch
import torch.nn as nn

from src import config
from src.data import build_dataloaders
from src.model import build_model, count_parameters


def overfit_one_batch() -> None:
    """Train the head on a single fixed batch until it memorizes it.

    Passing this proves the plumbing works: images line up with labels, the
    forward pass, loss, backward pass, and optimizer step all connect, and the
    parameters that should train actually do. It says nothing about generalization.
    """
    config.set_seed()
    device = config.get_device()

    # train_augment=False: the batch must be identical at every step. With
    # augmentation on, each step would see different crops of the same images.
    loader = build_dataloaders(train_augment=False)["train"]
    x, y = next(iter(loader))
    x, y = x.to(device), y.to(device)

    model = build_model(freeze_backbone=True).to(device)
    trainable, total = count_parameters(model)
    print(f"Device: {device}.  Trainable parameters: {trainable:,} of {total:,}")
    print(f"Batch: {len(y)} images, labels {y.tolist()}")

    # Cross-entropy = negative multinomial log-likelihood, averaged over the batch.
    # nn.CrossEntropyLoss applies log-softmax itself, so the model outputs raw
    # logits; adding our own softmax first would be a (common) double-softmax bug.
    loss_fn = nn.CrossEntropyLoss()
    # Only pass trainable parameters. weight_decay=0: no penalty, because the
    # question here is whether the model CAN fit, not whether it generalizes.
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=config.HEAD_LR, weight_decay=0.0
    )

    # Snapshot the frozen weights so we can prove they didn't change.
    frozen_before = model.stem[0].weight.detach().clone()
    head_before = model.get_classifier().weight.detach().clone()

    # model.train() vs model.eval() switches dropout/drop-path behavior. ConvNeXt
    # here has dropout 0 and LayerNorm (no running stats), so the two modes
    # compute the same thing; we use train() because this is training.
    model.train()
    print(f"\nExpected initial loss for a near-uniform guess: ln({config.NUM_CLASSES}) = "
          f"{math.log(config.NUM_CLASSES):.3f}")
    print(f"{'step':>5} {'loss':>8} {'batch acc':>10}")
    for step in range(config.OVERFIT_STEPS + 1):
        logits = model(x)                 # forward pass: (16, 6) raw scores
        loss = loss_fn(logits, y)
        if step % 10 == 0:
            acc = (logits.argmax(dim=1) == y).float().mean().item()
            print(f"{step:>5} {loss.item():>8.4f} {acc:>10.2f}")
        if step == config.OVERFIT_STEPS:
            break
        optimizer.zero_grad()             # gradients accumulate by default; clear them
        loss.backward()                   # backpropagation: d(loss)/d(parameter)
        optimizer.step()                  # update the trainable parameters

    frozen_changed = not torch.equal(frozen_before, model.stem[0].weight)
    head_changed = not torch.equal(head_before, model.get_classifier().weight)
    print(f"\nBackbone weights changed: {frozen_changed}  (should be False)")
    print(f"Head weights changed:     {head_changed}  (should be True)")
    print(f"Head weight norm: {model.get_classifier().weight.norm().item():.2f} "
          "(grows without bound under separation if training continues)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overfit-batch", action="store_true", help="sanity check: memorize one fixed batch")
    args = parser.parse_args()

    if args.overfit_batch:
        overfit_one_batch()
    else:
        parser.error("no mode given; the full training loop comes in the next step")


if __name__ == "__main__":
    main()
