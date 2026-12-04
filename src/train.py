"""Training loop, validation, and checkpointing (Stages 3-4).

    uv run python -m src.train --overfit-batch          # sanity check: memorize one batch
    uv run python -m src.train --tiny                   # smoke test: whole loop on a small subset
    uv run python -m src.train --run-name frozen-baseline                 # Stage 3
    uv run python -m src.train --finetune --run-name finetune-last-stage  # Stage 4
    uv run python -m src.train --finetune --init-from frozen-v2 --run-name finetune-v2

Each run writes to outputs/runs/<run-name>/:
    config.json   every setting used (the run log entry)
    history.csv   one row per epoch: train/validation loss and accuracy
    curves.png    loss and accuracy curves
    best.pt       model weights from the epoch with the lowest validation loss
"""

import argparse
import json
import math
import time
from datetime import datetime

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Subset

from src import config
from src.data import build_dataloaders, build_datasets, get_data_config, make_loader
from src.model import build_model, count_parameters, head_and_backbone_params

RUNS_DIR = config.OUTPUT_DIR / "runs"


# ---------------------------------------------------------------------------
# One pass over the data
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, loss_fn, optimizer, device) -> tuple[float, float]:
    """One pass over the training data, updating parameters after every batch.

    Returns (mean loss, accuracy) over the epoch. Because the parameters change
    during the epoch, these are averages over a moving model: early batches are
    scored by a worse model than late ones.
    """
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)  # mean over this batch

        optimizer.zero_grad()  # gradients accumulate by default; clear last batch's
        loss.backward()        # backpropagation
        optimizer.step()       # parameter update

        # Weight by batch size so the epoch mean is per image, not per batch
        # (the last batch is smaller).
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()  # no gradients needed: saves memory and time
def evaluate(model, loader, loss_fn, device) -> tuple[float, float]:
    """Mean loss and accuracy with fixed parameters (no updates)."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


# ---------------------------------------------------------------------------
# Full training run
# ---------------------------------------------------------------------------
def warn_if_data_changed(init_from_run: str, n_train: int, n_val: int, tiny: bool,
                         variant: str = "original") -> None:
    """Warn when fine-tuning starts from a run that was trained on different data.

    After adding images, an old Stage 3 checkpoint was fit (and early-stopped) on
    the old splits, so fine-tuning from it would mix two datasets. Compares image
    counts recorded in that run's config.json with the current splits.
    """
    cfg_path = RUNS_DIR / init_from_run / "config.json"
    if tiny or not cfg_path.exists():
        return
    old = json.loads(cfg_path.read_text())
    if old.get("data", "original") != variant:
        print(f"WARNING: {init_from_run} was trained on '{old.get('data', 'original')}' data, "
              f"but this run uses '{variant}'.\n")
    if (old.get("n_train"), old.get("n_val")) != (n_train, n_val):
        print(f"WARNING: {init_from_run} was trained on {old.get('n_train')} train / {old.get('n_val')} "
              f"validation images, but the data now has {n_train} / {n_val}.\n"
              f"         Retrain Stage 3 on the current data first, then pass --init-from <that run>.\n")


def fit(run_name: str, tiny: bool = False, finetune: bool = False,
        init_from_run: str = config.FT_INIT_FROM, variant: str = "original") -> None:
    """Stage 3 (finetune=False): train the head only, from a random head.
    Stage 4 (finetune=True): start from the best checkpoint of run `init_from_run`
    (a Stage 3 run), then train ConvNeXt's last stage + head with discriminative
    learning rates.
    """
    config.set_seed()
    device = config.get_device()
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    dsets = build_datasets(variant=variant)  # train (augmented) + validation; test is not built
    if tiny:
        # Smoke test: small, fixed random subsets, so the whole loop (training,
        # evaluation, checkpointing, logging, plotting) runs in seconds.
        g = torch.Generator().manual_seed(config.SEED)
        dsets = {name: Subset(ds, torch.randperm(len(ds), generator=g)[:n].tolist())
                 for (name, ds), n in zip(dsets.items(), [32, 16])}
    train_loader = make_loader(dsets["train"], shuffle=True)
    val_loader = make_loader(dsets["validation"], shuffle=False)
    max_epochs = 2 if tiny else config.MAX_EPOCHS

    if finetune:
        init_from = RUNS_DIR / init_from_run / "best.pt"
        if not init_from.exists():
            raise FileNotFoundError(f"{init_from} not found: run Stage 3 first "
                                    f"(--run-name {init_from_run})")
        warn_if_data_changed(init_from_run, len(dsets["train"]), len(dsets["validation"]), tiny, variant)
        model = build_model(trainable="last_stage", init_from=init_from)
        head_lr, backbone_lr, wd = config.FT_HEAD_LR, config.FT_BACKBONE_LR, config.FT_WEIGHT_DECAY
        stage = "4: fine-tune ConvNeXt stage 3 + head, from Stage 3 checkpoint"
    else:
        init_from = None
        model = build_model(trainable="head")
        head_lr, backbone_lr, wd = config.HEAD_LR, None, config.HEAD_WEIGHT_DECAY
        stage = "3: frozen backbone, linear head"
    model = model.to(device)
    trainable, total = count_parameters(model)
    loss_fn = nn.CrossEntropyLoss()

    # Parameter groups: AdamW applies each group's own learning rate. In Stage 3
    # the backbone group is empty, so this is the same as a single-group optimizer.
    head_params, backbone_params = head_and_backbone_params(model)
    groups = [{"params": head_params, "lr": head_lr, "name": "head"}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr, "name": "backbone"})
    optimizer = torch.optim.AdamW(groups, weight_decay=wd)

    settings = {
        "run_name": run_name, "started": datetime.now().isoformat(timespec="seconds"),
        "stage": stage, "backbone": config.BACKBONE, "data": variant,
        "init_from": str(init_from.relative_to(config.PROJECT_ROOT)) if init_from else None,
        "trainable_params": trainable, "device": str(device), "seed": config.SEED,
        "n_train": len(dsets["train"]), "n_val": len(dsets["validation"]), "tiny": tiny,
        "batch_size": config.BATCH_SIZE, "optimizer": "AdamW", "head_lr": head_lr,
        "backbone_lr": backbone_lr, "weight_decay": wd, "max_epochs": max_epochs,
        "early_stop_patience": config.EARLY_STOP_PATIENCE,
        "aug": {"crop_scale": config.AUG_CROP_SCALE_FACES if variant == "faces" else config.AUG_CROP_SCALE,
                "crop_ratio": config.AUG_CROP_RATIO,
                "eval_crop_pct": 1.0 if variant == "faces" else get_data_config()["crop_pct"],
                "hflip_p": config.AUG_HFLIP_P, "brightness": config.AUG_BRIGHTNESS,
                "contrast": config.AUG_CONTRAST, "saturation": config.AUG_SATURATION},
    }
    (run_dir / "config.json").write_text(json.dumps(settings, indent=2))

    print(f"Run: {run_name}  ->  {run_dir.relative_to(config.PROJECT_ROOT)}")
    print(f"Stage {stage}   data: {variant}")
    if init_from:
        print(f"Initialized from {settings['init_from']}")
    print(f"Device {device}; {trainable:,} trainable parameters; "
          f"{len(dsets['train'])} train / {len(dsets['validation'])} validation images")
    print("Learning rates: " + ", ".join(f"{g['name']} {g['lr']:g} "
                                          f"({sum(p.numel() for p in g['params']):,} params)" for g in groups))
    print(f"Reference: loss of a uniform guess = ln({config.NUM_CLASSES}) = {math.log(config.NUM_CLASSES):.3f}\n")

    # Baseline row (epoch 0): the untrained head, evaluated before any update.
    tr0 = evaluate(model, train_loader, loss_fn, device)
    va0 = evaluate(model, val_loader, loss_fn, device)
    history = [{"epoch": 0, "train_loss": tr0[0], "train_acc": tr0[1],
                "val_loss": va0[0], "val_acc": va0[1], "seconds": 0.0}]

    header = f"{'epoch':>5} {'train_loss':>10} {'train_acc':>9} {'val_loss':>9} {'val_acc':>8} {'sec':>5}"
    print(header)
    print(f"{0:>5} {tr0[0]:>10.4f} {tr0[1]:>9.3f} {va0[0]:>9.4f} {va0[1]:>8.3f} {'':>5}  "
          f"({'starting checkpoint' if init_from else 'untrained'})")

    def save_checkpoint(epoch: int, val_loss: float, val_acc: float) -> None:
        torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_loss": val_loss,
                    "val_acc": val_acc, "settings": settings}, run_dir / "best.pt")

    # The starting model (epoch 0) is a candidate too. In Stage 4 it is Stage 3's
    # best model; if fine-tuning never beats it, best.pt must stay at epoch 0,
    # not silently become a worse epoch-1 model.
    best_val_loss, best_epoch, epochs_since_best = va0[0], 0, 0
    save_checkpoint(0, va0[0], va0[1])
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        secs = time.time() - t0
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "seconds": secs})

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss, best_epoch, epochs_since_best = val_loss, epoch, 0
            save_checkpoint(epoch, val_loss, val_acc)
        else:
            epochs_since_best += 1

        print(f"{epoch:>5} {train_loss:>10.4f} {train_acc:>9.3f} {val_loss:>9.4f} {val_acc:>8.3f} "
              f"{secs:>5.1f}{'  * saved' if improved else ''}")

        if epochs_since_best >= config.EARLY_STOP_PATIENCE:
            print(f"\nEarly stop: no validation-loss improvement for {config.EARLY_STOP_PATIENCE} epochs.")
            break

    hist = pd.DataFrame(history)
    hist.to_csv(run_dir / "history.csv", index=False)
    best = hist.loc[hist["epoch"] == best_epoch].iloc[0]
    print(f"\nBest epoch {best_epoch}: val_loss {best['val_loss']:.4f}, val_acc {best['val_acc']:.3f} "
          f"({round(best['val_acc'] * settings['n_val'])}/{settings['n_val']} correct)")
    save_curves(hist, best_epoch, run_dir, run_name)


def save_curves(hist: pd.DataFrame, best_epoch: int, run_dir, run_name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, ylabel in [(ax_loss, "loss", "cross-entropy loss"), (ax_acc, "acc", "accuracy")]:
        ax.plot(hist["epoch"], hist[f"train_{metric}"], color=config.COLORS["blue"], marker="o",
                markersize=3, label="train (augmented, moving model)")
        ax.plot(hist["epoch"], hist[f"val_{metric}"], color=config.COLORS["red"], marker="o",
                markersize=3, label="validation")
        ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, label=f"best epoch ({best_epoch})")
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    ax_loss.axhline(math.log(config.NUM_CLASSES), color=config.COLORS["yellow"], linewidth=2,
                    label="uniform guess, ln 6")
    ax_acc.set_ylim(0, 1.02)
    ax_loss.legend(frameon=False, fontsize=8)
    fig.suptitle(run_name, fontweight="bold")
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=110)
    plt.close(fig)
    print(f"saved {(run_dir / 'curves.png').relative_to(config.PROJECT_ROOT)}")


# ---------------------------------------------------------------------------
# Sanity check: overfit a single batch
# ---------------------------------------------------------------------------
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

    model = build_model(trainable="head").to(device)
    trainable, total = count_parameters(model)
    print(f"Device: {device}.  Trainable parameters: {trainable:,} of {total:,}")
    print(f"Batch: {len(y)} images, labels {y.tolist()}")

    # Cross-entropy = negative multinomial log-likelihood, averaged over the batch.
    # nn.CrossEntropyLoss applies log-softmax itself, so the model outputs raw
    # logits; adding our own softmax first would be a (common) double-softmax bug.
    loss_fn = nn.CrossEntropyLoss()
    # weight_decay=0: no penalty, because the question here is whether the
    # model CAN fit, not whether it generalizes.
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
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    frozen_changed = not torch.equal(frozen_before, model.stem[0].weight)
    head_changed = not torch.equal(head_before, model.get_classifier().weight)
    print(f"\nBackbone weights changed: {frozen_changed}  (should be False)")
    print(f"Head weights changed:     {head_changed}  (should be True)")
    print(f"Head weight norm: {model.get_classifier().weight.norm().item():.2f} "
          "(grows without bound under separation if training continues)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overfit-batch", action="store_true", help="sanity check: memorize one fixed batch")
    mode.add_argument("--tiny", action="store_true", help="smoke test: 2 epochs on 32 train / 16 val images")
    parser.add_argument("--finetune", action="store_true",
                        help="Stage 4: unfreeze ConvNeXt's last stage, starting from a Stage 3 run")
    parser.add_argument("--init-from", default=config.FT_INIT_FROM, metavar="RUN",
                        help=f"Stage 3 run to start fine-tuning from (default: {config.FT_INIT_FROM})")
    parser.add_argument("--data", choices=config.DATA_VARIANTS, default="original",
                        help="'faces' = images cropped to the largest face (build with: python -m src.faces build)")
    parser.add_argument("--run-name", default=None, help="folder name under outputs/runs/")
    args = parser.parse_args()

    if args.init_from != config.FT_INIT_FROM and not args.finetune:
        parser.error("--init-from only applies with --finetune")
    if args.overfit_batch:
        overfit_one_batch()
        return
    default_name = "tiny-smoke" if args.tiny else datetime.now().strftime("run-%Y%m%d-%H%M%S")
    if args.tiny and args.finetune:
        default_name = "tiny-smoke-finetune"
    fit(args.run_name or default_name, tiny=args.tiny, finetune=args.finetune,
        init_from_run=args.init_from, variant=args.data)


if __name__ == "__main__":
    main()
