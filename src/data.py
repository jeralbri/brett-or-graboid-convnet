"""Datasets, transforms, and DataLoaders (Stage 2).

Run directly to sanity-check the pipeline and save a grid of augmented images:
    uv run python -m src.data
"""

import timm
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from src import config


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------
def get_data_config() -> dict:
    """Input size, interpolation, mean/std, and crop_pct the backbone was trained with.

    pretrained=False: we only need the metadata timm stores with the model name,
    not the weights, so nothing is downloaded here.
    """
    model = timm.create_model(config.BACKBONE, pretrained=False)
    return timm.data.resolve_model_data_config(model)


def build_transforms(data_cfg: dict, train: bool, variant: str = "original") -> T.Compose:
    """Training transform (random augmentation) or evaluation transform (deterministic).

    variant="faces": the images are already tight face crops, so training keeps
    80-100% of the area (not 60-100%) and evaluation resizes straight to 224
    without trimming the edges (crop_pct 1.0), so the forehead and chin survive.
    """
    size = data_cfg["input_size"][-1]  # 224
    interp = InterpolationMode(data_cfg["interpolation"])  # bicubic
    # Normalization: subtract the per-channel mean and divide by the std of the
    # backbone's pretraining images, so inputs are on the scale the weights expect.
    to_model_input = [T.ToTensor(), T.Normalize(mean=data_cfg["mean"], std=data_cfg["std"])]

    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=config.AUG_CROP_SCALE_FACES if variant == "faces" else config.AUG_CROP_SCALE,
                                ratio=config.AUG_CROP_RATIO,
                                interpolation=interp),
            T.RandomHorizontalFlip(p=config.AUG_HFLIP_P),
            T.ColorJitter(brightness=config.AUG_BRIGHTNESS, contrast=config.AUG_CONTRAST,
                          saturation=config.AUG_SATURATION),
            *to_model_input,
        ])

    # Evaluation: resize the short side to 224 / 0.875 = 256, then take the center
    # 224 x 224. Same output size for every image, so aspect ratio is not visible.
    crop_pct = 1.0 if variant == "faces" else data_cfg["crop_pct"]
    resize_to = int(size / crop_pct)
    return T.Compose([
        T.Resize(resize_to, interpolation=interp),
        T.CenterCrop(size),
        *to_model_input,
    ])


# ---------------------------------------------------------------------------
# Datasets and loaders
# ---------------------------------------------------------------------------
def _image_folder(root, transform) -> datasets.ImageFolder:
    ds = datasets.ImageFolder(root, transform=transform)
    # ImageFolder numbers classes by sorted folder name. If that ever disagrees
    # with config.CLASS_NAMES, every label in every report would be wrong.
    assert ds.classes == config.CLASS_NAMES, f"{root}: {ds.classes} != {config.CLASS_NAMES}"
    return ds


def build_datasets(include_test: bool = False, train_augment: bool = True,
                   variant: str = "original") -> dict[str, datasets.ImageFolder]:
    """Train (augmented) and validation (deterministic) datasets.

    train_augment=False gives the training images the evaluation transform
    instead, e.g. for the overfit-one-batch check, where the batch must stay fixed.

    The test set is held out until Stage 8. It is only built when a caller
    explicitly passes include_test=True, so it can't be used by accident.
    """
    data_cfg = get_data_config()
    root = config.data_root(variant)
    out = {
        "train": _image_folder(root / "train", build_transforms(data_cfg, train=train_augment, variant=variant)),
        "validation": _image_folder(root / "validation", build_transforms(data_cfg, train=False, variant=variant)),
    }
    if include_test:
        out["test"] = _image_folder(root / "test", build_transforms(data_cfg, train=False, variant=variant))
    return out


def build_dataloaders(include_test: bool = False, batch_size: int = config.BATCH_SIZE,
                      train_augment: bool = True) -> dict[str, DataLoader]:
    dsets = build_datasets(include_test, train_augment)
    return {name: make_loader(ds, shuffle=(name == "train"), batch_size=batch_size)
            for name, ds in dsets.items()}


def make_loader(ds, shuffle: bool, batch_size: int = config.BATCH_SIZE) -> DataLoader:
    """DataLoader with project defaults. shuffle=True for training, False for evaluation."""
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,  # reshuffle training data each epoch; keep eval order fixed
        num_workers=config.NUM_WORKERS,
        # A dedicated, seeded generator makes the shuffle order reproducible without
        # depending on whatever else has consumed the global random state.
        generator=torch.Generator().manual_seed(config.SEED) if shuffle else None,
        # drop_last=False: with 95 images, the last batch has 15. Keeping it
        # means every image is used each epoch.
    )


# ---------------------------------------------------------------------------
# Sanity checks and augmentation grid (run: uv run python -m src.data)
# ---------------------------------------------------------------------------
def denormalize(x: torch.Tensor, data_cfg: dict) -> torch.Tensor:
    """Undo Normalize so a tensor can be shown as an image (values back in [0, 1])."""
    mean = torch.tensor(data_cfg["mean"]).view(3, 1, 1)
    std = torch.tensor(data_cfg["std"]).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def save_augmentation_grid(n_aug: int = 5) -> None:
    """One row per class: original, the evaluation view, then n_aug training views."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    config.set_seed()
    data_cfg = get_data_config()
    train_tf = build_transforms(data_cfg, train=True)
    eval_tf = build_transforms(data_cfg, train=False)
    train_ds = datasets.ImageFolder(config.TRAIN_DIR)  # no transform: raw PIL images

    # First training image of each class, for a fixed, repeatable choice.
    first_idx = {}
    for i, (_, label) in enumerate(train_ds.samples):
        first_idx.setdefault(label, i)

    n_cols = 2 + n_aug
    fig, axes = plt.subplots(len(config.CLASS_NAMES), n_cols, figsize=(n_cols * 1.9, len(config.CLASS_NAMES) * 2.1))
    for row, (label, idx) in enumerate(sorted(first_idx.items())):
        path = train_ds.samples[idx][0]
        with Image.open(path) as img:
            img = img.convert("RGB")
            views = [("original", img), ("eval view", eval_tf(img))]
            views += [(f"train aug {k + 1}", train_tf(img)) for k in range(n_aug)]
        for col, (title, v) in enumerate(views):
            ax = axes[row, col]
            if isinstance(v, torch.Tensor):
                v = denormalize(v, data_cfg).permute(1, 2, 0).numpy()  # CHW -> HWC for imshow
            ax.imshow(v)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=9)
            if col == 0:
                ax.set_ylabel(config.CLASS_NAMES[label], fontsize=10)
    fig.suptitle("What the model sees: evaluation transform vs. random training augmentations",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_dir = config.OUTPUT_DIR / "pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "augmentation_grid.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"saved {out.relative_to(config.PROJECT_ROOT)}")


def main() -> None:
    config.set_seed()
    data_cfg = get_data_config()
    print(f"Backbone: {config.BACKBONE}")
    print(f"Data config from timm: {data_cfg}")

    loaders = build_dataloaders()
    print("\n=== Datasets ===")
    for name, loader in loaders.items():
        ds = loader.dataset
        counts = torch.bincount(torch.tensor(ds.targets), minlength=config.NUM_CLASSES).tolist()
        print(f"{name:<11} {len(ds):>3} images, {len(loader)} batches  per-class {dict(zip(ds.classes, counts))}")
    print(f"class_to_idx: {loaders['train'].dataset.class_to_idx}")

    print("\n=== One training batch ===")
    x, y = next(iter(loaders["train"]))
    print(f"images: shape {tuple(x.shape)}  dtype {x.dtype}   (batch, channels, height, width)")
    print(f"labels: shape {tuple(y.shape)}  values {y.tolist()}")
    # After normalization, each channel should be roughly centered near 0 with
    # spread near 1. Not exactly: our photos aren't ImageNet, and that's fine.
    print("per-channel mean:", [round(v, 2) for v in x.mean(dim=(0, 2, 3)).tolist()])
    print("per-channel std: ", [round(v, 2) for v in x.std(dim=(0, 2, 3)).tolist()])
    print(f"value range: [{x.min():.2f}, {x.max():.2f}]")

    print()
    save_augmentation_grid()


if __name__ == "__main__":
    main()
