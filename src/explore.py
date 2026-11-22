"""Stage 1: data exploration.

Subcommands (more are added as Stage 1 progresses):
    uv run python -m src.explore inventory
    uv run python -m src.explore grid
    uv run python -m src.explore leakage

All tables and figures go to outputs/explore/ (gitignored), never into a
notebook, so photos of real people never end up inside a committed file.
"""

import argparse
import math

import matplotlib

matplotlib.use("Agg")  # write files only; no GUI window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms as T

from src.config import CLASS_NAMES, COLORS, DATA_DIR, OUTPUT_DIR, get_device, set_seed

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)  # never hide columns behind "..."
pd.set_option("display.max_colwidth", 60)

EXPLORE_DIR = OUTPUT_DIR / "explore"
SPLITS = ["train", "validation", "test"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# EXIF tag 274 is "Orientation". 1 = stored upright; 3 = upside down;
# 6 / 8 = rotated 90 degrees (typical phone portrait shots); 2,4,5,7 = mirrored.
EXIF_ORIENTATION_TAG = 274


def build_inventory() -> pd.DataFrame:
    """One row per image file, with the properties we want to check."""
    rows = []
    for split in SPLITS:
        for cls in CLASS_NAMES:
            for path in sorted((DATA_DIR / split / cls).iterdir()):
                if path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue  # skips .DS_Store etc., same rule ImageFolder uses
                row = {
                    "split": split,
                    "class": cls,
                    "file": path.name,
                    "path": str(path.relative_to(DATA_DIR)),
                    "kb": path.stat().st_size / 1024,
                }
                try:
                    with Image.open(path) as img:
                        row.update(
                            width=img.width,  # raw stored pixels, before EXIF rotation
                            height=img.height,
                            mode=img.mode,
                            format=img.format,
                            exif_orientation=img.getexif().get(EXIF_ORIENTATION_TAG, 1),
                            readable=True,
                        )
                except (UnidentifiedImageError, OSError) as err:
                    row.update(readable=False, error=str(err))
                rows.append(row)

    df = pd.DataFrame(rows)
    # Displayed orientation: EXIF 5-8 swap width and height when displayed.
    swap = df["exif_orientation"].isin([5, 6, 7, 8])
    df["disp_w"] = df["width"].where(~swap, df["height"])
    df["disp_h"] = df["height"].where(~swap, df["width"])
    df["aspect"] = (df["disp_w"] / df["disp_h"]).round(2)  # >1 landscape, <1 portrait
    df["megapixels"] = (df["width"] * df["height"] / 1e6).round(2)
    return df


def report_inventory(df: pd.DataFrame) -> None:

    print("\n=== Image counts (rows = class, columns = split) ===")
    counts = pd.crosstab(df["class"], df["split"], margins=True, margins_name="total")
    print(counts[SPLITS + ["total"]])

    print("\n=== Share of each split per class (% of that split) ===")
    print((pd.crosstab(df["class"], df["split"], normalize="columns") * 100).round(1)[SPLITS])

    bad = df[~df["readable"]]
    print(f"\n=== Unreadable files: {len(bad)} ===")
    if len(bad):
        print(bad[["path", "error"]].to_string(index=False))

    ok = df[df["readable"]]
    print("\n=== Color mode and file format by class ===")
    print(pd.crosstab(ok["class"], [ok["format"], ok["mode"]]))

    print("\n=== EXIF orientation by class (1 = upright; 6/8 = needs 90-degree rotation) ===")
    print(pd.crosstab(ok["class"], ok["exif_orientation"]))

    print("\n=== Displayed size by class (median [min-max]) -- possible shortcut cues ===")
    def med_range(s: pd.Series) -> str:
        return f"{s.median():.0f} [{s.min():.0f}-{s.max():.0f}]"
    def med_range_2(s: pd.Series) -> str:
        return f"{s.median():.2f} [{s.min():.2f}-{s.max():.2f}]"
    summary = ok.groupby("class").agg(
        width=("disp_w", med_range),
        height=("disp_h", med_range),
        aspect=("aspect", med_range_2),
        megapixels=("megapixels", med_range_2),
        kb=("kb", med_range),
    )
    print(summary)

    EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
    out = EXPLORE_DIR / "inventory.csv"
    df.to_csv(out, index=False)
    print(f"\nFull per-image table saved to {out.relative_to(OUTPUT_DIR.parent)}")


SPLIT_COLORS = {"train": COLORS["blue"], "validation": COLORS["red"], "test": COLORS["yellow"]}


def save_class_grids(df: pd.DataFrame, n_cols: int = 6, thumb_px: int = 256) -> None:
    """One figure per class: every image, bordered by split color, true aspect ratio kept."""
    out_dir = EXPLORE_DIR / "grids"
    out_dir.mkdir(parents=True, exist_ok=True)

    for cls in CLASS_NAMES:
        sub = df[(df["class"] == cls) & df["readable"]].copy()
        # Order train -> validation -> test (an ordered factor, in R terms), then by filename.
        sub["split"] = pd.Categorical(sub["split"], categories=SPLITS, ordered=True)
        sub = sub.sort_values(["split", "file"])
        n_rows = math.ceil(len(sub) / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.4, n_rows * 2.7))
        axes = axes.ravel()

        for ax, (_, row) in zip(axes, sub.iterrows()):
            with Image.open(DATA_DIR / row["path"]) as img:
                img = img.convert("RGB")
                img.thumbnail((thumb_px, thumb_px))  # shrinks in place, keeps aspect ratio
                ax.imshow(img)
            color = SPLIT_COLORS[row["split"]]
            for spine in ax.spines.values():  # colored border = split
                spine.set_edgecolor(color)
                spine.set_linewidth(5)
            ax.set_xticks([])
            ax.set_yticks([])
            stem = row["file"].rsplit(".", 1)[0].replace("-cropped", "")
            ax.set_title(f"{stem}\n{row['split']} {row['width']}x{row['height']}", fontsize=8)

        for ax in axes[len(sub):]:  # blank out unused grid cells
            ax.axis("off")

        handles = [plt.Line2D([], [], color=c, linewidth=6, label=s) for s, c in SPLIT_COLORS.items()]
        fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False)
        fig.suptitle(f"{cls}: all {len(sub)} images", x=0.02, ha="left", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        out = out_dir / f"{cls}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f"saved {out.relative_to(OUTPUT_DIR.parent)}")


# ---------------------------------------------------------------------------
# Leakage check via embedding similarity
# ---------------------------------------------------------------------------
# DINOv2 is self-supervised: trained to map different crops/colorings of the
# *same* image to the same place. That makes it good at near-duplicate search.
# An ImageNet classifier (e.g. ResNet-50) would instead map all faces close
# together, since "person" is one category to it. Used only for this check.
LEAKAGE_BACKBONE = "vit_small_patch14_dinov2.lvd142m"
LEAKAGE_IMG_SIZE = 224  # DINOv2's default is 518; 224 is plenty here and faster


@torch.no_grad()
def embed_images(df: pd.DataFrame, augment: bool) -> np.ndarray:
    """Return an (n_images, d) array of L2-normalized embeddings.

    augment=False: the clean image.
    augment=True:  a flipped / cropped / color-shifted copy, used as the positive
                   control (what a genuine near-duplicate of each image looks like).
    """
    device = get_device()
    # num_classes=0 removes the classification head, so the model outputs the
    # pooled feature vector (the "embedding") instead of class scores.
    model = timm.create_model(LEAKAGE_BACKBONE, pretrained=True, num_classes=0,
                              img_size=LEAKAGE_IMG_SIZE).to(device).eval()

    # The normalization mean/std must match what the backbone saw in pretraining;
    # timm stores them with the model, so we read them instead of hard-coding.
    cfg = timm.data.resolve_data_config({}, model=model)
    normalize = T.Normalize(mean=cfg["mean"], std=cfg["std"])
    s = LEAKAGE_IMG_SIZE
    if augment:
        tf = T.Compose([
            T.RandomResizedCrop(s, scale=(0.7, 1.0)),  # keep 70-100% of the image
            T.RandomHorizontalFlip(p=1.0),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(), normalize,
        ])
    else:
        tf = T.Compose([T.Resize(s), T.CenterCrop(s), T.ToTensor(), normalize])

    feats = []
    for path in df["path"]:
        with Image.open(DATA_DIR / path) as img:
            x = tf(img.convert("RGB")).unsqueeze(0).to(device)  # add batch dim
        feats.append(model(x).cpu())
    emb = torch.cat(feats)
    # After L2 normalization, a dot product IS the cosine similarity.
    return torch.nn.functional.normalize(emb, dim=1).numpy()


def save_pair_gallery(df: pd.DataFrame, pairs: pd.DataFrame, title: str, out_name: str) -> None:
    """Side-by-side thumbnails of the most similar pairs, with split-colored borders."""
    if pairs.empty:
        return
    fig, axes = plt.subplots(len(pairs), 2, figsize=(5, 2.6 * len(pairs)), squeeze=False)
    for (ax_a, ax_b), (_, p) in zip(axes, pairs.iterrows()):
        for ax, idx in [(ax_a, p["i"]), (ax_b, p["j"])]:
            row = df.iloc[idx]
            with Image.open(DATA_DIR / row["path"]) as img:
                img = img.convert("RGB")
                img.thumbnail((256, 256))
                ax.imshow(img)
            for spine in ax.spines.values():
                spine.set_edgecolor(SPLIT_COLORS[row["split"]])
                spine.set_linewidth(5)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(row["path"].replace("-cropped", ""), fontsize=7)
        ax_a.set_ylabel(f"sim = {p['sim']:.3f}", fontsize=9)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    # Reserve a fixed ~0.5 inch band at the top for the suptitle so it can't
    # overlap the first row's captions, regardless of how many rows there are.
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    out = EXPLORE_DIR / out_name
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"saved {out.relative_to(OUTPUT_DIR.parent)}")


def leakage_check(df: pd.DataFrame, top_k: int = 12) -> None:
    set_seed()  # makes the random augmentations of the positive control repeatable
    df = df[df["readable"]].reset_index(drop=True)
    print(f"Embedding {len(df)} images with {LEAKAGE_BACKBONE} on {get_device()} "
          "(first run downloads ~90 MB of weights)...")
    emb = embed_images(df, augment=False)
    emb_aug = embed_images(df, augment=True)
    EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(EXPLORE_DIR / "embeddings_dinov2.npz", emb=emb, paths=df["path"].to_numpy())

    # Positive control: each image vs. its own augmented copy.
    pos_control = (emb * emb_aug).sum(axis=1)

    # All unique pairs (i < j) and their cosine similarity.
    sim = emb @ emb.T
    i, j = np.triu_indices(len(df), k=1)
    pairs = pd.DataFrame({"i": i, "j": j, "sim": sim[i, j]})
    split, cls = df["split"].to_numpy(), df["class"].to_numpy()
    pairs["cross_split"] = split[i] != split[j]
    pairs["same_class"] = cls[i] == cls[j]

    groups = {
        "positive control (image vs. its own augmented copy)": pd.Series(pos_control),
        "same class, different split": pairs.query("cross_split and same_class")["sim"],
        "different class (any split)": pairs.query("not same_class")["sim"],
    }

    print("\n=== Similarity distributions (cosine; 1 = identical direction) ===")
    summary = pd.DataFrame({name: s.describe(percentiles=[0.05, 0.5, 0.95]) for name, s in groups.items()}).T
    print(summary[["count", "5%", "50%", "95%", "max"]].round(3))

    # A pair is "suspect" if it is as similar as a typical known duplicate,
    # i.e. above the 5th percentile of the positive control.
    threshold = float(np.quantile(pos_control, 0.05))
    print(f"\nSuspect threshold = 5th percentile of positive control = {threshold:.3f}")

    def show(name: str, sub: pd.DataFrame) -> pd.DataFrame:
        top = sub.sort_values("sim", ascending=False).head(top_k)
        n_suspect = int((sub["sim"] >= threshold).sum())
        print(f"\n=== {name}: {n_suspect} pairs above threshold; top {len(top)} shown ===")
        view = pd.DataFrame({
            "sim": top["sim"].round(3).to_numpy(),
            "suspect": np.where(top["sim"] >= threshold, "<--", ""),
            "image_a": df["path"].iloc[top["i"]].to_numpy(),
            "image_b": df["path"].iloc[top["j"]].to_numpy(),
        })
        print(view.to_string(index=False))
        return top

    top_same = show("Same class, different split (classic leakage)",
                    pairs.query("cross_split and same_class"))
    top_diff = show("Different class (possible crops from one group photo)",
                    pairs.query("not same_class"))

    save_pair_gallery(df, top_same.head(8), "Most similar same-class pairs across splits",
                      "leakage_same_class.png")
    save_pair_gallery(df, top_diff.head(8), "Most similar different-class pairs",
                      "leakage_diff_class.png")

    # Histogram of the three distributions on a shared axis.
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(min(s.min() for s in groups.values()), 1, 50)
    for (name, s), color in zip(groups.items(), [COLORS["yellow"], COLORS["blue"], COLORS["red"]]):
        ax.hist(s, bins=bins, alpha=0.6, density=True, color=color, label=name)
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1, label="suspect threshold")
    ax.set_xlabel("cosine similarity")
    ax.set_ylabel("density")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = EXPLORE_DIR / "leakage_similarity_hist.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"saved {out.relative_to(OUTPUT_DIR.parent)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inventory", help="counts, sizes, color modes, EXIF orientation")
    sub.add_parser("grid", help="one image grid per class, all splits, saved as PNGs")
    sub.add_parser("leakage", help="near-duplicate search across splits via DINOv2 embeddings")
    args = parser.parse_args()

    if args.command == "inventory":
        report_inventory(build_inventory())
    elif args.command == "grid":
        save_class_grids(build_inventory())
    elif args.command == "leakage":
        leakage_check(build_inventory())


if __name__ == "__main__":
    main()
