"""Stage 1: data exploration.

Subcommands (more are added as Stage 1 progresses):
    uv run python -m src.explore inventory
    uv run python -m src.explore grid
    uv run python -m src.explore leakage
    uv run python -m src.explore shortcut
    uv run python -m src.explore faces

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


# ---------------------------------------------------------------------------
# Shortcut baseline: how well can we predict class WITHOUT looking at faces?
# ---------------------------------------------------------------------------
METADATA_FEATURES = ["log_aspect", "log_megapixels", "log_kb", "is_mpo"]
COLOR_FEATURES = ["mean_r", "mean_g", "mean_b", "mean_saturation", "brightness_sd"]


def add_shortcut_features(df: pd.DataFrame) -> pd.DataFrame:
    """Metadata features (no pixels) and global color statistics (pixels, but no faces)."""
    df = df[df["readable"]].copy()
    # Logs: these span ~2 orders of magnitude, and a ratio scale is more natural
    # (a 2x bigger image is "equally different" whether it's 0.1->0.2 MP or 2->4 MP).
    df["log_aspect"] = np.log(df["aspect"])
    df["log_megapixels"] = np.log(df["megapixels"])
    df["log_kb"] = np.log(df["kb"])
    df["is_mpo"] = (df["format"] == "MPO").astype(float)

    color_rows = []
    for path in df["path"]:
        with Image.open(DATA_DIR / path) as img:
            small = img.convert("RGB").resize((64, 64))  # global stats don't need detail
            rgb = np.asarray(small, dtype=float) / 255
            hsv = np.asarray(small.convert("HSV"), dtype=float) / 255
        color_rows.append({
            "mean_r": rgb[..., 0].mean(), "mean_g": rgb[..., 1].mean(), "mean_b": rgb[..., 2].mean(),
            "mean_saturation": hsv[..., 1].mean(),
            "brightness_sd": hsv[..., 2].std(),  # contrast
        })
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(color_rows)], axis=1)


def shortcut_baseline(df: pd.DataFrame) -> None:
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = add_shortcut_features(df)
    train, val = df[df["split"] == "train"], df[df["split"] == "validation"]
    pooled = df[df["split"].isin(["train", "validation"])]  # test set deliberately excluded

    def logistic():
        # Multinomial logistic regression (sklearn's default for >2 classes with lbfgs).
        # Standardizing first makes the L2 penalty (C=1, sklearn's default) treat all
        # features equally. We aren't tuning C: this is a measurement, not a model.
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))

    models = {
        "majority class": (DummyClassifier(strategy="most_frequent"), METADATA_FEATURES),
        "A: metadata only": (logistic(), METADATA_FEATURES),
        "B: metadata + color": (logistic(), METADATA_FEATURES + COLOR_FEATURES),
    }

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0)
    summary, recalls, preds = [], {}, {}
    for name, (model, feats) in models.items():
        cv_acc = cross_val_score(model, pooled[feats], pooled["class"], cv=cv)
        model.fit(train[feats], train["class"])
        pred = model.predict(val[feats])
        summary.append({
            "model": name,
            "val_acc (n=%d)" % len(val): accuracy_score(val["class"], pred),
            "cv_acc mean": cv_acc.mean(),
            "cv_acc sd": cv_acc.std(),
        })
        recalls[name] = recall_score(val["class"], pred, labels=CLASS_NAMES, average=None, zero_division=0)
        preds[name] = pred

    print(f"\n=== Predicting class WITHOUT faces (chance = {1 / len(CLASS_NAMES):.3f}) ===")
    print("val_acc: fit on train, scored on validation.")
    print("cv_acc:  repeated 5-fold CV on train+validation pooled (test excluded); steadier estimate.")
    print(pd.DataFrame(summary).set_index("model").round(3))

    print("\n=== Validation recall per class ===")
    print(pd.DataFrame(recalls, index=CLASS_NAMES).T.round(2))

    print("\n=== Model B confusion matrix on validation (rows = true, columns = predicted) ===")
    cm = confusion_matrix(val["class"], preds["B: metadata + color"], labels=CLASS_NAMES)
    print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES))

    # Coefficients of model B refit on train: which features drive which class?
    # Same reading as a multinomial GLM, except each class gets its own coefficient
    # vector (sklearn uses a symmetric parameterization instead of a reference class).
    model_b, feats_b = models["B: metadata + color"]
    coefs = pd.DataFrame(model_b[-1].coef_, index=model_b[-1].classes_, columns=feats_b)
    print("\n=== Model B coefficients (per standard deviation of each feature) ===")
    print(coefs.round(2))


# ---------------------------------------------------------------------------
# Face detection: flag images with 0 or 2+ faces, and partial faces at edges
# ---------------------------------------------------------------------------
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_PATH = OUTPUT_DIR / "models" / "face_detection_yunet_2023mar.onnx"
# YuNet's default is 0.9. We lower it to catch partial faces at crop edges, accepting
# more false positives because every flag gets reviewed by eye.
FACE_SCORE_THRESHOLD = 0.6
FACE_MAX_SIDE = 1024  # downscale huge images first (faster; faces stay well above min size)


def detect_faces(df: pd.DataFrame) -> pd.DataFrame:
    import urllib.request

    import cv2

    if not YUNET_PATH.exists():
        YUNET_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading YuNet face detector (~230 KB) to {YUNET_PATH.relative_to(OUTPUT_DIR.parent)}")
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)

    detector = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320),
                                         score_threshold=FACE_SCORE_THRESHOLD)
    rows = []
    for _, r in df[df["readable"]].iterrows():
        with Image.open(DATA_DIR / r["path"]) as img:
            img = img.convert("RGB")
            scale = min(1.0, FACE_MAX_SIDE / max(img.size))
            if scale < 1:
                img = img.resize((round(img.width * scale), round(img.height * scale)))
            bgr = np.asarray(img)[..., ::-1].copy()  # OpenCV expects BGR channel order
        h, w = bgr.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(bgr)
        faces = [] if faces is None else faces
        boxes = []
        for f in faces:
            x, y, bw, bh, score = f[0], f[1], f[2], f[3], f[14]
            margin = 0.02 * max(w, h)  # within 2% of an edge counts as "touching"
            boxes.append({
                "box": [float(v / scale) for v in (x, y, bw, bh)],  # in original pixels
                "score": float(score),
                "area_frac": float(bw * bh / (w * h)),
                "touches_edge": bool(x < margin or y < margin or x + bw > w - margin or y + bh > h - margin),
            })
        boxes.sort(key=lambda b: b["area_frac"], reverse=True)  # largest face first
        rows.append({"split": r["split"], "class": r["class"], "path": r["path"],
                     "n_faces": len(boxes), "faces": boxes})
    return pd.DataFrame(rows)


def face_check(df: pd.DataFrame) -> None:
    faces = detect_faces(df)
    friends = faces["class"] != "graboid"

    print(f"\n=== Faces detected per image (score >= {FACE_SCORE_THRESHOLD}) ===")
    print(pd.crosstab(faces["class"], faces["n_faces"].clip(upper=3).map(
        {0: "0", 1: "1", 2: "2", 3: "3+"})))

    # Flag reasons
    def reasons(r) -> str:
        out = []
        if r["class"] == "graboid":
            if r["n_faces"] > 0:
                out.append(f"face on graboid (score {r['faces'][0]['score']:.2f})")
            return "; ".join(out)
        if r["n_faces"] == 0:
            out.append("no face found")
        if r["n_faces"] >= 2:
            second = r["faces"][1]
            out.append(f"{r['n_faces']} faces; 2nd is {second['area_frac'] / r['faces'][0]['area_frac']:.0%} "
                       f"the size of the main one (score {second['score']:.2f})")
        if any(b["touches_edge"] for b in r["faces"][1:]):
            out.append("extra face at edge (partial person?)")
        return "; ".join(out)

    faces["flag"] = faces.apply(reasons, axis=1)
    flagged = faces[faces["flag"] != ""]
    print(f"\n=== Flagged images: {len(flagged)} ===")
    if len(flagged):
        print(flagged[["path", "flag"]].to_string(index=False))

    main_faces = faces[friends & (faces["n_faces"] >= 1)]
    frac = main_faces["faces"].map(lambda b: b[0]["area_frac"])
    print("\n=== Main face size as share of image area, friends only (median [min-max]) ===")
    print(frac.groupby(main_faces["class"]).agg(lambda s: f"{s.median():.2f} [{s.min():.2f}-{s.max():.2f}]"))

    faces.to_json(EXPLORE_DIR / "faces.json", orient="records", indent=1)
    save_face_gallery(flagged)


def save_face_gallery(flagged: pd.DataFrame, n_cols: int = 4) -> None:
    """Flagged images with detected boxes drawn (red = largest face, yellow = others)."""
    from matplotlib.patches import Rectangle

    if flagged.empty:
        return
    n_rows = math.ceil(len(flagged) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3.4), squeeze=False)
    axes = axes.ravel()
    for ax, (_, r) in zip(axes, flagged.iterrows()):
        with Image.open(DATA_DIR / r["path"]) as img:
            img = img.convert("RGB")
            ax.imshow(img)
        for k, b in enumerate(r["faces"]):
            x, y, bw, bh = b["box"]
            ax.add_patch(Rectangle((x, y), bw, bh, fill=False, linewidth=2.5,
                                   edgecolor=COLORS["red"] if k == 0 else COLORS["yellow"]))
            ax.text(x, y, f"{b['score']:.2f}", color="white", fontsize=7,
                    bbox=dict(facecolor="black", alpha=0.6, pad=1, linewidth=0))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{r['path'].replace('-cropped', '')}\n{r['flag']}", fontsize=7, wrap=True)
    for ax in axes[len(flagged):]:
        ax.axis("off")
    fig.tight_layout()
    out = EXPLORE_DIR / "faces_flagged.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"saved {out.relative_to(OUTPUT_DIR.parent)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inventory", help="counts, sizes, color modes, EXIF orientation")
    sub.add_parser("grid", help="one image grid per class, all splits, saved as PNGs")
    sub.add_parser("leakage", help="near-duplicate search across splits via DINOv2 embeddings")
    sub.add_parser("shortcut", help="predict class from metadata/color only (no faces)")
    sub.add_parser("faces", help="detect faces; flag images with 0 or 2+ faces")
    args = parser.parse_args()

    if args.command == "inventory":
        report_inventory(build_inventory())
    elif args.command == "grid":
        save_class_grids(build_inventory())
    elif args.command == "leakage":
        leakage_check(build_inventory())
    elif args.command == "shortcut":
        shortcut_baseline(build_inventory())
    elif args.command == "faces":
        EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
        face_check(build_inventory())


if __name__ == "__main__":
    main()
