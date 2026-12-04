"""Stage 7, experiment 2: face identity with FaceNet (the face path of the two-path system).

    uv run python -m src.face_id crops                     # aligned 160x160 crops -> data/facenet/
    uv run python -m src.facenet check                     # do the weights encode identity?
    uv run python -m src.face_id train --run-name facenet-frozen

Face path = the five friends only. Graboids (no face) belong to the no-face path,
which is evaluated separately and combined later.
"""

import argparse
import json
import math
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import datasets
from torchvision import transforms as T

from src import config
from src.facenet import FACENET_MEAN, FACENET_SIZE, FACENET_STD, load_facenet
from src.faces import get_detector

FACENET_DIR = config.DATA_DIR / "facenet"
FRIENDS = [c for c in config.CLASS_NAMES if c != "graboid"]  # alphabetical, as ImageFolder sorts them
FACE_SIDE_SCALE = 1.3  # crop side = 1.3 x face box: ~15% margin per side, close to FaceNet's training crops
SPLITS = ["train", "validation", "ood/validation"]


# ---------------------------------------------------------------------------
# Aligned face crops
# ---------------------------------------------------------------------------
def detect_with_landmarks(img: Image.Image, detector, max_side: int = 1024):
    """Largest face as (box [x,y,w,h], 5 landmarks [(x,y)...], score), in original pixels; or None.

    YuNet landmark order: right eye, left eye (the subject's), nose tip, right and left mouth corners.
    """
    scale = min(1.0, max_side / max(img.size))
    small = img.resize((round(img.width * scale), round(img.height * scale))) if scale < 1 else img
    detector.setInputSize((small.width, small.height))
    _, faces = detector.detect(np.asarray(small)[..., ::-1].copy())
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda r: r[2] * r[3]) / scale
    return f[:4], f[4:14].reshape(5, 2), float(f[14] * scale)  # score isn't a coordinate: undo the division


def aligned_face(img: Image.Image, box, landmarks) -> Image.Image:
    """Rotate so the eyes are level, then crop a square around the face and resize to 160x160.

    Alignment matches FaceNet's training data, where faces are roughly upright and
    centered. It's the same "match the pretraining preprocessing" rule as using
    ImageNet's mean/std for ConvNeXt.
    """
    right_eye, left_eye = landmarks[0], landmarks[1]
    angle = math.degrees(math.atan2(left_eye[1] - right_eye[1], left_eye[0] - right_eye[0]))
    center = landmarks.mean(axis=0)  # centroid of eyes, nose, and mouth corners
    rotated = img.rotate(angle, resample=Image.BICUBIC, center=tuple(center))  # counterclockwise by `angle`
    half = FACE_SIDE_SCALE * max(box[2], box[3]) / 2
    left, top = max(0, center[0] - half), max(0, center[1] - half)
    right, bottom = min(img.width, center[0] + half), min(img.height, center[1] + half)
    return rotated.crop((int(left), int(top), int(right), int(bottom))).resize(
        (FACENET_SIZE, FACENET_SIZE), Image.BICUBIC)


def build_crops() -> None:
    detector = get_detector()
    rows = []
    for split in SPLITS:
        dst_root = FACENET_DIR / split
        if dst_root.exists():
            shutil.rmtree(dst_root)  # rebuild from scratch: no stale crops
        src_root = config.DATA_DIR / split
        for src in sorted(p for p in src_root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            group = src.relative_to(src_root).parts[0]
            if group == "graboid":
                continue  # graboids belong to the no-face path
            with Image.open(src) as img:
                img = img.convert("RGB")
                found = detect_with_landmarks(img, detector)
                row = {"split": split, "group": group, "file": src.name, "face": found is not None}
                if found is not None:
                    box, lm, score = found
                    dst = dst_root / group / (src.stem + ".jpeg")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    aligned_face(img, box, lm).save(dst, quality=95)
                    row.update(score=round(score, 2), face_px=int(max(box[2], box[3])))
                rows.append(row)
    df = pd.DataFrame(rows)
    FACENET_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(FACENET_DIR / "manifest.csv", index=False)
    print("=== Aligned face crops (face path); images with no face stay on the no-face path ===")
    print(pd.crosstab([df["split"], df["group"]], df["face"].map({True: "face", False: "no face"})))
    save_crop_sheet()


def save_crop_sheet() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted((FACENET_DIR / "validation").rglob("*.jpeg"))
    n_cols = 10
    n_rows = math.ceil(len(files) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.4, n_rows * 1.6), squeeze=False)
    for ax, f in zip(axes.ravel(), files):
        ax.imshow(Image.open(f))
        ax.set_title(f.stem.replace("-cropped", ""), fontsize=6)
        ax.axis("off")
    for ax in axes.ravel()[len(files):]:
        ax.axis("off")
    fig.suptitle("Aligned FaceNet crops (validation friends): eyes level, face centered", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FACENET_DIR / "crop_sheet.png", dpi=90)
    plt.close(fig)
    print(f"saved {(FACENET_DIR / 'crop_sheet.png').relative_to(config.PROJECT_ROOT)}")


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
def face_transforms(train: bool) -> T.Compose:
    norm = [T.ToTensor(), T.Normalize(FACENET_MEAN, FACENET_STD)]
    if not train:
        return T.Compose(norm)  # crops are already 160x160 and aligned
    return T.Compose([
        # Mild: the crop is already aligned, so keep 80-100% of it and near-square shapes.
        T.RandomResizedCrop(FACENET_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(p=config.AUG_HFLIP_P),
        T.ColorJitter(brightness=config.AUG_BRIGHTNESS, contrast=config.AUG_CONTRAST,
                      saturation=config.AUG_SATURATION),
        *norm,
    ])


def face_datasets(train_augment: bool = True) -> dict[str, datasets.ImageFolder]:
    out = {}
    for split, aug in [("train", train_augment), ("validation", False)]:
        ds = datasets.ImageFolder(FACENET_DIR / split, transform=face_transforms(aug))
        assert ds.classes == FRIENDS, f"{split}: {ds.classes} != {FRIENDS}"
        out[split] = ds
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("crops", help="aligned 160x160 face crops for the face path -> data/facenet/")
    args = parser.parse_args()
    if args.command == "crops":
        build_crops()


if __name__ == "__main__":
    main()
