"""Stage 7, experiment 1: crop every image to its largest detected face.

    uv run python -m src.faces build      # writes data/faces/{train,validation,ood/validation}/...

Rule, applied identically regardless of label (at inference we won't know it):
  - YuNet face detector, score >= FACE_SCORE_MIN
  - take the LARGEST face (safe because each hand crop holds one person)
  - square box around it with FACE_MARGIN on each side, clipped at image edges
  - no face found -> copy the image unchanged (most graboids, animals, scenes):
    this is the "no-face path" of the two-path design

Test splits are NOT cropped here; Stage 8 runs this same code on them, once.
"""

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import config

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_PATH = config.OUTPUT_DIR / "models" / "face_detection_yunet_2023mar.onnx"
# Higher than the 0.6 used for flagging in Stage 1: here a false positive would
# become the training image, so we want fewer, surer detections.
FACE_SCORE_MIN = 0.7
FACE_MARGIN = 0.30  # tight: forehead to chin plus a little hair and jaw
DETECT_MAX_SIDE = 1024
# Built now: train, validation, and the OOD validation set. Test comes in Stage 8.
SPLITS_TO_BUILD = ["train", "validation", "ood/validation"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def get_detector():
    import cv2

    if not YUNET_PATH.exists():
        YUNET_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
    return cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), score_threshold=FACE_SCORE_MIN)


def largest_face(img: Image.Image, detector) -> tuple[list[float], float] | None:
    """(box [x, y, w, h] in original pixels, score) of the largest face, or None."""
    scale = min(1.0, DETECT_MAX_SIDE / max(img.size))
    small = img.resize((round(img.width * scale), round(img.height * scale))) if scale < 1 else img
    bgr = np.asarray(small)[..., ::-1].copy()  # OpenCV expects BGR
    detector.setInputSize((small.width, small.height))
    _, faces = detector.detect(bgr)
    if faces is None or len(faces) == 0:
        return None
    best = max(faces, key=lambda f: f[2] * f[3])  # largest area
    return [float(v / scale) for v in best[:4]], float(best[14])


def square_face_box(box: list[float], img_w: int, img_h: int, margin: float = FACE_MARGIN) -> tuple[int, int, int, int]:
    """Square around the face box, `margin` added on each side, clipped to the image."""
    x, y, w, h = box
    side = max(w, h) * (1 + 2 * margin)
    cx, cy = x + w / 2, y + h / 2
    left, top = max(0, cx - side / 2), max(0, cy - side / 2)
    right, bottom = min(img_w, cx + side / 2), min(img_h, cy + side / 2)
    return int(left), int(top), int(right), int(bottom)


def build() -> None:
    detector = get_detector()
    rows = []
    for split in SPLITS_TO_BUILD:
        src_root = config.DATA_DIR / split
        dst_root = config.FACES_DIR / split
        if dst_root.exists():
            shutil.rmtree(dst_root)  # rebuild from scratch so no stale crops survive
        for src in sorted(p for p in src_root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES):
            rel = src.relative_to(src_root)
            dst = dst_root / rel.with_suffix(".jpeg")
            dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src) as img:
                img = img.convert("RGB")
                found = largest_face(img, detector)
                if found is None:
                    img.save(dst, quality=95)
                    rows.append({"split": split, "group": rel.parts[0], "file": str(rel), "face": False})
                    continue
                box, score = found
                crop = img.crop(square_face_box(box, img.width, img.height))
                crop.save(dst, quality=95)
                rows.append({"split": split, "group": rel.parts[0], "file": str(rel), "face": True,
                             "score": round(score, 2), "face_px": int(max(box[2], box[3])),
                             "crop_w": crop.width, "crop_h": crop.height})

    df = pd.DataFrame(rows)
    config.FACES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.FACES_DIR / "manifest.csv", index=False)
    pd.set_option("display.width", 160)
    print("=== Face found? (rows = split / class or category) ===")
    print(pd.crosstab([df["split"], df["group"]], df["face"].map({True: "face", False: "no face"})))
    f = df[df["face"]]
    print(f"\nFace size in source pixels: median {f['face_px'].median():.0f}, min {f['face_px'].min()}. "
          f"Crops below 112 px will be enlarged 2x or more to reach 224: "
          f"{(f[['crop_w', 'crop_h']].min(axis=1) < 112).sum()} of {len(f)}")
    friends = df[(df["split"] != "ood/validation") & (df["group"] != "graboid")]
    missing = friends[~friends["face"]]
    print(f"Friend images with NO face found (fall back to whole image): {len(missing)}")
    if len(missing):
        print(missing[["split", "file"]].to_string(index=False))
    graboid_faces = df[(df["group"] == "graboid") & df["face"]]
    print(f"Graboid images where a 'face' was found (will be cropped): {len(graboid_faces)} "
          f"{graboid_faces['file'].tolist()}")
    save_review_sheet(df)


def save_review_sheet(df: pd.DataFrame) -> None:
    """All validation friend crops + the graboid 'faces': confirm each shows the right person."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = df[((df["split"] == "validation") & (df["group"] != "graboid"))
              | ((df["group"] == "graboid") & df["face"])]
    n_cols = 10
    n_rows = int(np.ceil(len(show) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.6, n_rows * 1.9), squeeze=False)
    for ax, (_, r) in zip(axes.ravel(), show.iterrows()):
        path = config.FACES_DIR / r["split"] / Path(r["file"]).with_suffix(".jpeg")
        with Image.open(path) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(f"{r['split'][:5]}/{Path(r['file']).stem.replace('-cropped', '')}", fontsize=6)
        ax.axis("off")
    for ax in axes.ravel()[len(show):]:
        ax.axis("off")
    fig.suptitle("Face crops: validation friends + any graboid 'faces'. Is each the right person?",
                 fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = config.FACES_DIR / "review_sheet.png"
    fig.savefig(out, dpi=90)
    plt.close(fig)
    print(f"saved {out.relative_to(config.PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="crop train/validation/ood-validation to faces under data/faces/")
    args = parser.parse_args()
    if args.command == "build":
        build()


if __name__ == "__main__":
    main()
