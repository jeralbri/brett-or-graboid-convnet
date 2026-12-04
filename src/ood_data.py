"""Stage 6: build the out-of-distribution ("none of the above") image sets.

    uv run python -m src.ood_data bystanders     # crop strangers from friend photos -> review folder

Everything written here is under data/ (gitignored, blocked by the pre-commit
hook): these are photos of real people too.
"""

import argparse
import json

import numpy as np
from PIL import Image

from src import config

OOD_REVIEW_DIR = config.OOD_DIR / "_review"

# Framing matched to the friends' hand crops: the main face covers a median of
# ~20% of the image area, so the crop side is ~sqrt(1 / 0.20) ~ 2.2x the face size.
CROP_SCALE = 2.2
MIN_BYSTANDER_FACE_PX = 40  # smaller faces are too pixelated to be useful negatives


def framed_crop_box(face_box, img_w: int, img_h: int, scale: float = CROP_SCALE) -> tuple[int, int, int, int]:
    """Square-ish box around a face, sized so the face is ~1/scale^2 of the crop area.

    Centered slightly below the face center (to include chin and shoulders, like the
    hand crops), then clipped to the image bounds.
    """
    x, y, w, h = face_box
    cx, cy = x + w / 2, y + h / 2 + 0.15 * h
    half_w, half_h = scale * w / 2, scale * h / 2 * 1.1  # slightly taller than wide (portrait)
    left, top = max(0, cx - half_w), max(0, cy - half_h)
    right, bottom = min(img_w, cx + half_w), min(img_h, cy + half_h)
    return int(left), int(top), int(right), int(bottom)


def extract_bystanders() -> None:
    """Crop every non-main face (>= MIN_BYSTANDER_FACE_PX tall) from friend photos."""
    faces_path = config.OUTPUT_DIR / "explore" / "faces.json"
    if not faces_path.exists():
        raise FileNotFoundError("run `uv run python -m src.explore faces` first")
    rows = json.loads(faces_path.read_text())

    out_dir = OOD_REVIEW_DIR / "bystanders"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest, skipped_small = [], 0
    for r in rows:
        if r["class"] == "graboid" or r["n_faces"] < 2:
            continue
        main = r["faces"][0]["box"]  # faces are sorted largest first
        with Image.open(config.DATA_DIR / r["path"]) as img:
            img = img.convert("RGB")
            for k, f in enumerate(r["faces"][1:], start=1):
                x, y, w, h = f["box"]
                if h < MIN_BYSTANDER_FACE_PX:
                    skipped_small += 1
                    continue
                # Skip double detections of the main face (heavy overlap with its box).
                mx, my, mw, mh = main
                ix = max(0, min(x + w, mx + mw) - max(x, mx))
                iy = max(0, min(y + h, my + mh) - max(y, my))
                if ix * iy > 0.3 * w * h:
                    continue
                box = framed_crop_box(f["box"], img.width, img.height)
                if box[2] - box[0] < MIN_BYSTANDER_FACE_PX or box[3] - box[1] < MIN_BYSTANDER_FACE_PX:
                    print(f"  skipping {r['path']} face {k}: box outside image (stale faces.json?)")
                    continue
                crop = img.crop(box)
                stem = r["path"].replace("/", "__").replace("-cropped.jpeg", "")
                name = f"{stem}__face{k}.jpeg"
                crop.save(out_dir / name, quality=95)
                manifest.append({"file": name, "source": r["path"], "source_split": r["split"],
                                 "face_px": int(h), "score": round(f["score"], 2),
                                 "crop_size": list(crop.size)})

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"Saved {len(manifest)} bystander crops to {out_dir.relative_to(config.PROJECT_ROOT)}/ "
          f"(skipped {skipped_small} faces under {MIN_BYSTANDER_FACE_PX}px)")
    for m in manifest:
        print(f"  {m['file']:<55} face {m['face_px']:>4}px  score {m['score']}  from {m['source_split']}")
    save_review_sheet(out_dir, manifest)


def save_review_sheet(out_dir, manifest: list[dict], n_cols: int = 6) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not manifest:
        return
    n_rows = int(np.ceil(len(manifest) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.3, n_rows * 2.7), squeeze=False)
    axes = axes.ravel()
    for ax, m in zip(axes, manifest):
        with Image.open(out_dir / m["file"]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"#{manifest.index(m) + 1}  {m['face_px']}px\nfrom {m['source'].split('/')[-1].replace('-cropped.jpeg', '')}",
                     fontsize=7)
    for ax in axes[len(manifest):]:
        ax.axis("off")
    fig.suptitle("Bystander crops: confirm each is a stranger (not one of the five friends)",
                 fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = out_dir / "review_sheet.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"saved {out.relative_to(config.PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("bystanders", help="crop non-main faces from friend photos into a review folder")
    args = parser.parse_args()
    if args.command == "bystanders":
        extract_bystanders()


if __name__ == "__main__":
    main()
