"""Classify new images: one of the five friends, "graboid", or "unknown" (Stage 9).

    uv run python -m src.predict photo.jpg
    uv run python -m src.predict photo1.jpg photo2.png some_folder/

For each image it prints the label plus the evidence:
  - a friend:  which path, the verification similarity vs. its threshold, and the head's probability
  - graboid:   the similarity to the training graboids vs. its threshold
  - unknown:   the score that fell below the threshold (and on which path)

Uses the frozen system from Stage 7/8: thresholds in outputs/system/thresholds.json.
Group photos: only the LARGEST face is classified; the output says how many faces were found.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.system import SYSTEM_DIR, UNKNOWN, TwoPathSystem

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def count_faces(img: Image.Image, detector, max_side: int = 1024) -> int:
    """Number of faces YuNet finds (same detector and settings the system uses)."""
    scale = min(1.0, max_side / max(img.size))
    small = img.resize((round(img.width * scale), round(img.height * scale))) if scale < 1 else img
    detector.setInputSize((small.width, small.height))
    _, faces = detector.detect(np.asarray(small)[..., ::-1].copy())
    return 0 if faces is None else len(faces)


def explain(r: dict, n_faces: int) -> str:
    """One readable line: label first, then the evidence behind it."""
    if r["path"] == "face":
        crowd = f"; {n_faces} faces found, classified the largest" if n_faces > 1 else ""
        if r["label"] == UNKNOWN:
            return (f"unknown    (face found, but similarity to the nearest friend's photos "
                    f"{r['score']:.3f} < threshold {r['threshold']:.3f}; closest friend: {r['candidate']}{crowd})")
        return (f"{r['label']:<10} (face path: similarity {r['score']:.3f} >= threshold {r['threshold']:.3f}; "
                f"head probability {r['head_prob']:.3f}{crowd})")
    if r["label"] == UNKNOWN:
        return (f"unknown    (no face found; similarity to the training graboids "
                f"{r['score']:.3f} < threshold {r['threshold']:.3f})")
    return f"graboid    (no face found; similarity to the training graboids {r['score']:.3f} >= threshold {r['threshold']:.3f})"


def expand(paths: list[str]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
        else:
            out.append(p)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", help="image files and/or folders")
    args = parser.parse_args()

    thr_path = SYSTEM_DIR / "thresholds.json"
    if not thr_path.exists():
        sys.exit(f"{thr_path} not found: run `python -m src.system fit-evaluate --tpr 1.0` first")
    system = TwoPathSystem(thresholds=json.loads(thr_path.read_text()))

    files = expand(args.images)
    width = max((len(f.name) for f in files), default=0)
    for f in files:
        try:
            with Image.open(f) as im:
                img = im.convert("RGB")
        except (FileNotFoundError, UnidentifiedImageError, OSError) as e:
            print(f"{f.name:<{width}}  ERROR: can't read image ({e.__class__.__name__})")
            continue
        r = system.predict(img)
        n = count_faces(img, system.detector) if r["path"] == "face" else 0
        print(f"{f.name:<{width}}  {explain(r, n)}")


if __name__ == "__main__":
    main()
