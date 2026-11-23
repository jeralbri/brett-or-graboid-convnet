# brett-or-graboid-convnet

An image classifier that tells whether a picture shows one of five friends
(`adam`, `amy`, `barnyard`, `brett`, `rachel`) or a Graboid from *Tremors*,
and answers **"unknown"** for anything else (strangers, dogs, landscapes,
other monsters).

It fine-tunes a pretrained vision backbone (via `timm`) in plain PyTorch, and
rejects unknown images by thresholding a confidence or distance score.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                          # create .venv from the exact versions in uv.lock
uv run python -m src.check_env   # confirm PyTorch sees the Apple GPU (mps)
```

## Data

Images are **not** in this repository (they're photos of real people). Expected layout:

```
data/
  train/ validation/ test/   # each with adam/ amy/ barnyard/ brett/ graboid/ rachel/
  ood/validation/ ood/test/  # "none of the above" images for evaluating rejection
```

## Stage 1 findings (data exploration)

Reproduce with `uv run python -m src.explore {inventory,grid,leakage,shortcut,faces}`;
all outputs go to `outputs/explore/`.

- **Counts:** 146 images: 95 train / 33 validation / 18 test, with 12–17 train
  images per class and 3 test images per class. Validation and test metrics are
  very imprecise: one validation error can move a class's recall by 17–25 points.
- **Format:** all images are readable RGB, none has an EXIF rotation tag, and
  6 graboid files are MPO (a camera multi-image JPEG variant).
- **Leakage (DINOv2 embedding similarity, calibrated against augmented self-copies):**
  - One exact duplicate across splits: `validation/brett-27` duplicated
    `train/brett-14`, so it was **deleted**.
  - Otherwise the splits are clean, so they were **kept as is**.
  - High-similarity pairs between different people come from shared scenes
    (one trip, sunglasses), not duplicates.
- **Shortcut baseline:** multinomial logistic regression on metadata only reaches
  about 0.32 cross-validated accuracy, against 0.19 for always predicting the
  majority class. Almost all of the signal is aspect ratio (graboid is mostly
  landscape; brett and rachel are mostly portrait). Adding global color
  statistics doesn't help. Consequences:
  - Use center crop for evaluation and random resized crops for training.
  - Any class whose image-model recall barely beats this baseline is suspect.
- **Faces (YuNet detector):**
  - Every friend image has a detected face.
  - 23 of 24 graboids have none; `graboid-09`'s mouth was detected as a face.
  - Extra detections are strangers in the background, double detections of
    tilted faces, or texture.
  - `train/adam-08` contained part of another friend's face and was **recropped**.
  - Main-face size is similar across friends (median 16–22% of the image area).
- **For Stage 7 (cropping to faces):**
  - Use the largest detected face.
  - Graboids have no face. A "whole image" fallback would make "no face found"
    a graboid shortcut, so it needs care.

## Layout

```
src/        config, data pipeline, model, training, evaluation, OOD rejection, inference
notebooks/  exploration only
outputs/    checkpoints, logs, figures (gitignored)
```
