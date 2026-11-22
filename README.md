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

## Layout

```
src/        config, data pipeline, model, training, evaluation, OOD rejection, inference
notebooks/  exploration only
outputs/    checkpoints, logs, figures (gitignored)
```
