"""Central configuration: paths, class names, seed, and device selection.

Every other module imports settings from here, so a setting is changed in one
place. Hyperparameters (learning rates, batch size, epochs, ...) get added here
when the stage that uses them comes up.
"""

import os
import random
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# PROJECT_ROOT is computed from this file's location rather than the current
# working directory, so scripts work no matter where you launch them from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"  # Held out: used exactly once, in Stage 8.

# Out-of-distribution ("none of the above") images. These sit outside
# train/validation/test so ImageFolder never treats them as a seventh class.
OOD_DIR = DATA_DIR / "ood"
OOD_VAL_DIR = OOD_DIR / "validation"  # For choosing the rejection threshold.
OOD_TEST_DIR = OOD_DIR / "test"  # Held out, like TEST_DIR.

OUTPUT_DIR = PROJECT_ROOT / "outputs"  # Checkpoints, logs, figures (gitignored).

# Data variants (Stage 7). "original": the hand-cropped photos above.
# "faces": the same images cropped to the largest detected face (src/faces.py),
# mirrored under data/faces/ with the same split/class layout. Images with no
# detected face (most graboids, animals, scenes) are copied unchanged.
FACES_DIR = DATA_DIR / "faces"
DATA_VARIANTS = ("original", "faces")


def data_root(variant: str = "original") -> Path:
    """Folder that contains train/, validation/, test/, ood/ for a data variant."""
    if variant not in DATA_VARIANTS:
        raise ValueError(f"data variant must be one of {DATA_VARIANTS}, got {variant!r}")
    return DATA_DIR if variant == "original" else FACES_DIR

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------
# ImageFolder assigns label indices by sorting the folder names alphabetically,
# so index 4 is "graboid" and index 5 is "rachel", not the order CLAUDE.md lists
# them in. This list must match that sorted order; data.py will assert it.
CLASS_NAMES = ["adam", "amy", "barnyard", "brett", "graboid", "rachel"]
NUM_CLASSES = len(CLASS_NAMES)

# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------
# ConvNeXt-Tiny (28M params), pretrained on ImageNet-22k then fine-tuned on
# ImageNet-1k. Its input size and normalization constants are read from timm
# (src/data.py: get_data_config), never typed in by hand, so they always match
# the weights. Changing this name changes the whole preprocessing pipeline.
BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
BATCH_SIZE = 16  # ~6 gradient steps per epoch on 95 training images
NUM_WORKERS = 0  # load in the main process: on macOS, worker startup costs more than it saves here

# ---------------------------------------------------------------------------
# Training augmentation (applied to the training split only)
# ---------------------------------------------------------------------------
# RandomResizedCrop: keep 60-100% of the image area (timm/torchvision default is
# 8-100%, which often crops the face out entirely) with aspect ratio 3:4 to 4:3.
AUG_CROP_SCALE = (0.6, 1.0)
# Face crops are already tight: a 60% random crop could cut off the eyes or
# mouth, so face-cropped data keeps 80-100% of the area.
AUG_CROP_SCALE_FACES = (0.8, 1.0)
AUG_CROP_RATIO = (3 / 4, 4 / 3)
AUG_HFLIP_P = 0.5  # faces are near-symmetric; mirrored brett is still brett
# ColorJitter: +/-20% brightness, contrast, saturation. No hue jitter: skin and
# hair color are real identity information, unlike lighting.
AUG_BRIGHTNESS = 0.2
AUG_CONTRAST = 0.2
AUG_SATURATION = 0.2

# ---------------------------------------------------------------------------
# Stage 3: frozen backbone, train the new head only
# ---------------------------------------------------------------------------
# AdamW scales each parameter's step by a running estimate of its gradient's
# size, so one learning rate works across parameters on different scales.
# 1e-3 is the standard starting point for a freshly initialized linear head.
# (Plain SGD would need a hand-tuned LR, plus momentum, to train comparably fast.)
HEAD_LR = 1e-3
# AdamW's decoupled weight decay multiplies weights by (1 - lr * wd) each step.
# At lr=1e-3 and wd=0.05 (the usual ConvNeXt default) that is only ~1.5% total
# shrinkage over 300 steps, so it is a weak ridge penalty here. Early stopping
# and augmentation are this run's main regularizers.
HEAD_WEIGHT_DECAY = 0.05
MAX_EPOCHS = 50  # x 6 batches = at most 300 gradient steps
# Stop when validation loss hasn't improved for this many epochs. Generous,
# because validation loss on 33 images is noisy from epoch to epoch.
EARLY_STOP_PATIENCE = 10

# ---------------------------------------------------------------------------
# Stage 4: fine-tune the last backbone stage ("linear probe, then fine-tune")
# ---------------------------------------------------------------------------
# Start from the Stage 3 checkpoint, so the head is already trained and the first
# gradients into the backbone are informative rather than random.
FT_INIT_FROM = "frozen-baseline"  # default only; override with --init-from RUN
# Discriminative learning rates: pretrained layers get small steps (a strong pull
# toward their pretrained values); the head moves 10x faster. 1e-4 for the
# backbone would risk overwriting features with 95 images; 1e-6 would barely move.
FT_BACKBONE_LR = 1e-5
FT_HEAD_LR = 1e-4  # already trained in Stage 3, so 10x lower than HEAD_LR
FT_WEIGHT_DECAY = 0.05  # same as Stage 3; note it decays toward 0, not toward the pretrained weights
# Augmentation, batch size, MAX_EPOCHS, and EARLY_STOP_PATIENCE are shared with
# Stage 3, so the comparison changes one thing: which parameters train.

# Sanity check: overfit one fixed batch (no augmentation, no weight decay).
OVERFIT_STEPS = 150

# ---------------------------------------------------------------------------
# Plot colors (project palette, used first in every figure)
# ---------------------------------------------------------------------------
COLORS = {"blue": "#2F65A7", "red": "#B7202E", "yellow": "#FFCB05"}

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Seed every random number generator we rely on.

    Seeding covers: weight initialization of the new head, shuffling order in
    the DataLoader, random augmentations, and any numpy/random calls.

    What this does and doesn't guarantee:
    - On CPU: runs with the same seed, code, and library versions should give
      identical results.
    - On MPS (Apple GPU): results are *close* but not guaranteed bit-identical
      between runs. Some GPU kernels add floating-point numbers in a
      nondeterministic order, and float addition isn't associative, so tiny
      differences appear and can grow over many training steps. PyTorch's
      `torch.use_deterministic_algorithms(True)` switch is only partly
      supported on MPS, so we don't rely on it.
    - Across machines or library versions there's no bit-level guarantee on
      any device.
    In practice: expect metrics to match to roughly the second decimal, not
    exactly. If two settings differ by less than run-to-run noise, treat
    them as tied (and with our small validation set, that noise is large).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # Seeds CPU and MPS generators.
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """Return the best available device: Apple GPU (mps) if present, else CPU.

    All code calls this function instead of hard-coding "mps", so the same
    scripts also run on a CPU-only machine (or CUDA, if we add it later).
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
