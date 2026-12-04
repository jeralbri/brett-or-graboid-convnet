"""Stage 7, experiment 2: face identity with FaceNet (the face path of the two-path system).

    uv run python -m src.face_id crops                     # aligned 160x160 crops -> data/facenet/
    uv run python -m src.facenet check                     # do the weights encode identity?
    uv run python -m src.face_id train --run-name facenet-frozen
    uv run python -m src.face_id evaluate facenet-frozen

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


# ---------------------------------------------------------------------------
# Model: frozen FaceNet + new linear head
# ---------------------------------------------------------------------------
FACE_HEAD_LR = 1e-3  # same as the Stage 3 head: a fresh linear layer on a standardized embedding
FACE_WEIGHT_DECAY = config.HEAD_WEIGHT_DECAY


class FaceIDModel(nn.Module):
    """FaceNet backbone -> 512-dim embedding -> Linear(512 -> 5 friends).

    The backbone ALWAYS runs in eval() mode, even during training. FaceNet uses
    BatchNorm, and in train() mode BatchNorm keeps updating its running mean and
    variance from each batch, even when requires_grad=False. A "frozen" backbone would
    then silently drift toward our 115 images. Pinning eval() also disables FaceNet's
    dropout (p = 0.6), which only makes sense when training FaceNet itself.
    """

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(512, len(FRIENDS))
        for p in self.backbone.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # see class docstring
        return self

    def embed(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.backbone(x))


def build_face_model(init_from=None) -> FaceIDModel:
    model = FaceIDModel(load_facenet())
    if init_from is not None:
        model.load_state_dict(torch.load(init_from, map_location="cpu", weights_only=False)["model_state"])
    return model


# ---------------------------------------------------------------------------
# Training (same loop functions as Stages 3-4)
# ---------------------------------------------------------------------------
def train_face_head(run_name: str) -> None:
    import time
    from datetime import datetime

    from src.data import make_loader
    from src.train import RUNS_DIR, evaluate, save_curves, train_one_epoch

    config.set_seed()
    device = config.get_device()
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    dsets = face_datasets()
    train_loader = make_loader(dsets["train"], shuffle=True)
    val_loader = make_loader(dsets["validation"], shuffle=False)

    model = build_face_model().to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=FACE_HEAD_LR, weight_decay=FACE_WEIGHT_DECAY)
    settings = {
        "run_name": run_name, "started": datetime.now().isoformat(timespec="seconds"),
        "stage": "7.2: frozen FaceNet (VGGFace2) + linear head, 5 friends", "backbone": "facenet-vggface2",
        "data": "facenet", "classes": FRIENDS, "trainable_params": trainable, "seed": config.SEED,
        "n_train": len(dsets["train"]), "n_val": len(dsets["validation"]), "batch_size": config.BATCH_SIZE,
        "optimizer": "AdamW", "head_lr": FACE_HEAD_LR, "weight_decay": FACE_WEIGHT_DECAY,
        "max_epochs": config.MAX_EPOCHS, "early_stop_patience": config.EARLY_STOP_PATIENCE,
        "aug": {"crop_scale": [0.8, 1.0], "crop_ratio": [0.9, 1.1], "hflip_p": config.AUG_HFLIP_P,
                "brightness": config.AUG_BRIGHTNESS, "contrast": config.AUG_CONTRAST,
                "saturation": config.AUG_SATURATION},
    }
    (run_dir / "config.json").write_text(json.dumps(settings, indent=2))
    print(f"Run: {run_name}  ->  {run_dir.relative_to(config.PROJECT_ROOT)}")
    print(f"Stage {settings['stage']}")
    print(f"Device {device}; {trainable:,} trainable of {total:,} parameters; "
          f"{len(dsets['train'])} train / {len(dsets['validation'])} validation faces")
    print(f"Reference: loss of a uniform guess = ln({len(FRIENDS)}) = {math.log(len(FRIENDS)):.3f}\n")

    tr0, va0 = evaluate(model, train_loader, loss_fn, device), evaluate(model, val_loader, loss_fn, device)
    history = [{"epoch": 0, "train_loss": tr0[0], "train_acc": tr0[1], "val_loss": va0[0], "val_acc": va0[1],
                "seconds": 0.0}]
    print(f"{'epoch':>5} {'train_loss':>10} {'train_acc':>9} {'val_loss':>9} {'val_acc':>8} {'sec':>5}")
    print(f"{0:>5} {tr0[0]:>10.4f} {tr0[1]:>9.3f} {va0[0]:>9.4f} {va0[1]:>8.3f} {'':>5}  (untrained head)")

    def save(epoch, vl, va):
        torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_loss": vl, "val_acc": va,
                    "settings": settings}, run_dir / "best.pt")

    best, best_epoch, since = va0[0], 0, 0
    save(0, *va0)
    for epoch in range(1, config.MAX_EPOCHS + 1):
        t0 = time.time()
        tl, ta = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        vl, va = evaluate(model, val_loader, loss_fn, device)
        history.append({"epoch": epoch, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va,
                        "seconds": time.time() - t0})
        improved = vl < best
        if improved:
            best, best_epoch, since = vl, epoch, 0
            save(epoch, vl, va)
        else:
            since += 1
        print(f"{epoch:>5} {tl:>10.4f} {ta:>9.3f} {vl:>9.4f} {va:>8.3f} {time.time() - t0:>5.1f}"
              f"{'  * saved' if improved else ''}")
        if since >= config.EARLY_STOP_PATIENCE:
            print(f"\nEarly stop: no validation-loss improvement for {config.EARLY_STOP_PATIENCE} epochs.")
            break
    hist = pd.DataFrame(history)
    hist.to_csv(run_dir / "history.csv", index=False)
    b = hist.loc[hist["epoch"] == best_epoch].iloc[0]
    print(f"\nBest epoch {best_epoch}: val_loss {b['val_loss']:.4f}, val_acc {b['val_acc']:.3f} "
          f"({round(b['val_acc'] * len(dsets['validation']))}/{len(dsets['validation'])} correct)")
    save_curves(hist, best_epoch, run_dir, run_name)


# ---------------------------------------------------------------------------
# Evaluation of the face path
# ---------------------------------------------------------------------------
class FaceOODFolder(torch.utils.data.Dataset):
    """OOD validation images that HAVE a face (the ones that would reach the face path)."""

    def __init__(self):
        from src.ood import OOD_CATEGORIES
        root = FACENET_DIR / "ood" / "validation"
        self.items = [(p, c) for c in OOD_CATEGORIES for p in sorted((root / c).glob("*.jpeg"))]
        self.transform = face_transforms(train=False)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        with Image.open(self.items[i][0]) as img:
            return self.transform(img.convert("RGB")), -1


@torch.no_grad()
def embed_and_logits(model: FaceIDModel, loader) -> tuple[np.ndarray, np.ndarray]:
    device = config.get_device()
    model.eval()
    embs, logits = [], []
    for x, _ in loader:
        e = model.embed(x.to(device))
        embs.append(e.cpu())
        logits.append(model.head(e).cpu())
    return torch.cat(embs).numpy(), torch.cat(logits).numpy()


def evaluate_face_run(run_name: str, reference: str = "finetune-v2") -> None:
    """(a) Friend classification, paired against `reference` on the same validation photos.
    (b) Rejection on the face path: 50 friend faces vs. the OOD images that contain a face."""
    from scipy.special import log_softmax
    from scipy.stats import binomtest
    from sklearn.metrics import roc_auc_score
    from torch.utils.data import DataLoader

    from src.data import make_loader
    from src.evaluate import EVAL_DIR, bootstrap_mean_ci, image_key, load_val_predictions
    from src.ood import OOD_CATEGORIES, SCORES, SCORE_LABELS, DistanceScorer, all_scores, auroc_with_ci, fpr_at_tpr
    from src.train import RUNS_DIR

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    model = build_face_model(RUNS_DIR / run_name / "best.pt").to(config.get_device())
    dsets = face_datasets(train_augment=False)
    tr_emb, _ = embed_and_logits(model, make_loader(dsets["train"], shuffle=False))
    va_emb, va_logits = embed_and_logits(model, make_loader(dsets["validation"], shuffle=False))
    ood_ds = FaceOODFolder()
    ood_emb, ood_logits = embed_and_logits(model, DataLoader(ood_ds, batch_size=config.BATCH_SIZE))

    # ---- (a) classification on the friend photos, paired with the reference run ----
    y = np.array(dsets["validation"].targets)
    loss = -log_softmax(va_logits, axis=1)[np.arange(len(y)), y]
    pred = va_logits.argmax(axis=1)
    face = pd.DataFrame({"path": [image_key(p) for p, _ in dsets["validation"].samples],
                         "true": [FRIENDS[k] for k in y], "pred": [FRIENDS[k] for k in pred],
                         "log_loss": loss, "correct": pred == y})
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    face.to_csv(EVAL_DIR / f"{run_name}_val_predictions.csv", index=False)
    ref = load_val_predictions(reference).set_index("path").loc[face["path"]].reset_index()

    print(f"=== (a) Friend classification on {len(face)} validation photos: {run_name} vs. {reference} ===")
    recall = pd.DataFrame({reference: ref.groupby("true")["correct"].mean(),
                           run_name: face.groupby("true")["correct"].mean()}).reindex(FRIENDS)
    print("Recall per friend:"); print(recall.round(2).T)
    print(f"\nConfusion matrix, {run_name} (rows = true, columns = predicted):")
    print(pd.crosstab(face["true"], face["pred"]).reindex(index=FRIENDS, columns=FRIENDS, fill_value=0))
    d = (face["log_loss"] - ref["log_loss"]).to_numpy()
    lo, hi = bootstrap_mean_ci(d)
    print(f"\nMean log-loss: {reference} {ref['log_loss'].mean():.4f}   {run_name} {face['log_loss'].mean():.4f}")
    print(f"Paired difference ({run_name} - {reference}): {d.mean():+.4f}, 95% bootstrap CI [{lo:+.4f}, {hi:+.4f}]")
    better = int((d < 0).sum())
    print(f"{run_name} has lower loss on {better} of {len(d)} photos (sign test p = "
          f"{binomtest(better, len(d), 0.5).pvalue:.2g}); median difference {np.median(d):+.4f}")
    only_ref = int((ref["correct"] & ~face["correct"]).sum())
    only_new = int((~ref["correct"] & face["correct"]).sum())
    p_mc = binomtest(only_new, only_ref + only_new, 0.5).pvalue if only_ref + only_new else 1.0
    print(f"Accuracy: {reference} {int(ref['correct'].sum())}/{len(ref)}, {run_name} {int(face['correct'].sum())}/{len(face)}"
          f"  (discordant {only_ref} vs. {only_new}; McNemar p = {p_mc:.3f})")
    print("Note: the reference is a 6-class model (its graboid probability is ~0 on these photos), "
          "this head is 5-class, so log-losses are compared on nearly the same scale.")

    # ---- (b) rejection on the face path ----
    scorer = DistanceScorer(tr_emb, np.array(dsets["train"].targets))
    known, unknown = all_scores(va_logits, va_emb, scorer), all_scores(ood_logits, ood_emb, scorer)
    cats = np.array([c for _, c in ood_ds.items])
    print(f"\n=== (b) Face-path rejection: {len(y)} friend faces vs. {len(cats)} unknown images with a face ===")
    print("Unknown faces by category: " + ", ".join(f"{c} {int((cats == c).sum())}" for c in OOD_CATEGORIES))
    print("Predicted friend for unknown faces (every one is forced into a friend):")
    print(pd.crosstab(cats, np.array(FRIENDS)[ood_logits.argmax(axis=1)]).reindex(
        [c for c in OOD_CATEGORIES if (cats == c).any()]))
    rows = []
    for s in SCORES:
        auc, lo, hi = auroc_with_ci(known[s], unknown[s])
        fpr, _ = fpr_at_tpr(known[s], unknown[s])
        row = {"score": SCORE_LABELS[s], "AUROC": auc, "95% CI": f"[{lo:.2f}, {hi:.2f}]", "FPR@95": fpr}
        for c in OOD_CATEGORIES:
            sub = unknown[s][cats == c]
            if len(sub):
                yy = np.r_[np.ones(len(known[s])), np.zeros(len(sub))]
                row[f"AUROC {c.replace('people_', '')} (n={len(sub)})"] = roc_auc_score(yy, np.r_[known[s], sub])
        rows.append(row)
    print(pd.DataFrame(rows).set_index("score").to_string(float_format=lambda v: f"{v:.3f}"))
    out = config.OUTPUT_DIR / "ood" / run_name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"path": [image_key(p) for p, _ in dsets["validation"].samples] + [image_key(p) for p, _ in ood_ds.items],
                  "is_known": [True] * len(y) + [False] * len(cats),
                  "category": [FRIENDS[k] for k in y] + list(cats),
                  **{s: np.r_[known[s], unknown[s]] for s in SCORES}}).to_csv(out / "scores.csv", index=False)
    print(f"\nPer-image scores saved to {(out / 'scores.csv').relative_to(config.PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("crops", help="aligned 160x160 face crops for the face path -> data/facenet/")
    p = sub.add_parser("train", help="train the face head on frozen FaceNet")
    p.add_argument("--run-name", required=True)
    p = sub.add_parser("evaluate", help="friend classification (paired vs. reference) + face-path rejection")
    p.add_argument("run_name")
    p.add_argument("--reference", default="finetune-v2")
    args = parser.parse_args()
    if args.command == "crops":
        build_crops()
    elif args.command == "train":
        train_face_head(args.run_name)
    elif args.command == "evaluate":
        evaluate_face_run(args.run_name, args.reference)


if __name__ == "__main__":
    main()
