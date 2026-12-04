"""Confidence scores, threshold selection, rejection metrics (Stage 6).

Uses VALIDATION data only: data/validation (known) and data/ood/validation
(unknown). Neither test set is touched.

    uv run python -m src.ood evaluate finetune-v2 frozen-v2

Outputs go to outputs/ood/<run>/:
    scores.csv      one row per image: known/unknown, category, prediction, all scores
    scores.png      score distributions (known vs. each unknown category)
    coverage.png    accuracy on known images vs. coverage, one curve per score
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src import config
from src.data import build_datasets, build_transforms, get_data_config, make_loader
from src.evaluate import image_key, load_trained_model, run_data_variant

OOD_OUT_DIR = config.OUTPUT_DIR / "ood"
OOD_CATEGORIES = ["people_bystander", "people_lookalike", "monsters", "animals", "scenes"]
KNN_K = 5  # mean similarity to the 5 nearest training images: k=1 is noisy, large k blurs toward class averages
N_BOOTSTRAP = 2000
SCORES = ["msp", "energy", "knn", "mahalanobis"]
SCORE_LABELS = {"msp": "max softmax prob", "energy": "energy (logsumexp)",
                "knn": f"kNN cosine (k={KNN_K})", "mahalanobis": "−Mahalanobis (shrunk)"}


# ---------------------------------------------------------------------------
# Data: unknown images have no class label, so not ImageFolder
# ---------------------------------------------------------------------------
class OODFolder(Dataset):
    """Flat list of images under data/ood/<split>/<category>/, with the category recorded."""

    def __init__(self, root: Path, transform):
        self.items = [(p, c) for c in OOD_CATEGORIES for p in sorted((root / c).glob("*.jp*g"))]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        path, _ = self.items[i]
        with Image.open(path) as img:
            return self.transform(img.convert("RGB")), -1  # -1: no known class


# ---------------------------------------------------------------------------
# Embeddings and logits
# ---------------------------------------------------------------------------
@torch.no_grad()
def embed(model, loader) -> tuple[np.ndarray, np.ndarray]:
    """(embeddings, logits). Embedding = the 768-dim vector entering the final Linear layer."""
    device = config.get_device()
    feats, logits = [], []
    for x, _ in loader:
        # forward_features: the backbone. forward_head(pre_logits=True): global pooling and
        # LayerNorm, but stop before the Linear layer, giving the embedding itself.
        e = model.forward_head(model.forward_features(x.to(device)), pre_logits=True)
        feats.append(e.cpu())
        logits.append(model.get_classifier()(e).cpu())
    return torch.cat(feats).numpy(), torch.cat(logits).numpy()


# ---------------------------------------------------------------------------
# Scores: higher = more "known"
# ---------------------------------------------------------------------------
def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def logsumexp(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=1)
    return m + np.log(np.exp(z - m[:, None]).sum(axis=1))


class DistanceScorer:
    """kNN and Mahalanobis scores, fit on TRAINING embeddings only."""

    def __init__(self, train_emb: np.ndarray, train_labels: np.ndarray):
        self.train_unit = train_emb / np.linalg.norm(train_emb, axis=1, keepdims=True)
        # Class means + one shared covariance = the LDA model. 768 dims from 134
        # images is singular, so Ledoit-Wolf shrinks it toward a scaled identity
        # (the covariance analog of ridge), with the shrinkage chosen analytically.
        n_classes = int(train_labels.max()) + 1  # 6 for the full classifier, 5 on the face path
        self.means = np.stack([train_emb[train_labels == k].mean(axis=0) for k in range(n_classes)])
        centered = train_emb - self.means[train_labels]
        lw = LedoitWolf().fit(centered)
        self.precision = lw.precision_
        self.shrinkage = lw.shrinkage_

    def knn(self, emb: np.ndarray) -> np.ndarray:
        unit = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        sims = unit @ self.train_unit.T  # cosine similarity to every training image
        return np.sort(sims, axis=1)[:, -KNN_K:].mean(axis=1)

    def mahalanobis(self, emb: np.ndarray) -> np.ndarray:
        d2 = np.stack([np.einsum("ij,jk,ik->i", emb - mu, self.precision, emb - mu) for mu in self.means], axis=1)
        return -d2.min(axis=1)  # negative squared distance to the NEAREST class mean


def all_scores(logits: np.ndarray, emb: np.ndarray, scorer: DistanceScorer) -> dict[str, np.ndarray]:
    return {
        "msp": softmax(logits).max(axis=1),
        # logsumexp of logits is the negative "energy" (temperature 1). Unlike softmax,
        # it keeps the overall logit magnitude, which softmax discards.
        "energy": logsumexp(logits),
        "knn": scorer.knn(emb),
        "mahalanobis": scorer.mahalanobis(emb),
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def auroc_with_ci(known: np.ndarray, unknown: np.ndarray) -> tuple[float, float, float]:
    """AUROC (known = positive) with a percentile bootstrap CI.

    Known and unknown are resampled separately: they are two independent samples,
    as in a Mann-Whitney test (AUROC is the Mann-Whitney U statistic rescaled).
    """
    y = np.r_[np.ones(len(known)), np.zeros(len(unknown))]
    auc = roc_auc_score(y, np.r_[known, unknown])
    rng = np.random.default_rng(config.SEED)
    boots = []
    for _ in range(N_BOOTSTRAP):
        k = rng.choice(known, len(known))
        u = rng.choice(unknown, len(unknown))
        boots.append(roc_auc_score(y, np.r_[k, u]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, lo, hi


def fpr_at_tpr(known: np.ndarray, unknown: np.ndarray, tpr: float = 0.95) -> tuple[float, float]:
    """Threshold keeping `tpr` of known images; share of unknowns that also pass it."""
    threshold = np.quantile(known, 1 - tpr)
    return float((unknown >= threshold).mean()), float(threshold)


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------
def evaluate_run(run: str) -> pd.DataFrame:
    model = load_trained_model(run)
    variant = run_data_variant(run)
    eval_tf = build_transforms(get_data_config(), train=False, variant=variant)

    # Training images with the EVALUATION transform: the distance scores need the
    # typical embedding of each training image, not a random augmented version.
    dsets = build_datasets(train_augment=False, variant=variant)
    train_emb, _ = embed(model, make_loader(dsets["train"], shuffle=False))
    train_labels = np.array(dsets["train"].targets)
    val_emb, val_logits = embed(model, make_loader(dsets["validation"], shuffle=False))
    ood_ds = OODFolder(config.data_root(variant) / "ood" / "validation", eval_tf)
    ood_emb, ood_logits = embed(model, DataLoader(ood_ds, batch_size=config.BATCH_SIZE))

    scorer = DistanceScorer(train_emb, train_labels)
    known = all_scores(val_logits, val_emb, scorer)
    unknown = all_scores(ood_logits, ood_emb, scorer)

    val_labels = np.array(dsets["validation"].targets)
    rows = pd.DataFrame({
        "path": [image_key(p) for p, _ in dsets["validation"].samples]
                + [image_key(p) for p, _ in ood_ds.items],
        "is_known": [True] * len(val_labels) + [False] * len(ood_ds),
        "category": [config.CLASS_NAMES[t] for t in val_labels] + [c for _, c in ood_ds.items],
        "pred": [config.CLASS_NAMES[i] for i in np.r_[val_logits, ood_logits].argmax(axis=1)],
        **{s: np.r_[known[s], unknown[s]] for s in SCORES},
    })
    rows["correct"] = rows["is_known"] & (rows["pred"] == rows["category"])
    out_dir = OOD_OUT_DIR / run
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out_dir / "scores.csv", index=False)
    print(f"\n######## {run} ########  (data: {variant}; Ledoit-Wolf shrinkage = {scorer.shrinkage:.2f})")
    report(rows)
    save_plots(rows, run, out_dir)
    return rows


def report(rows: pd.DataFrame) -> None:
    kn, un = rows[rows["is_known"]], rows[~rows["is_known"]]

    print(f"\n=== Baseline: what the classifier says about {len(un)} unknown images ===")
    p_max = un["msp"]
    print(f"Mean max-probability: unknown {p_max.mean():.2f}  vs. known {kn['msp'].mean():.2f}")
    print(f"Unknowns predicted with max-probability > 0.9: {(p_max > 0.9).sum()} of {len(un)}")
    print("Predicted class by unknown category (rows) -- every unknown is forced into a known class:")
    print(pd.crosstab(un["category"], un["pred"]).reindex(OOD_CATEGORIES))

    print(f"\n=== Known vs. unknown separation ({len(kn)} known, {len(un)} unknown validation images) ===")
    print("AUROC: P(random known image scores higher than random unknown). 0.5 = no separation.")
    print("FPR@95: share of unknowns accepted when the threshold keeps 95% of known images.")
    table = []
    for s in SCORES:
        auc, lo, hi = auroc_with_ci(kn[s].to_numpy(), un[s].to_numpy())
        fpr, _ = fpr_at_tpr(kn[s].to_numpy(), un[s].to_numpy())
        row = {"score": SCORE_LABELS[s], "AUROC": auc, "95% CI": f"[{lo:.2f}, {hi:.2f}]", "FPR@95": fpr}
        for c in OOD_CATEGORIES:
            sub = un.loc[un["category"] == c, s].to_numpy()
            y = np.r_[np.ones(len(kn)), np.zeros(len(sub))]
            row[f"AUROC {c.replace('people_', '')} (n={len(sub)})"] = roc_auc_score(y, np.r_[kn[s], sub])
        table.append(row)
    print(pd.DataFrame(table).set_index("score").to_string(float_format=lambda v: f"{v:.3f}"))


def save_plots(rows: pd.DataFrame, run: str, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"known": config.COLORS["blue"], "people_bystander": config.COLORS["red"],
              "people_lookalike": config.COLORS["yellow"], "monsters": "#555555",
              "animals": "#9C9C9C", "scenes": "#D0D0D0"}
    kn, un = rows[rows["is_known"]], rows[~rows["is_known"]]

    # --- Score distributions: strip plot, one row per group ---
    fig, axes = plt.subplots(1, len(SCORES), figsize=(4.2 * len(SCORES), 3.8))
    groups = ["known"] + OOD_CATEGORIES
    for ax, s in zip(axes, SCORES):
        for gi, g in enumerate(groups):
            vals = kn[s] if g == "known" else un.loc[un["category"] == g, s]
            jitter = np.random.default_rng(gi).uniform(-0.25, 0.25, len(vals))
            ax.scatter(vals, gi + jitter, s=14, alpha=0.8, color=colors[g], edgecolor="none")
        thr = np.quantile(kn[s], 0.05)
        ax.axvline(thr, color="black", linestyle="--", linewidth=1)
        ax.set_yticks(range(len(groups)), [g.replace("people_", "") for g in groups], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(SCORE_LABELS[s], fontsize=10)
        ax.set_xlabel("score (higher = more 'known')", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{run}: dashed line = threshold keeping 95% of known images", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "scores.png", dpi=110)
    plt.close(fig)

    # --- Accuracy on known images vs. coverage (reject lowest-scoring first) ---
    fig, ax = plt.subplots(figsize=(6, 4.2))
    line_colors = [config.COLORS["blue"], config.COLORS["red"], config.COLORS["yellow"], "#555555"]
    for s, c in zip(SCORES, line_colors):
        order = kn.sort_values(s, ascending=False)["correct"].to_numpy()
        n_kept = np.arange(1, len(order) + 1)
        ax.plot(n_kept / len(order), np.cumsum(order) / n_kept, color=c, label=SCORE_LABELS[s])
    ax.set_xlabel("coverage (share of known images accepted)")
    ax.set_ylabel("accuracy on accepted known images")
    ax.set_xlim(0, 1.02)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{run}: rejecting more raises accuracy on what's kept", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "coverage.png", dpi=110)
    plt.close(fig)
    print(f"saved {(out_dir / 'scores.png').relative_to(config.PROJECT_ROOT)} and coverage.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("evaluate", help="baseline behavior + compare rejection scores on validation")
    p.add_argument("runs", nargs="+", help="training runs, e.g. finetune-v2 frozen-v2")
    args = parser.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    if args.command == "evaluate":
        for run in args.runs:
            evaluate_run(run)


if __name__ == "__main__":
    main()
