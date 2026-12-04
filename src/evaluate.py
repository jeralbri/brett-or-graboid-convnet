"""Metrics, confusion matrix, calibration, error analysis (Stage 5).

All evaluation here uses the VALIDATION set. The test set is not touched.

    uv run python -m src.evaluate compare frozen-baseline finetune-last-stage
    uv run python -m src.evaluate calibrate frozen-baseline finetune-last-stage
    uv run python -m src.evaluate errors frozen-baseline finetune-last-stage

Outputs go to outputs/eval/:
    <run>_val_predictions.csv   one row per image: true class, prediction,
                                per-image log-loss, probabilities, raw logits
    temperatures.json           fitted temperature per run (used in Stage 6)
    reliability.png             reliability diagrams, raw vs temperature-scaled
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src import config
from src.data import build_datasets, make_loader
from src.model import build_model

EVAL_DIR = config.OUTPUT_DIR / "eval"
RUNS_DIR = config.OUTPUT_DIR / "runs"
N_BOOTSTRAP = 10_000


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def run_data_variant(run_name: str) -> str:
    """The data variant a run was trained on ('original' for runs before Stage 7)."""
    cfg = RUNS_DIR / run_name / "config.json"
    return json.loads(cfg.read_text()).get("data", "original") if cfg.exists() else "original"


def image_key(path) -> str:
    """Path relative to data/, without the variant prefix, e.g. 'validation/amy/amy-25-cropped.jpeg'.

    The same image has this key under every data variant, so runs pair by image.
    """
    rel = str(path).split("/data/", 1)[1]
    rel = rel.removeprefix("faces/").removeprefix("facenet/")
    return rel.rsplit(".", 1)[0] + ".jpeg" if rel.lower().endswith((".jpg", ".png")) else rel


def load_trained_model(run_name: str) -> torch.nn.Module:
    """The best checkpoint of a training run, ready for inference."""
    ckpt_path = RUNS_DIR / run_name / "best.pt"
    # pretrained=False: skip loading ImageNet weights, since the checkpoint
    # replaces every tensor anyway. trainable= doesn't matter for inference.
    model = build_model(trainable="head", pretrained=False, init_from=ckpt_path)
    return model.to(config.get_device()).eval()


@torch.no_grad()
def predict_validation(run_name: str) -> pd.DataFrame:
    """Per-image logits, probabilities, prediction, and log-loss on validation."""
    device = config.get_device()
    model = load_trained_model(run_name)
    # Deterministic evaluation transform, on the data variant this run was trained on.
    ds = build_datasets(variant=run_data_variant(run_name))["validation"]
    loader = make_loader(ds, shuffle=False)  # fixed order, so rows line up with ds.samples

    logits = torch.cat([model(x.to(device)).cpu() for x, _ in loader])
    labels = torch.tensor(ds.targets)
    probs = logits.softmax(dim=1)
    # Per-image cross-entropy = -log P(true class). reduction="none" keeps one
    # value per image instead of averaging, which the paired comparison needs.
    losses = F.cross_entropy(logits, labels, reduction="none")

    df = pd.DataFrame({
        "path": [image_key(p) for p, _ in ds.samples],
        "true": [config.CLASS_NAMES[i] for i in labels],
        "pred": [config.CLASS_NAMES[i] for i in logits.argmax(dim=1)],
        "p_true": probs[torch.arange(len(labels)), labels].numpy(),
        "p_max": probs.max(dim=1).values.numpy(),
        "log_loss": losses.numpy(),
    })
    df["correct"] = df["true"] == df["pred"]
    for k, name in enumerate(config.CLASS_NAMES):
        df[f"prob_{name}"] = probs[:, k].numpy()
    for k, name in enumerate(config.CLASS_NAMES):
        df[f"logit_{name}"] = logits[:, k].numpy()  # kept for temperature scaling (step 2)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(EVAL_DIR / f"{run_name}_val_predictions.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def per_class_table(df: pd.DataFrame) -> pd.DataFrame:
    precision, recall, _, support = precision_recall_fscore_support(
        df["true"], df["pred"], labels=config.CLASS_NAMES, zero_division=0)
    return pd.DataFrame({
        "n": support,
        # Recall: of the images that ARE this class, the share predicted as it.
        "recall": recall,
        # Precision: of the images PREDICTED as this class, the share that are it.
        "precision": precision,
        "mean_log_loss": df.groupby("true")["log_loss"].mean().reindex(config.CLASS_NAMES),
    }, index=config.CLASS_NAMES)


def print_confusion(df: pd.DataFrame, title: str) -> None:
    cm = confusion_matrix(df["true"], df["pred"], labels=config.CLASS_NAMES)
    print(f"\n{title} (rows = true class, columns = predicted)")
    print(pd.DataFrame(cm, index=config.CLASS_NAMES, columns=config.CLASS_NAMES))


def bootstrap_mean_ci(d: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of per-image values (resampling images)."""
    rng = np.random.default_rng(config.SEED)
    idx = rng.integers(0, len(d), size=(N_BOOTSTRAP, len(d)))  # resample images with replacement
    boot_means = d[idx].mean(axis=1)
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(boot_means, [tail, 100 - tail])
    return float(lo), float(hi)


def paired_comparison(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str) -> None:
    assert (a["path"] == b["path"]).all(), "rows must be the same images in the same order"
    n = len(a)

    # --- Log-loss: paired bootstrap of the mean per-image difference ---
    d = (b["log_loss"] - a["log_loss"]).to_numpy()  # negative = model b better on that image
    lo, hi = bootstrap_mean_ci(d)
    share_b_better = (d < 0).mean()

    print(f"\n=== Paired comparison on the same {n} validation images ===")
    print(f"Mean log-loss:  {name_a} {a['log_loss'].mean():.4f}   {name_b} {b['log_loss'].mean():.4f}")
    print(f"Mean difference ({name_b} - {name_a}): {d.mean():+.4f}   "
          f"95% paired bootstrap CI [{lo:+.4f}, {hi:+.4f}]  ({N_BOOTSTRAP:,} resamples)")
    print(f"{name_b} has lower loss on {share_b_better:.0%} of images "
          f"({(d < 0).sum()} of {n}); median difference {np.median(d):+.4f}")
    print("Largest per-image differences (negative = fine-tuned better):")
    biggest = pd.DataFrame({"path": a["path"], "true": a["true"], "diff": d,
                            f"loss_{name_a}": a["log_loss"], f"loss_{name_b}": b["log_loss"]})
    biggest = biggest.reindex(biggest["diff"].abs().sort_values(ascending=False).index).head(5)
    print(biggest.round(3).to_string(index=False))

    # --- Accuracy: McNemar's exact test on discordant images ---
    only_a = int((a["correct"] & ~b["correct"]).sum())
    only_b = int((~a["correct"] & b["correct"]).sum())
    print(f"\nAccuracy: {name_a} {a['correct'].sum()}/{n}, {name_b} {b['correct'].sum()}/{n}")
    print(f"Discordant images: right only under {name_a}: {only_a}; right only under {name_b}: {only_b}")
    if only_a + only_b > 0:
        # Under H0 (equal accuracy) each discordant image is a fair coin flip.
        p = binomtest(only_b, only_a + only_b, 0.5).pvalue
        print(f"McNemar exact test (two-sided): p = {p:.3f}")
    else:
        print("No discordant images: the two models make identical right/wrong calls.")


def compare(run_a: str, run_b: str) -> None:
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    a, b = predict_validation(run_a), predict_validation(run_b)

    print("=== Per-class metrics on validation ===")
    table = pd.concat({run_a: per_class_table(a), run_b: per_class_table(b)}, axis=1)
    print(table.round(2))
    for name, df in [(run_a, a), (run_b, b)]:
        print_confusion(df, f"Confusion matrix: {name}")
    paired_comparison(a, b, run_a, run_b)
    print(f"\nPer-image predictions saved to {EVAL_DIR.relative_to(config.PROJECT_ROOT)}/")


# ---------------------------------------------------------------------------
# Calibration and temperature scaling
# ---------------------------------------------------------------------------
def load_val_predictions(run_name: str) -> pd.DataFrame:
    path = EVAL_DIR / f"{run_name}_val_predictions.csv"
    return pd.read_csv(path) if path.exists() else predict_validation(run_name)


def logits_and_labels(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    logits = df[[f"logit_{c}" for c in config.CLASS_NAMES]].to_numpy()
    labels = df["true"].map(config.CLASS_NAMES.index).to_numpy()
    return logits, labels


def per_image_loss(logits: np.ndarray, labels: np.ndarray, T: float) -> np.ndarray:
    """-log P(true class) after dividing logits by temperature T."""
    return -log_softmax(logits / T, axis=1)[np.arange(len(labels)), labels]


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Maximum-likelihood temperature: the T minimizing mean log-loss.

    Optimized over log T, so T stays positive; bounds allow T in [0.05, 20].
    """
    res = minimize_scalar(lambda log_t: per_image_loss(logits, labels, np.exp(log_t)).mean(),
                          bounds=(np.log(0.05), np.log(20)), method="bounded")
    return float(np.exp(res.x))


def loo_temperature_losses(logits: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-out: fit T on the other n-1 images, score the held-out image with it.

    Returns (per-image losses, per-image temperatures). This is the honest estimate
    of how much temperature scaling helps on images T was not fit to.
    """
    n = len(labels)
    losses, temps = np.empty(n), np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        temps[i] = fit_temperature(logits[keep], labels[keep])
        losses[i] = per_image_loss(logits[i:i + 1], labels[i:i + 1], temps[i])[0]
    return losses, temps


def calibration_summary(probs: np.ndarray, labels: np.ndarray, n_bins: int = 5) -> dict:
    """Confidence vs. accuracy, overall and by confidence bin (for ECE and plots)."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    # Equal-width bins on [1/K, 1]: confidence can't be below 1/K (uniform guess).
    edges = np.linspace(1 / probs.shape[1], 1, n_bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    bins = []
    for b in range(n_bins):
        m = which == b
        if m.any():
            bins.append({"conf": conf[m].mean(), "acc": correct[m].mean(), "n": int(m.sum())})
    # ECE: bin-size-weighted average |confidence - accuracy|.
    ece = sum(abs(bn["conf"] - bn["acc"]) * bn["n"] for bn in bins) / len(labels)
    return {"mean_conf": conf.mean(), "acc": correct.mean(), "gap": conf.mean() - correct.mean(),
            "ece": ece, "bins": bins}


def softmax_np(z: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(z, axis=1))


def calibrate(runs: list[str]) -> None:
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    rows, loo_losses, temperatures, plot_data = [], {}, {}, {}

    n = None
    for run in runs:
        df = load_val_predictions(run)
        logits, labels = logits_and_labels(df)
        n = len(labels)
        T = fit_temperature(logits, labels)
        loo_loss, loo_T = loo_temperature_losses(logits, labels)
        raw = calibration_summary(softmax_np(logits), labels)
        cal = calibration_summary(softmax_np(logits / T), labels)

        temperatures[run] = T
        loo_losses[run] = loo_loss
        plot_data[run] = (raw, cal, T)
        rows.append({
            "run": run,
            f"T (all {n})": T,
            "T range (LOO)": f"{loo_T.min():.2f}-{loo_T.max():.2f}",
            "loss raw": per_image_loss(logits, labels, 1.0).mean(),
            "loss T in-sample": per_image_loss(logits, labels, T).mean(),
            "loss T LOO": loo_loss.mean(),
            "accuracy": raw["acc"],
            "mean conf raw": raw["mean_conf"],
            "mean conf T": cal["mean_conf"],
            "ECE raw": raw["ece"],
            "ECE T": cal["ece"],
        })

    print("=== Temperature scaling on validation (T > 1 = model was overconfident) ===")
    print(f"loss T LOO is the honest number: each image scored with a T fit on the other {n - 1}.")
    print("Accuracy is the same before and after: dividing logits by T never changes the argmax.\n")
    print(pd.DataFrame(rows).set_index("run").T.to_string(float_format=lambda v: f"{v:.3f}"))

    if len(runs) == 2:
        a, b = runs
        d = loo_losses[b] - loo_losses[a]
        lo, hi = bootstrap_mean_ci(d)
        print(f"\n=== Paired comparison after calibration (LOO temperature) ===")
        print(f"Mean difference ({b} - {a}): {d.mean():+.4f}   95% paired bootstrap CI [{lo:+.4f}, {hi:+.4f}]")
        print(f"{b} has lower calibrated loss on {(d < 0).sum()} of {len(d)} images; "
              f"median difference {np.median(d):+.4f}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "temperatures.json").write_text(json.dumps(temperatures, indent=2))
    save_reliability_diagrams(plot_data, n)


def save_reliability_diagrams(plot_data: dict, n_images: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(plot_data), figsize=(5.2 * len(plot_data), 4.8), squeeze=False)
    for ax, (run, (raw, cal, T)) in zip(axes[0], plot_data.items()):
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="perfect calibration")
        for summary, color, label in [(raw, config.COLORS["blue"], "raw"),
                                      (cal, config.COLORS["red"], f"temperature-scaled (T={T:.2f})")]:
            conf = [b["conf"] for b in summary["bins"]]
            acc = [b["acc"] for b in summary["bins"]]
            ax.plot(conf, acc, marker="o", color=color, label=f"{label}, ECE {summary['ece']:.3f}")
            for b in summary["bins"]:
                ax.annotate(f"n={b['n']}", (b["conf"], b["acc"]), textcoords="offset points",
                            xytext=(4, -10), fontsize=7, color=color)
        ax.set_xlim(0.1, 1.02)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("mean confidence in bin (max probability)")
        ax.set_ylabel("accuracy in bin")
        ax.set_title(run, fontweight="bold")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Reliability on validation ({n_images} images, 5 bins): below the diagonal = overconfident",
                 fontsize=10)
    fig.tight_layout()
    out = EVAL_DIR / "reliability.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"\nTemperatures saved to {(EVAL_DIR / 'temperatures.json').relative_to(config.PROJECT_ROOT)}")
    print(f"saved {out.relative_to(config.PROJECT_ROOT)}")


# ---------------------------------------------------------------------------
# Error gallery
# ---------------------------------------------------------------------------
def top_k_text(row: pd.Series, k: int = 2) -> str:
    probs = row[[f"prob_{c}" for c in config.CLASS_NAMES]].astype(float)
    top = probs.sort_values(ascending=False).head(k)
    return ", ".join(f"{name.removeprefix('prob_')} {p:.2f}" for name, p in top.items())


def error_gallery(run_a: str, run_b: str, max_images: int = 8) -> None:
    """Images either model gets wrong, then the least-confident correct ones."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    a, b = load_val_predictions(run_a), load_val_predictions(run_b)
    both = a[["path", "true"]].copy()
    both["wrong_a"], both["wrong_b"] = ~a["correct"], ~b["correct"]
    both["worst_loss"] = np.maximum(a["log_loss"], b["log_loss"])
    # Order: wrong under both, wrong under one, then correct-but-uncertain by loss.
    both["n_wrong"] = both["wrong_a"].astype(int) + both["wrong_b"].astype(int)
    chosen = both.sort_values(["n_wrong", "worst_loss"], ascending=False).head(max_images)

    print(f"=== Validation images: wrong under either model, then highest loss "
          f"({len(chosen)} shown) ===")
    table = pd.DataFrame({
        "image": chosen["path"].str.replace("validation/", "").str.replace("-cropped.jpeg", ""),
        "wrong under": chosen["n_wrong"].map({2: "both", 1: "one", 0: "neither"}),
        f"{run_a} top-2": [top_k_text(a.loc[i]) for i in chosen.index],
        f"{run_b} top-2": [top_k_text(b.loc[i]) for i in chosen.index],
    })
    print(table.to_string(index=False))

    border = {2: config.COLORS["red"], 1: config.COLORS["yellow"], 0: config.COLORS["blue"]}
    n_cols = 4
    n_rows = int(np.ceil(len(chosen) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.4, n_rows * 4.2), squeeze=False)
    axes = axes.ravel()
    for ax, (i, row) in zip(axes, chosen.iterrows()):
        with Image.open(config.DATA_DIR / row["path"]) as img:
            img = img.convert("RGB")
            img.thumbnail((400, 400))
            ax.imshow(img)
        for spine in ax.spines.values():
            spine.set_edgecolor(border[row["n_wrong"]])
            spine.set_linewidth(5)
        ax.set_xticks([])
        ax.set_yticks([])
        name = row["path"].split("/")[-1].replace("-cropped.jpeg", "")
        ax.set_title(f"{name}  (true: {row['true']})", fontsize=9, fontweight="bold")
        ax.set_xlabel(f"frozen: {top_k_text(a.loc[i])}\nfine-tuned: {top_k_text(b.loc[i])}", fontsize=8)
    for ax in axes[len(chosen):]:
        ax.axis("off")
    fig.suptitle("Validation errors. Border: red = wrong under both models, yellow = wrong under one, "
                 "blue = correct but uncertain", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = EVAL_DIR / "error_gallery.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"\nsaved {out.relative_to(config.PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("compare", help="per-class metrics for two runs + paired comparison")
    p.add_argument("run_a", help="reference run, e.g. frozen-baseline")
    p.add_argument("run_b", help="challenger run, e.g. finetune-last-stage")
    p = sub.add_parser("calibrate", help="temperature scaling, reliability diagrams, calibrated comparison")
    p.add_argument("runs", nargs="+", help="one or two run names (two = paired calibrated comparison)")
    p = sub.add_parser("errors", help="gallery of validation images either model gets wrong")
    p.add_argument("run_a")
    p.add_argument("run_b")
    args = parser.parse_args()

    if args.command == "compare":
        compare(args.run_a, args.run_b)
    elif args.command == "calibrate":
        calibrate(args.runs)
    elif args.command == "errors":
        error_gallery(args.run_a, args.run_b)


if __name__ == "__main__":
    main()
