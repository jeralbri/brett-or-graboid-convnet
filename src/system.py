"""The two-path system: friends via FaceNet, graboids via ConvNeXt, everything else "unknown".

    uv run python -m src.system fit-evaluate          # choose thresholds on validation, evaluate end to end
    uv run python -m src.system fit-evaluate --tpr 0.90
    uv run python -m src.system locked --split validation   # dry run: must reproduce validation
    uv run python -m src.system locked --split test         # Stage 8: run ONCE

    image -> YuNet: largest face (score >= 0.7)?
      yes -> aligned 160px crop -> FaceNet -> head picks the friend;
             kNN similarity to the friends' training faces >= tau_face   ? friend : unknown
      no  -> ConvNeXt (finetune-v2) embedding;
             kNN similarity to the training graboids        >= tau_noface ? graboid : unknown

Uses VALIDATION data only (data/validation, data/ood/validation). Test is untouched.
Thresholds are saved to outputs/system/thresholds.json for Stage 8 (test) and Stage 9 (predict).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src import config
from src.data import build_transforms, get_data_config
from src.evaluate import load_trained_model
from src.face_id import FACENET_DIR, FRIENDS, aligned_face, build_face_model, detect_with_landmarks, face_transforms
from src.faces import get_detector
from src.ood import OOD_CATEGORIES
from src.train import RUNS_DIR

FACE_RUN = "facenet-frozen"
NOFACE_RUN = "finetune-v2"
FACE_K = 5      # neighbors for face verification (115 friend training faces)
GRABOID_K = 3   # neighbors for the graboid check (only 17 training graboids)
SYSTEM_DIR = config.OUTPUT_DIR / "system"
UNKNOWN = "unknown"


def knn_similarity(query_unit: np.ndarray, gallery_unit: np.ndarray, k: int) -> np.ndarray:
    """Mean cosine similarity to the k most similar gallery embeddings (all unit length)."""
    sims = query_unit @ gallery_unit.T
    return np.sort(sims, axis=1)[:, -k:].mean(axis=1)


class TwoPathSystem:
    def __init__(self, thresholds: dict | None = None):
        self.device = config.get_device()
        self.detector = get_detector()
        # Face path: frozen FaceNet + trained 5-friend head.
        self.face_model = build_face_model(RUNS_DIR / FACE_RUN / "best.pt").to(self.device).eval()
        self.face_tf = face_transforms(train=False)
        # No-face path: the ConvNeXt classifier's embedding (original data variant).
        self.noface_model = load_trained_model(NOFACE_RUN)
        self.noface_tf = build_transforms(get_data_config(), train=False)
        self.thresholds = thresholds or {}
        self._build_galleries()

    # ---- embeddings ----
    @torch.no_grad()
    def face_embed(self, crops: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        x = torch.stack([self.face_tf(c) for c in crops]).to(self.device)
        e = self.face_model.embed(x)
        return F.normalize(e, dim=1).cpu().numpy(), self.face_model.head(e).softmax(dim=1).cpu().numpy()

    @torch.no_grad()
    def noface_embed(self, imgs: list[Image.Image]) -> np.ndarray:
        x = torch.stack([self.noface_tf(im) for im in imgs]).to(self.device)
        e = self.noface_model.forward_head(self.noface_model.forward_features(x), pre_logits=True)
        return F.normalize(e, dim=1).cpu().numpy()

    def _build_galleries(self) -> None:
        """Reference embeddings from TRAINING images only."""
        files = sorted((FACENET_DIR / "train").rglob("*.jpeg"))
        self.friend_gallery, _ = self.face_embed([Image.open(f).convert("RGB") for f in files])
        g_files = sorted((config.TRAIN_DIR / "graboid").glob("*.jp*g"))
        self.graboid_gallery = self.noface_embed([Image.open(f).convert("RGB") for f in g_files])

    # ---- one image ----
    def route(self, img: Image.Image) -> dict:
        """Scores without any threshold: which path, the candidate label, and its score."""
        found = detect_with_landmarks(img, self.detector)
        if found is not None:
            box, lm, _ = found
            unit, probs = self.face_embed([aligned_face(img, box, lm)])
            return {"path": "face", "candidate": FRIENDS[int(probs[0].argmax())],
                    "score": float(knn_similarity(unit, self.friend_gallery, FACE_K)[0]),
                    "head_prob": float(probs[0].max())}
        unit = self.noface_embed([img])
        return {"path": "no-face", "candidate": "graboid",
                "score": float(knn_similarity(unit, self.graboid_gallery, GRABOID_K)[0]), "head_prob": None}

    def decide(self, r: dict) -> str:
        tau = self.thresholds["face" if r["path"] == "face" else "noface"]
        return r["candidate"] if r["score"] >= tau else UNKNOWN

    def predict(self, img: Image.Image) -> dict:
        r = self.route(img.convert("RGB"))
        r["label"] = self.decide(r)
        r["threshold"] = self.thresholds["face" if r["path"] == "face" else "noface"]
        return r


# ---------------------------------------------------------------------------
# Threshold selection + end-to-end evaluation on validation
# ---------------------------------------------------------------------------
def score_split(system: TwoPathSystem, split: str = "validation") -> pd.DataFrame:
    """Route every known image in data/<split> and unknown image in data/ood/<split> (no thresholds)."""
    rows = []
    for cls in config.CLASS_NAMES:
        for f in sorted((config.DATA_DIR / split / cls).glob("*.jp*g")):
            rows.append({"file": f"{split}/{cls}/{f.name}", "truth": cls, "is_known": True,
                         "category": cls, **system.route(Image.open(f).convert("RGB"))})
    for cat in OOD_CATEGORIES:
        for f in sorted((config.OOD_DIR / split / cat).glob("*.jp*g")):
            rows.append({"file": f"ood/{split}/{cat}/{f.name}", "truth": UNKNOWN, "is_known": False,
                         "category": cat, **system.route(Image.open(f).convert("RGB"))})
    return pd.DataFrame(rows)


def graboid_loo_scores(system: TwoPathSystem) -> np.ndarray:
    """Each training graboid scored against the OTHER training graboids (leave-one-out)."""
    g = system.graboid_gallery
    sims = g @ g.T
    np.fill_diagonal(sims, -np.inf)  # exclude itself
    return np.sort(sims, axis=1)[:, -GRABOID_K:].mean(axis=1)


def choose_thresholds(df: pd.DataFrame, loo_graboid: np.ndarray, tpr: float) -> dict:
    """Keep `tpr` of true positives on each path.

    Face: friend validation photos that reached the face path with the RIGHT candidate.
    No-face: validation graboids pooled with leave-one-out training-graboid scores, because
    a percentile of 4 validation graboids alone would be meaningless.
    """
    face_pos = df[df["is_known"] & (df["path"] == "face") & (df["candidate"] == df["truth"])]["score"]
    val_graboid = df[(df["truth"] == "graboid") & (df["path"] == "no-face")]["score"].to_numpy()
    noface_pos = np.r_[val_graboid, loo_graboid]
    return {"face": float(np.quantile(face_pos, 1 - tpr)), "noface": float(np.quantile(noface_pos, 1 - tpr)),
            "tpr_target": tpr, "n_face_pos": int(len(face_pos)), "n_noface_pos": int(len(noface_pos))}


def apply(df: pd.DataFrame, thr: dict) -> pd.Series:
    tau = np.where(df["path"] == "face", thr["face"], thr["noface"])
    return pd.Series(np.where(df["score"] >= tau, df["candidate"], UNKNOWN), index=df.index)


def summarize(df: pd.DataFrame, label: pd.Series) -> dict:
    kn, un = df["is_known"], ~df["is_known"]
    return {"known_correct": float((label[kn] == df.loc[kn, "truth"]).mean()),
            "known_wrong_label": float(((label[kn] != df.loc[kn, "truth"]) & (label[kn] != UNKNOWN)).mean()),
            "known_rejected": float((label[kn] == UNKNOWN).mean()),
            "unknown_rejected": float((label[un] == UNKNOWN).mean())}


def fit_evaluate(tpr: float) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    system = TwoPathSystem()
    df = score_split(system, "validation")
    loo = graboid_loo_scores(system)
    thr = choose_thresholds(df, loo, tpr)
    df["label"] = apply(df, thr)
    SYSTEM_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SYSTEM_DIR / "validation_predictions.csv", index=False)
    (SYSTEM_DIR / "thresholds.json").write_text(json.dumps(
        {**thr, "face_run": FACE_RUN, "noface_run": NOFACE_RUN, "face_k": FACE_K, "graboid_k": GRABOID_K}, indent=2))

    kn, un = df[df["is_known"]], df[~df["is_known"]]
    print("=== Routing: which path each validation image took ===")
    print(pd.crosstab(df["category"], df["path"]).reindex(config.CLASS_NAMES + OOD_CATEGORIES))
    print(f"\n=== Thresholds (keep {tpr:.0%} of true positives on each path) ===")
    print(f"tau_face   = {thr['face']:.3f}   (from {thr['n_face_pos']} friend validation faces)")
    print(f"tau_noface = {thr['noface']:.3f}   (from {thr['n_noface_pos']} graboid scores: "
          f"4 validation + {len(loo)} leave-one-out training)")

    print(f"\n=== Known images ({len(kn)}): final answer (rows = truth) ===")
    print(pd.crosstab(kn["truth"], kn["label"]).reindex(index=config.CLASS_NAMES, fill_value=0))
    print(f"\n=== Unknown images ({len(un)}): final answer (rows = category) ===")
    print(pd.crosstab(un["category"], un["label"]).reindex(index=OOD_CATEGORIES, fill_value=0))
    s = summarize(df, df["label"])
    print(f"\nKnown:   correct {s['known_correct']:.1%}, wrong label {s['known_wrong_label']:.1%}, "
          f"rejected as unknown {s['known_rejected']:.1%}")
    print(f"Unknown: correctly rejected {s['unknown_rejected']:.1%}, accepted as a friend/graboid "
          f"{1 - s['unknown_rejected']:.1%}")
    leaks = df[~df["is_known"] & (df["label"] != UNKNOWN)]
    if len(leaks):
        print("Unknowns accepted:"); print(leaks[["file", "path", "label", "score"]].to_string(index=False))
    misses = df[df["is_known"] & (df["label"] != df["truth"])]
    if len(misses):
        print("Known images not answered correctly:")
        print(misses[["file", "path", "candidate", "label", "score"]].to_string(index=False))

    # ---- the tradeoff: sweep the target ----
    print("\n=== Tradeoff: stricter thresholds reject more strangers AND more real photos ===")
    curve = []
    for t in [0.80, 0.85, 0.90, 0.95, 0.97, 1.00]:
        th = choose_thresholds(df, loo, t)
        curve.append({"tpr_target": t, "tau_face": th["face"], "tau_noface": th["noface"],
                      **summarize(df, apply(df, th))})
    curve = pd.DataFrame(curve)
    print(curve.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    curve.to_csv(SYSTEM_DIR / "tradeoff.csv", index=False)
    save_tradeoff_plot(curve, tpr)
    print(f"\nSaved thresholds to {(SYSTEM_DIR / 'thresholds.json').relative_to(config.PROJECT_ROOT)}")


def save_tradeoff_plot(curve: pd.DataFrame, chosen: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    x = 1 - curve["unknown_rejected"]
    ax.plot(x, curve["known_correct"], marker="o", color=config.COLORS["blue"], label="known answered correctly")
    ax.plot(x, curve["known_rejected"], marker="o", color=config.COLORS["red"], label="known rejected as unknown")
    for _, r in curve.iterrows():
        ax.annotate(f"{r['tpr_target']:.0%}", (1 - r["unknown_rejected"], r["known_correct"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7)
    sel = curve[curve["tpr_target"] == chosen]
    if len(sel):
        ax.axvline(1 - sel["unknown_rejected"].iloc[0], color=config.COLORS["yellow"], linewidth=3, alpha=0.7,
                   label=f"chosen target ({chosen:.0%})")
    ax.set_xlabel("share of unknown images accepted (false positives)")
    ax.set_ylabel("share of known validation images")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Two-path system on validation: strictness tradeoff\n(labels = target share of true positives kept)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(SYSTEM_DIR / "tradeoff.png", dpi=110)
    plt.close(fig)
    print(f"saved {(SYSTEM_DIR / 'tradeoff.png').relative_to(config.PROJECT_ROOT)}")


# ---------------------------------------------------------------------------
# Locked evaluation: thresholds read from disk, never re-chosen (Stage 8)
# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n: well behaved even at 0/n or n/n,
    where the textbook Wald interval collapses to zero width."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)  # clip float noise (e.g. -0.0)


def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.1%}  [{lo:.1%}, {hi:.1%}]" if n else "n/a"


def locked(split: str) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    thr = json.loads((SYSTEM_DIR / "thresholds.json").read_text())
    system = TwoPathSystem(thresholds=thr)
    df = score_split(system, split)
    df["label"] = apply(df, thr)
    df.to_csv(SYSTEM_DIR / f"{split}_locked_predictions.csv", index=False)
    kn, un = df[df["is_known"]], df[~df["is_known"]]
    print(f"######## Locked evaluation on '{split}' ########")
    print(f"Thresholds (from validation, unchanged): tau_face = {thr['face']:.3f}, tau_noface = {thr['noface']:.3f} "
          f"(target {thr['tpr_target']:.0%})\n")
    print("=== Routing ===")
    print(pd.crosstab(df["category"], df["path"]).reindex([c for c in config.CLASS_NAMES + OOD_CATEGORIES
                                                            if c in set(df["category"])]))
    print(f"\n=== 1. Known images ({len(kn)}): final answer (rows = truth) ===")
    print(pd.crosstab(kn["truth"], kn["label"]).reindex(index=config.CLASS_NAMES, fill_value=0))
    ok = kn["label"] == kn["truth"]
    wrong = (kn["label"] != kn["truth"]) & (kn["label"] != UNKNOWN)
    rej = kn["label"] == UNKNOWN
    print(f"\nCorrect:            {rate(int(ok.sum()), len(kn))}")
    print(f"Wrong name:         {rate(int(wrong.sum()), len(kn))}")
    print(f"Rejected (unknown): {rate(int(rej.sum()), len(kn))}")
    print("Per class, correct:")
    for c in config.CLASS_NAMES:
        m = kn["truth"] == c
        print(f"  {c:<9} {rate(int(ok[m].sum()), int(m.sum()))}")
    print(f"\n=== 2. Unknown images ({len(un)}): rejected as unknown ===")
    r = un["label"] == UNKNOWN
    print(f"Overall: {rate(int(r.sum()), len(un))}")
    for c in OOD_CATEGORIES:
        m = un["category"] == c
        print(f"  {c:<17} {rate(int(r[m].sum()), int(m.sum()))}")
    print(pd.crosstab(un["category"], un["label"]).reindex(index=OOD_CATEGORIES, fill_value=0))
    bad = df[(df["is_known"] & ~ok) | (~df["is_known"] & ~r)]
    if len(bad):
        print("\nEvery error (known answered wrongly or rejected; unknown accepted):")
        print(bad[["file", "path", "candidate", "label", "score"]].to_string(index=False))
    print(f"\nSaved per-image results to {(SYSTEM_DIR / f'{split}_locked_predictions.csv').relative_to(config.PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fit-evaluate", help="choose thresholds on validation and evaluate the full system")
    p.add_argument("--tpr", type=float, default=0.95, help="share of true positives to keep on each path")
    p = sub.add_parser("locked", help="evaluate with the SAVED thresholds (no re-fitting)")
    p.add_argument("--split", choices=["validation", "test"], required=True)
    args = parser.parse_args()
    if args.command == "fit-evaluate":
        fit_evaluate(args.tpr)
    elif args.command == "locked":
        locked(args.split)


if __name__ == "__main__":
    main()
