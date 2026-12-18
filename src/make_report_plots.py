"""Generate presentation-ready plots for project discussion & report.

Produces inside `outputs/plots/`:
1. `learning_curves.png`         - Mean +/- std train/val accuracy across 5 folds from CSV logs
2. `model_comparison.png`        - 5 individual models vs Equal & Final Weighted Ensemble OOF accuracy
3. `cm_final_ensemble_norm.png`  - Normalized confusion matrix of the final weighted 5-model ensemble
4. `worst_errors_grid.png`       - 3x4 gallery of top-12 highest-confidence ensemble mistakes (from Data/)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from analysis import CLASS_NAMES, EXPECTED_N_CLASSES, plot_confusion_matrix
from ensemble import evaluate_nested_accuracy_oof

PLOTS_DIR = Path("outputs/plots")
OOF_DIR = Path("outputs/oof_preds")
LOGS_DIR = Path("outputs/logs")
FOLDS_CSV = Path("outputs/folds.csv")
MODELS = ["vgg", "resnet", "multiscale_se", "convnext", "hybrid_vit"]
MODEL_META = {
    "vgg": ("CustomVGG", "4.85M"),
    "resnet": ("CustomResNet", "11.22M"),
    "multiscale_se": ("CustomMultiScaleSE", "5.91M"),
    "convnext": ("CustomConvNeXt", "7.46M"),
    "hybrid_vit": ("CustomHybridViT", "0.72M"),
}


def resolve_train_dir() -> Path | None:
    for p in (Path("Data"), Path("data")):
        if p.is_dir():
            return p
    return None


def plot_learning_curves(out_path: Path) -> None:
    logged_models = [
        m for m in MODELS if all((LOGS_DIR / f"{m}_fold{f}.csv").is_file() for f in range(5))
    ]
    if not logged_models:
        print("[SKIP] No complete 5-fold CSV logs found for learning curves.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    colors = {
        "vgg": "#1f77b4",
        "resnet": "#2ca02c",
        "multiscale_se": "#9467bd",
        "convnext": "#d62728",
        "hybrid_vit": "#ff7f0e",
    }

    for m in logged_models:
        dfs = [pd.read_csv(LOGS_DIR / f"{m}_fold{f}.csv") for f in range(5)]
        min_len = min(len(d) for d in dfs)
        epochs = np.arange(1, min_len + 1)
        tr = np.stack([d["accuracy"].to_numpy()[:min_len] * 100 for d in dfs], axis=0)
        va = np.stack([d["val_accuracy"].to_numpy()[:min_len] * 100 for d in dfs], axis=0)
        c = colors.get(m, "#333333")
        label = f"{MODEL_META[m][0]} ({MODEL_META[m][1]})"

        axes[0].plot(epochs, tr.mean(0), label=label, color=c, linewidth=2)
        axes[0].fill_between(epochs, tr.mean(0) - tr.std(0), tr.mean(0) + tr.std(0), color=c, alpha=0.12)

        axes[1].plot(epochs, va.mean(0), label=label, color=c, linewidth=2)
        axes[1].fill_between(epochs, va.mean(0) - va.std(0), va.mean(0) + va.std(0), color=c, alpha=0.12)

    axes[0].set_title("5-Fold Mean Training Accuracy (±1 std)")
    axes[1].set_title("5-Fold Mean Validation Accuracy (±1 std)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_ylim(40, 100.5)
        ax.legend(loc="lower right", fontsize=9)

    fig.suptitle("Training vs Validation Convergence Across Architectures (From Scratch)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved learning curves -> {out_path}")


def plot_model_comparison(
    oofs: Dict[str, np.ndarray],
    y_true: np.ndarray,
    ens_eq_acc: float,
    ens_opt_acc: float,
    out_path: Path,
) -> None:
    labels: List[str] = []
    accs: List[float] = []
    errs: List[int] = []
    bar_colors: List[str] = []

    for m in ["convnext", "hybrid_vit", "multiscale_se", "resnet", "vgg"]:
        p = oofs[m]
        a = float(accuracy_score(y_true, np.argmax(p, axis=1)))
        labels.append(f"{MODEL_META[m][0]} ({MODEL_META[m][1]})")
        accs.append(a * 100.0)
        errs.append(int(np.sum(np.argmax(p, axis=1) != y_true)))
        bar_colors.append("#4c78a8")

    labels.append("Equal 5-Model Ensemble")
    accs.append(ens_eq_acc * 100.0)
    errs.append(int(round((1.0 - ens_eq_acc) * len(y_true))))
    bar_colors.append("#f58518")

    labels.append("Final Nested-Weighted 5-Model Ensemble")
    accs.append(ens_opt_acc * 100.0)
    errs.append(int(round((1.0 - ens_opt_acc) * len(y_true))))
    bar_colors.append("#2ca02c")

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, accs, color=bar_colors, edgecolor="black", linewidth=0.5, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(90.0, 99.6)
    ax.set_xlabel("5-Fold Out-of-Fold Accuracy (%)")
    ax.set_title("5-Fold OOF Accuracy Comparison: Individual From-Scratch Models vs Ensembles", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, a, e in zip(bars, accs, errs):
        ax.text(
            bar.get_width() + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{a:.2f}%  ({e} errors)",
            va="center",
            fontsize=9,
            fontweight="bold" if a >= 98.3 else "normal",
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved model comparison -> {out_path}")


def plot_worst_errors_gallery(
    folds_df: pd.DataFrame,
    ens_probs: np.ndarray,
    out_path: Path,
    n_show: int = 12,
) -> None:
    train_dir = resolve_train_dir()
    if train_dir is None:
        print("[SKIP] Train image folder not found locally; skipping visual error gallery.")
        return

    y_true = folds_df["label_idx"].to_numpy()
    y_pred = np.argmax(ens_probs, axis=1)
    pred_conf = ens_probs[np.arange(len(y_true)), y_pred]
    true_conf = ens_probs[np.arange(len(y_true)), y_true]

    wrong_idx = np.where(y_true != y_pred)[0]
    order = wrong_idx[np.argsort(-pred_conf[wrong_idx])][:n_show]

    cols = 4
    rows = (len(order) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, idx in zip(axes, order):
        img_id = str(folds_df.loc[idx, "image_id"])
        img_path = train_dir / f"{img_id}.jpg"
        with Image.open(img_path) as im:
            ax.imshow(im.convert("RGB"))
        t_lbl = CLASS_NAMES[y_true[idx]]
        p_lbl = CLASS_NAMES[y_pred[idx]]
        ax.set_title(
            f"True: {t_lbl} ({true_conf[idx]:.2f})\nPred: {p_lbl} ({pred_conf[idx]:.2f})",
            fontsize=8.5,
            color="#b22222",
        )
        ax.axis("off")

    for ax in axes[len(order):]:
        ax.axis("off")

    fig.suptitle(
        "Top-12 Highest-Confidence Misclassifications (Final 5-Model Weighted Ensemble)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved worst errors gallery -> {out_path}")


def main() -> None:
    folds_df = pd.read_csv(FOLDS_CSV, dtype={"image_id": str})
    y_true = folds_df["label_idx"].to_numpy(dtype=np.int64)
    oofs = {m: np.load(OOF_DIR / f"{m}.npy") for m in MODELS}
    oof_list = [oofs[m] for m in MODELS]

    eq_oof = np.mean(oof_list, axis=0).astype(np.float32)
    eq_acc = float(accuracy_score(y_true, np.argmax(eq_oof, axis=1)))

    nested_acc, weights = evaluate_nested_accuracy_oof(oof_list, y_true, n_splits=5)
    final_oof = np.sum([w * p for w, p in zip(weights, oof_list)], axis=0).astype(np.float32)
    final_preds = np.argmax(final_oof, axis=1)
    final_acc = float(accuracy_score(y_true, final_preds))

    print(f"Final Weighted Ensemble Nested OOF Acc: {nested_acc:.5f} | Full OOF Acc: {final_acc:.5f}")
    print("Weights:", {m: round(float(w), 4) for m, w in zip(MODELS, weights)})

    # Print final ensemble per-class metrics for documentation
    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, final_preds, labels=list(range(EXPECTED_N_CLASSES)), average=None, zero_division=0
    )
    print("\nFinal Weighted 5-Model Ensemble Per-Class Metrics:")
    print(f"{'Idx':>3}  {'Class Name':<20} {'Recall':>8} {'Prec':>8} {'F1':>8} {'Support':>8}")
    for i, cname in enumerate(CLASS_NAMES):
        print(f"{i:>3}  {cname:<20} {rec[i]:>8.4f} {prec[i]:>8.4f} {f1[i]:>8.4f} {int(supp[i]):>8}")

    # Top-10 confusions for final ensemble
    cm = confusion_matrix(y_true, final_preds, labels=list(range(EXPECTED_N_CLASSES)))
    pairs = sorted(
        [(int(cm[i, j]), CLASS_NAMES[i], CLASS_NAMES[j])
         for i in range(EXPECTED_N_CLASSES)
         for j in range(EXPECTED_N_CLASSES) if i != j and cm[i, j] > 0],
        reverse=True,
    )
    print("\nFinal Ensemble Top-10 Confused Pairs:")
    for rank, (cnt, t_name, p_name) in enumerate(pairs[:10], start=1):
        print(f"  {rank:>2}. {t_name:<20} -> {p_name:<20} : {cnt:>3} errors")

    plot_learning_curves(PLOTS_DIR / "learning_curves.png")
    plot_model_comparison(oofs, y_true, eq_acc, nested_acc, PLOTS_DIR / "model_comparison.png")
    plot_confusion_matrix(
        y_true,
        final_preds,
        f"OOF Confusion Matrix — Final 5-Model Weighted Ensemble ({nested_acc * 100:.2f}%)",
        PLOTS_DIR / "cm_final_ensemble_norm.png",
        normalize=True,
    )
    plot_worst_errors_gallery(folds_df, final_oof, PLOTS_DIR / "worst_errors_grid.png", n_show=12)


if __name__ == "__main__":
    main()
