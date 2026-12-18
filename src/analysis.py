from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

EXPECTED_N_OOF = 11476
EXPECTED_N_CLASSES = 11
CLASS_NAMES = [
    "baseball_field",
    "beach",
    "dense_residential",
    "farmland",
    "forest",
    "harbor",
    "medium_residential",
    "parking_lot",
    "river",
    "sparse_residential",
    "storage_tanks",
]

DEFAULT_FOLDS_CSV = Path("outputs/folds.csv")
DEFAULT_OOF_DIR = Path("outputs/oof_preds")
DEFAULT_PLOTS_DIR = Path("outputs/plots")


def validate_oof_array(name: str, probs: np.ndarray, expected_n: int = EXPECTED_N_OOF) -> None:
    if not isinstance(probs, np.ndarray):
        raise TypeError(f"[{name}] Expected numpy ndarray, got {type(probs)}")
    if probs.shape != (expected_n, EXPECTED_N_CLASSES):
        raise ValueError(
            f"[{name}] Invalid shape {probs.shape}; expected ({expected_n}, {EXPECTED_N_CLASSES})"
        )
    if probs.dtype != np.float32:
        raise ValueError(f"[{name}] Invalid dtype {probs.dtype}; expected np.float32")
    if np.isnan(probs).any() or np.isinf(probs).any():
        raise ValueError(f"[{name}] Contains NaN or Inf values!")
    if (probs < -1e-6).any() or (probs > 1.0 + 1e-6).any():
        raise ValueError(
            f"[{name}] Probabilities out of [0, 1] range: min={probs.min():.6f}, max={probs.max():.6f}"
        )
    row_sums = probs.sum(axis=1)
    max_dev = np.max(np.abs(row_sums - 1.0))
    if max_dev > 1e-2:
        raise ValueError(
            f"[{name}] Row sums deviate too far from 1.0 (max deviation={max_dev:.6f})"
        )


def print_per_model_metrics(
    name: str,
    probs: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
) -> float:
    preds = np.argmax(probs, axis=1)
    overall_acc = accuracy_score(y_true, preds)

    fold_accs = []
    for f in sorted(np.unique(folds)):
        mask = folds == f
        fold_accs.append(accuracy_score(y_true[mask], preds[mask]))
    fold_mean = float(np.mean(fold_accs))
    fold_std = float(np.std(fold_accs))

    print("\n" + "=" * 72)
    print(f"MODEL: {name}")
    print(f"  Overall OOF Accuracy : {overall_acc:.5f} ({overall_acc * 100:.2f}%)")
    print(f"  Fold Accuracy Mean±Std: {fold_mean:.5f} ± {fold_std:.5f}  |  folds={[round(a, 4) for a in fold_accs]}")

    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, preds, labels=list(range(EXPECTED_N_CLASSES)), average=None, zero_division=0
    )
    print("\n  Per-Class Metrics:")
    print(f"  {'Idx':>3}  {'Class Name':<20} {'Acc/Rec':>8} {'Prec':>8} {'F1':>8} {'Support':>8}")
    print("  " + "-" * 60)
    for i, cname in enumerate(CLASS_NAMES):
        print(
            f"  {i:>3}  {cname:<20} {rec[i]:>8.4f} {prec[i]:>8.4f} {f1[i]:>8.4f} {int(supp[i]):>8}"
        )
    return overall_acc


def print_diversity_matrix(oof_dict: Dict[str, np.ndarray], y_true: np.ndarray) -> None:
    names = list(oof_dict.keys())
    if len(names) < 2:
        return

    print("\n" + "=" * 72)
    print("PAIRWISE PREDICTION DISAGREEMENT RATE (higher = more diverse)")
    preds_map = {n: np.argmax(p, axis=1) for n, p in oof_dict.items()}
    disagree_df = pd.DataFrame(index=names, columns=names, dtype=float)
    for n1 in names:
        for n2 in names:
            disagree_df.loc[n1, n2] = float(np.mean(preds_map[n1] != preds_map[n2]))
    print(disagree_df.round(4).to_string())

    print("\nPAIRWISE ERROR CORRELATION (lower = better ensemble synergy)")
    err_df = pd.DataFrame({n: (preds_map[n] != y_true).astype(np.float32) for n in names})
    print(err_df.corr().round(4).to_string())


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    out_path: Path,
    normalize: bool = False,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(EXPECTED_N_CLASSES)))
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        fmt = ".2f"
    else:
        cm_plot = cm
        fmt = "d"

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_plot, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(EXPECTED_N_CLASSES),
        yticks=np.arange(EXPECTED_N_CLASSES),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm_plot.max() / 2.0
    for i in range(EXPECTED_N_CLASSES):
        for j in range(EXPECTED_N_CLASSES):
            val = cm_plot[i, j]
            text = format(val, fmt)
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=7.5,
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def print_top_confusions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str,
    top_k: int = 10,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(EXPECTED_N_CLASSES)))
    pairs = []
    for i in range(EXPECTED_N_CLASSES):
        for j in range(EXPECTED_N_CLASSES):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), CLASS_NAMES[i], CLASS_NAMES[j]))
    pairs.sort(reverse=True)

    print("\n" + "=" * 72)
    print(f"TOP-{top_k} MOST CONFUSED PAIRS ({label}):")
    for rank, (cnt, t_name, p_name) in enumerate(pairs[:top_k], start=1):
        print(f"  {rank:>2}. {t_name:<20} -> {p_name:<20} : {cnt:>4} errors")


def dump_worst_errors(
    folds_df: pd.DataFrame,
    probs: np.ndarray,
    out_csv: Path,
    top_n: int = 200,
) -> None:
    y_true = folds_df["label_idx"].to_numpy()
    y_pred = np.argmax(probs, axis=1)
    true_prob = probs[np.arange(len(y_true)), y_true]
    pred_prob = probs[np.arange(len(y_true)), y_pred]

    wrong_mask = y_true != y_pred
    err_df = folds_df.loc[wrong_mask, ["image_id", "fold", "label"]].copy()
    err_df["true_label"] = err_df["label"]
    err_df["pred_label"] = [CLASS_NAMES[i] for i in y_pred[wrong_mask]]
    err_df["true_prob"] = true_prob[wrong_mask]
    err_df["pred_prob"] = pred_prob[wrong_mask]
    err_df = err_df.drop(columns=["label"]).sort_values("pred_prob", ascending=False).head(top_n)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    err_df.to_csv(out_csv, index=False)
    print(f"\nSaved top {len(err_df)} worst errors to: {out_csv}")


def run_analysis(
    folds_csv: Path,
    oof_dir: Path,
    plots_dir: Path,
    models: List[str],
    dump_errors: bool = False,
) -> None:
    if not folds_csv.exists():
        raise FileNotFoundError(f"Missing folds CSV: {folds_csv}")

    folds_df = pd.read_csv(folds_csv, dtype={"image_id": str})
    y_true = folds_df["label_idx"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy(dtype=np.int64)
    expected_n = len(folds_df)

    oof_dict: Dict[str, np.ndarray] = {}
    scores: Dict[str, float] = {}

    for m in models:
        path = oof_dir / f"{m}.npy"
        if not path.exists():
            print(f"[SKIP] Not found: {path}")
            continue
        probs = np.load(path)
        validate_oof_array(m, probs, expected_n=expected_n)
        oof_dict[m] = probs
        scores[m] = print_per_model_metrics(m, probs, y_true, folds)

    if not oof_dict:
        raise RuntimeError(f"No valid OOF prediction files found in {oof_dir} for models: {models}")

    print_diversity_matrix(oof_dict, y_true)

    best_model = max(scores, key=scores.get)
    best_probs = oof_dict[best_model]
    best_preds = np.argmax(best_probs, axis=1)

    eq_probs = np.mean(list(oof_dict.values()), axis=0).astype(np.float32)
    eq_preds = np.argmax(eq_probs, axis=1)
    eq_acc = accuracy_score(y_true, eq_preds)

    print("\n" + "=" * 72)
    print(f"BEST SINGLE MODEL ({best_model}) OOF Accuracy : {scores[best_model]:.5f}")
    print(f"EQUAL-WEIGHT ENSEMBLE ({len(oof_dict)} models) OOF Accuracy: {eq_acc:.5f} (delta={eq_acc - scores[best_model]:+.5f})")

    plot_confusion_matrix(
        y_true,
        best_preds,
        f"OOF Confusion Matrix — Best Single ({best_model}) [Raw]",
        plots_dir / f"cm_{best_model}_raw.png",
        normalize=False,
    )
    plot_confusion_matrix(
        y_true,
        best_preds,
        f"OOF Confusion Matrix — Best Single ({best_model}) [Normalized]",
        plots_dir / f"cm_{best_model}_norm.png",
        normalize=True,
    )
    plot_confusion_matrix(
        y_true,
        eq_preds,
        "OOF Confusion Matrix — Equal-Weight Ensemble [Raw]",
        plots_dir / "cm_ensemble_equal_raw.png",
        normalize=False,
    )
    plot_confusion_matrix(
        y_true,
        eq_preds,
        "OOF Confusion Matrix — Equal-Weight Ensemble [Normalized]",
        plots_dir / "cm_ensemble_equal_norm.png",
        normalize=True,
    )
    print(f"\nSaved confusion matrix plots to: {plots_dir}")

    print_top_confusions(y_true, eq_preds, label="Equal-Weight Ensemble", top_k=10)

    if dump_errors:
        dump_worst_errors(folds_df, eq_probs, plots_dir.parent / "worst_errors.csv")


def run_self_test() -> None:
    print("[SELF-TEST] Generating synthetic (11476, 11) dummy OOF predictions...")
    rng = np.random.default_rng(42)
    n = EXPECTED_N_OOF

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        folds_csv = tmp / "folds.csv"
        oof_dir = tmp / "oof_preds"
        plots_dir = tmp / "plots"
        oof_dir.mkdir(parents=True, exist_ok=True)

        y_true = np.repeat(np.arange(EXPECTED_N_CLASSES), n // EXPECTED_N_CLASSES)
        remainder = n - len(y_true)
        if remainder > 0:
            y_true = np.concatenate([y_true, np.arange(remainder)])
        rng.shuffle(y_true)
        folds = np.arange(n) % 5

        dummy_df = pd.DataFrame({
            "image_id": [f"{i:012d}" for i in range(n)],
            "label": [CLASS_NAMES[i] for i in y_true],
            "label_idx": y_true,
            "fold": folds,
        })
        dummy_df.to_csv(folds_csv, index=False)

        models = ["vgg", "resnet", "multiscale_se", "convnext"]
        strengths = [2.2, 2.5, 2.6, 2.7]
        for m, s in zip(models, strengths):
            logits = rng.normal(0.0, 1.0, size=(n, EXPECTED_N_CLASSES))
            logits[np.arange(n), y_true] += s
            exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = (exp_l / exp_l.sum(axis=1, keepdims=True)).astype(np.float32)
            np.save(oof_dir / f"{m}.npy", probs)

        run_analysis(
            folds_csv=folds_csv,
            oof_dir=oof_dir,
            plots_dir=plots_dir,
            models=models,
            dump_errors=True,
        )
        print("\n[SELF-TEST PASSED] src/analysis.py works end-to-end without touching outputs/folds.csv.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Member 6: OOF Error Analysis")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["vgg", "resnet", "multiscale_se", "convnext", "hybrid_vit"],
        help="Model names to evaluate from outputs/oof_preds/<model>.npy",
    )
    parser.add_argument("--folds-csv", type=Path, default=DEFAULT_FOLDS_CSV)
    parser.add_argument("--oof-dir", type=Path, default=DEFAULT_OOF_DIR)
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    parser.add_argument("--dump-errors", action="store_true", help="Save worst errors CSV")
    parser.add_argument("--self-test", action="store_true", help="Run end-to-end synthetic self-test")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
    else:
        run_analysis(
            folds_csv=args.folds_csv,
            oof_dir=args.oof_dir,
            plots_dir=args.plots_dir,
            models=args.models,
            dump_errors=args.dump_errors,
        )


if __name__ == "__main__":
    main()