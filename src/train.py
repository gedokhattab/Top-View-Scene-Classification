"""Unified 5-fold training, OOF/test .npy saving, resume-by-fold, and Dihedral TTA.

Adheres strictly to Section 4 of PROJECT_PLAYBOOK.md:
- Imports `get_model` from `src/models.py` (never `tf.keras.applications.*`).
- Uses locked `outputs/folds.csv` (`StratifiedKFold(5, shuffle=True, random_state=42)`).
- Supports `mixed_float16` on GPUs while keeping final softmax probabilities in `float32`.
- Trains with `AdamW` + linear warmup + `CosineDecay` + `CategoricalCrossentropy(label_smoothing)`.
- Checkpoints best `val_accuracy` weights (`<out-dir>/weights/<model>_fold<k>.weights.h5`),
  logs epoch history (`<out-dir>/logs/<model>_fold<k>.csv`), and uses `EarlyStopping`.
- Safe partial-fold / resume runs: caches per-fold OOF & test predictions and merges them
  into `<out-dir>/oof_preds/<model>.npy` `(11476, 11)` and `<out-dir>/test_preds/<model>.npy` `(1100, 11)`.
- Includes `--smoke-test` to validate forward/backward pass, callbacks, and `.npy` contracts on CPU/GPU.
"""

from __future__ import annotations

import argparse
import inspect
import math
import os
import random
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

# Allow running either as `python src/train.py` or `python -m src.train`
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from dataset import (  # noqa: E402
    DEFAULT_IMG_SIZE,
    NUM_CLASSES,
    build_test_dataset,
    build_train_dataset,
    build_val_dataset,
    load_folds_df,
    load_test_df,
)
from models import MODEL_REGISTRY, get_model  # noqa: E402


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and TensorFlow RNGs for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def configure_precision(use_mixed_precision: bool) -> str:
    """Enable `mixed_float16` when requested and a physical GPU is available."""
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    if use_mixed_precision and gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        return "mixed_float16"
    if use_mixed_precision and not gpus:
        print(
            "[INFO] --mixed-precision requested, but no GPU detected. "
            "Staying on float32 for CPU compatibility."
        )
    tf.keras.mixed_precision.set_global_policy("float32")
    return "float32"


class _WarmupCosine(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Equivalent to CosineDecay with warmup on older native Windows TF."""

    def __init__(self, lr, warmup_steps, decay_steps, alpha):
        super().__init__()
        self.lr = lr
        self.warmup_steps = warmup_steps
        self.decay_steps = decay_steps
        self.alpha = alpha
        self.decay = tf.keras.optimizers.schedules.CosineDecay(
            lr, decay_steps, alpha=alpha
        )

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        ramp = self.lr * (0.01 + 0.99 * step / self.warmup_steps)
        return tf.where(
            step < self.warmup_steps, ramp,
            self.decay(tf.maximum(step - self.warmup_steps, 0.0)),
        )

    def get_config(self):
        return dict(lr=self.lr, warmup_steps=self.warmup_steps,
                    decay_steps=self.decay_steps, alpha=self.alpha)


def build_optimizer_and_loss(
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    steps_per_epoch: int,
    epochs: int,
    warmup_epochs: int = 3,
    min_lr_ratio: float = 1e-2,
) -> Tuple[tf.keras.optimizers.Optimizer, tf.keras.losses.Loss]:
    """Create `AdamW` with linear warmup + `CosineDecay` and label-smoothed cross-entropy."""
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(0, min(total_steps - 1, steps_per_epoch * warmup_epochs))

    cosine = tf.keras.optimizers.schedules.CosineDecay
    if warmup_steps and "warmup_steps" not in inspect.signature(cosine).parameters:
        schedule = _WarmupCosine(lr, warmup_steps, total_steps - warmup_steps, min_lr_ratio)
    elif warmup_steps > 0:
        schedule = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=lr * 1e-2,
            decay_steps=max(1, total_steps - warmup_steps),
            alpha=min_lr_ratio,
            warmup_target=lr,
            warmup_steps=warmup_steps,
        )
    else:
        schedule = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=lr,
            decay_steps=total_steps,
            alpha=min_lr_ratio,
        )

    if hasattr(tf.keras.optimizers, "AdamW"):
        optimizer = tf.keras.optimizers.AdamW(learning_rate=schedule, weight_decay=weight_decay)
    else:
        # TF 2.10 XLA cannot trace mixed-precision AutoCastVariable instances.
        optimizer = tf.keras.optimizers.experimental.AdamW(
            learning_rate=schedule, weight_decay=weight_decay, jit_compile=False
        )
    loss_fn = tf.keras.losses.CategoricalCrossentropy(
        from_logits=False,
        label_smoothing=label_smoothing,
    )
    return optimizer, loss_fn


def validate_probs_array(
    arr: np.ndarray,
    expected_shape: Tuple[int, int],
    name: str,
) -> None:
    """Assert Section 4B probability array contract."""
    if arr.shape != expected_shape:
        raise AssertionError(f"{name}: expected shape {expected_shape}, got {arr.shape}")
    if arr.dtype != np.float32:
        raise AssertionError(f"{name}: expected dtype float32, got {arr.dtype}")
    if not np.isfinite(arr).all():
        raise AssertionError(f"{name}: contains NaN or Inf values!")
    if (arr < -1e-5).any() or (arr > 1.0 + 1e-5).any():
        raise AssertionError(
            f"{name}: values out of [0, 1] range (min={arr.min():.6f}, max={arr.max():.6f})"
        )
    row_sums = arr.sum(axis=1)
    max_dev = float(np.max(np.abs(row_sums - 1.0)))
    if max_dev > 1e-2:
        raise AssertionError(f"{name}: rows do not sum to ~1.0 (max deviation={max_dev:.5f})")


def predict_val_tta(
    model: tf.keras.Model,
    val_df: pd.DataFrame,
    data_dir: str,
    batch_size: int,
    num_views: int,
) -> np.ndarray:
    """Average predicted probabilities across `num_views` (4 or 8) Dihedral TTA views on validation."""
    preds_sum = np.zeros((len(val_df), NUM_CLASSES), dtype=np.float64)
    for v in range(num_views):
        ds = build_val_dataset(
            val_df,
            data_dir=data_dir,
            batch_size=batch_size,
            cache=False,
            tta_view=v,
        )
        preds_v = model.predict(ds, verbose=0)
        preds_sum += np.asarray(preds_v, dtype=np.float64)
    return (preds_sum / float(num_views)).astype(np.float32)


def predict_test_tta(
    model: tf.keras.Model,
    test_df: pd.DataFrame,
    data_dir: str,
    batch_size: int,
    num_views: int,
) -> np.ndarray:
    """Average predicted probabilities across `num_views` (4 or 8) Dihedral TTA views on test."""
    preds_sum = np.zeros((len(test_df), NUM_CLASSES), dtype=np.float64)
    for v in range(num_views):
        ds = build_test_dataset(
            test_df,
            data_dir=data_dir,
            batch_size=batch_size,
            cache=False,
            tta_view=v,
        )
        preds_v = model.predict(ds, verbose=0)
        preds_sum += np.asarray(preds_v, dtype=np.float64)
    return (preds_sum / float(num_views)).astype(np.float32)


def merge_and_save_predictions(
    model_key: str,
    folds_df: pd.DataFrame,
    num_test: int,
    out_dir: str,
    suffix: str = "",
    require_all_folds: bool = False,
) -> None:
    """Merge all available per-fold cached predictions into unified OOF and test `.npy` files."""
    oof_dir = os.path.join(out_dir, "oof_preds")
    test_dir = os.path.join(out_dir, "test_preds")
    fold_cache_dir = os.path.join(out_dir, ".fold_cache")
    os.makedirs(oof_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    tag = f"{model_key}{suffix}"
    oof_array = np.zeros((len(folds_df), NUM_CLASSES), dtype=np.float32)
    completed_folds: List[int] = []
    test_fold_arrays: List[np.ndarray] = []

    for f in range(5):
        val_cache = os.path.join(fold_cache_dir, f"{tag}_fold{f}_oof.npy")
        test_cache = os.path.join(fold_cache_dir, f"{tag}_fold{f}_test.npy")
        if os.path.isfile(val_cache) and os.path.isfile(test_cache):
            val_mask = (folds_df["fold"].to_numpy() == f)
            val_preds = np.load(val_cache).astype(np.float32)
            test_preds = np.load(test_cache).astype(np.float32)
            if val_preds.shape == (int(val_mask.sum()), NUM_CLASSES) and test_preds.shape == (
                num_test,
                NUM_CLASSES,
            ):
                oof_array[val_mask] = val_preds
                test_fold_arrays.append(test_preds)
                completed_folds.append(f)

    if require_all_folds and completed_folds != list(range(5)):
        raise ValueError(f"Expected predictions for all five folds, found {completed_folds}.")
    if not completed_folds:
        return

    # Average test probabilities across all completed folds so far
    avg_test = np.mean(np.stack(test_fold_arrays, axis=0), axis=0).astype(np.float32)
    validate_probs_array(avg_test, (num_test, NUM_CLASSES), f"test_preds/{tag}.npy")
    if len(completed_folds) == 5:
        validate_probs_array(oof_array, (len(folds_df), NUM_CLASSES), f"oof_preds/{tag}.npy")

    oof_path = os.path.join(oof_dir, f"{tag}.npy")
    test_path = os.path.join(test_dir, f"{tag}.npy")
    np.save(oof_path, oof_array)
    np.save(test_path, avg_test)

    print(f"\n=== Summary for '{tag}' (completed folds: {completed_folds}) ===")
    fold_accs: List[float] = []
    y_true_all = folds_df["label_idx"].to_numpy()
    for f in completed_folds:
        mask = (folds_df["fold"].to_numpy() == f)
        acc = float((oof_array[mask].argmax(axis=1) == y_true_all[mask]).mean())
        fold_accs.append(acc)
        print(f"  Fold {f} Val Accuracy: {acc * 100:.2f}%")

    if len(completed_folds) == 5:
        overall_acc = float((oof_array.argmax(axis=1) == y_true_all).mean())
        print(
            f"  5-Fold Mean ± Std:  {np.mean(fold_accs) * 100:.2f}% ± {np.std(fold_accs) * 100:.2f}%"
        )
        print(f"  Overall OOF Acc:    {overall_acc * 100:.2f}%")
    else:
        done_mask = np.isin(folds_df["fold"].to_numpy(), completed_folds)
        partial_acc = float((oof_array[done_mask].argmax(axis=1) == y_true_all[done_mask]).mean())
        print(f"  Partial OOF Acc ({len(completed_folds)}/5 folds): {partial_acc * 100:.2f}%")
        print("  (Note: oof_preds contains zeros for unrun folds until all 5 folds finish.)")

    print(f"  Saved OOF  -> {oof_path} {oof_array.shape} ({oof_array.dtype})")
    print(f"  Saved Test -> {test_path} {avg_test.shape} ({avg_test.dtype})")


def run_smoke_test(args: argparse.Namespace) -> None:
    """Fast 2-batch CPU/GPU end-to-end check without overwriting real outputs."""
    print("=== RUNNING PIPELINE SMOKE TEST ===")
    set_global_seed(args.seed)
    policy = configure_precision(args.mixed_precision)
    model_key = args.model.strip().lower()
    if model_key not in MODEL_REGISTRY:
        print(
            f"[SMOKE] Model '{args.model}' not registered yet; falling back to 'smoke' CNN."
        )
        model_key = "smoke"

    smoke_dir = os.path.join(args.out_dir, "_smoke_test")
    os.makedirs(os.path.join(smoke_dir, "weights"), exist_ok=True)
    os.makedirs(os.path.join(smoke_dir, "logs"), exist_ok=True)

    batch_size = min(args.batch_size, 4)

    # Use real images if present on disk, otherwise synthetic tensors
    has_real_data = os.path.isfile(args.folds_csv) and (
        os.path.isdir(os.path.join(args.data_dir, "Data"))
        or os.path.isdir(os.path.join(args.data_dir, "data"))
    )

    if has_real_data:
        print("[SMOKE] Found local dataset & folds.csv -> testing real tf.data decode + augmentations.")
        folds_df = load_folds_df(args.folds_csv)
        test_df = load_test_df(args.data_dir)
        sub_train = folds_df[folds_df["fold"] != 0].head(batch_size * 2).reset_index(drop=True)
        sub_val = folds_df[folds_df["fold"] == 0].head(batch_size * 2).reset_index(drop=True)
        sub_test = test_df.head(batch_size * 2).reset_index(drop=True)

        train_ds = build_train_dataset(
            sub_train,
            data_dir=args.data_dir,
            batch_size=batch_size,
            cache=False,
            augment=True,
            mixup=args.mixup,
            cutmix=args.cutmix,
            seed=args.seed,
        )
        val_ds = build_val_dataset(
            sub_val,
            data_dir=args.data_dir,
            batch_size=batch_size,
            cache=False,
        )
        test_ds = build_test_dataset(
            sub_test,
            data_dir=args.data_dir,
            batch_size=batch_size,
            cache=False,
        )
        n_val, n_test = len(sub_val), len(sub_test)
    else:
        print("[SMOKE] Raw dataset not mounted locally -> testing with synthetic [0, 1] tensors.")
        n_train, n_val, n_test = batch_size * 2, batch_size * 2, batch_size * 2
        x_tr = tf.random.uniform((n_train, *DEFAULT_IMG_SIZE, 3), 0.0, 1.0, dtype=tf.float32)
        y_tr = tf.one_hot(np.arange(n_train) % NUM_CLASSES, depth=NUM_CLASSES, dtype=tf.float32)
        x_va = tf.random.uniform((n_val, *DEFAULT_IMG_SIZE, 3), 0.0, 1.0, dtype=tf.float32)
        y_va = tf.one_hot(np.arange(n_val) % NUM_CLASSES, depth=NUM_CLASSES, dtype=tf.float32)
        x_te = tf.random.uniform((n_test, *DEFAULT_IMG_SIZE, 3), 0.0, 1.0, dtype=tf.float32)

        train_ds = tf.data.Dataset.from_tensor_slices((x_tr, y_tr)).batch(batch_size)
        val_ds = tf.data.Dataset.from_tensor_slices((x_va, y_va)).batch(batch_size)
        test_ds = tf.data.Dataset.from_tensor_slices(x_te).batch(batch_size)

    for xb, yb in train_ds.take(1):
        assert xb.shape[1:] == (*DEFAULT_IMG_SIZE, 3), f"Bad image shape: {xb.shape}"
        assert yb.shape[1:] == (NUM_CLASSES,), f"Bad label shape: {yb.shape}"
        assert float(tf.reduce_min(xb)) >= 0.0 and float(tf.reduce_max(xb)) <= 1.0, (
            "Images outside [0, 1]!"
        )

    model = get_model(
        model_key,
        input_shape=(*DEFAULT_IMG_SIZE, 3),
        num_classes=NUM_CLASSES,
        dropout_rate=args.dropout,
    )
    optimizer, loss_fn = build_optimizer_and_loss(
        lr=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        steps_per_epoch=2,
        epochs=1,
        warmup_epochs=0,
    )
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=["accuracy"])

    ckpt_path = os.path.join(smoke_dir, "weights", f"{model_key}_fold0.weights.h5")
    log_path = os.path.join(smoke_dir, "logs", f"{model_key}_fold0.csv")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            ckpt_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=0,
        ),
        tf.keras.callbacks.CSVLogger(log_path),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=1,
        callbacks=callbacks,
        shuffle=False,
        verbose=1,
    )
    model.load_weights(ckpt_path)

    val_preds = np.asarray(model.predict(val_ds, verbose=0), dtype=np.float32)
    test_preds = np.asarray(model.predict(test_ds, verbose=0), dtype=np.float32)
    validate_probs_array(val_preds, (n_val, NUM_CLASSES), "smoke_val_preds")
    validate_probs_array(test_preds, (n_test, NUM_CLASSES), "smoke_test_preds")

    print(
        f"[SMOKE TEST PASSED] policy={policy} | model='{model_key}' | "
        f"params={model.count_params():,} | val_preds={val_preds.shape} ({val_preds.dtype}) | "
        f"test_preds={test_preds.shape} ({test_preds.dtype})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified 5-Fold Trainer for Top-View Scene Classification"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="vgg",
        help="Registered model name in src/models.py (e.g., vgg, resnet, multiscale_se, convnext, hybrid_vit).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=".",
        help="Directory containing Data/ (or data/), test/, and test.csv.",
    )
    parser.add_argument(
        "--folds-csv",
        type=str,
        default="./outputs/folds.csv",
        help="Path to locked Stratified 5-Fold CSV.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="./outputs",
        help="Output root for weights/, logs/, oof_preds/, and test_preds/.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=1,
                        help="Keras training output: silent, batch progress, or epoch summaries.")
    parser.add_argument("--final-only", action="store_true",
                        help="Run all five folds and export combined predictions after they finish.")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Fold indices to run (e.g., `--folds 0` or `--folds 0 1 2 3 4`).",
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Enable mixed_float16 when a GPU is available.",
    )
    parser.add_argument("--mixup", action="store_true", help="Enable batch-level Mixup.")
    parser.add_argument("--mixup-alpha", type=float, default=0.4)
    parser.add_argument("--cutmix", action="store_true", help="Enable batch-level CutMix.")
    parser.add_argument("--cutmix-alpha", type=float, default=1.0)
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable in-memory uint8 dataset caching (for low-RAM environments).",
    )
    parser.add_argument(
        "--no-color-jitter",
        action="store_true",
        help="Disable brightness/contrast/saturation/hue jitter.",
    )
    parser.add_argument("--grayscale-prob", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save-tta",
        type=int,
        nargs="?",
        const=8,
        default=0,
        choices=[0, 4, 8],
        help="Also save 4x or 8x Dihedral TTA OOF & test predictions as `<model>_tta.npy`.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip training folds whose weights and cached fold predictions already exist.",
    )
    parser.add_argument(
        "--resume-epochs", action="store_true",
        help="Keep full epoch checkpoints for local VGG training with --resume.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 2-batch end-to-end pipeline verification without overwriting real outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.resume_epochs and (not args.resume or args.model.lower() != "vgg"):
        raise ValueError("--resume-epochs requires --model vgg --resume")

    if args.smoke_test:
        run_smoke_test(args)
        return

    if args.final_only and args.folds != list(range(5)):
        raise ValueError("--final-only requires folds 0 1 2 3 4 in order.")

    for f in args.folds:
        if f not in (0, 1, 2, 3, 4):
            raise ValueError(f"Invalid fold index {f}; expected values in 0..4.")

    set_global_seed(args.seed)
    policy = configure_precision(args.mixed_precision)
    model_key = args.model.strip().lower()

    folds_df = load_folds_df(args.folds_csv)
    test_df = load_test_df(args.data_dir)

    weights_dir = os.path.join(args.out_dir, "weights")
    logs_dir = os.path.join(args.out_dir, "logs")
    fold_cache_dir = os.path.join(args.out_dir, ".fold_cache")
    for d in (weights_dir, logs_dir, fold_cache_dir):
        os.makedirs(d, exist_ok=True)

    print(
        f"=== Training model='{model_key}' | folds={args.folds} | epochs={args.epochs} | "
        f"batch_size={args.batch_size} | lr={args.lr} | wd={args.weight_decay} | "
        f"mixup={args.mixup} | cutmix={args.cutmix} | policy={policy} ==="
    )

    use_cache = not args.no_cache
    test_ds = build_test_dataset(
        test_df,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        cache=use_cache,
    )

    for fold in args.folds:
        ckpt_path = os.path.join(weights_dir, f"{model_key}_fold{fold}.weights.h5")
        log_path = os.path.join(logs_dir, f"{model_key}_fold{fold}.csv")
        val_cache = os.path.join(fold_cache_dir, f"{model_key}_fold{fold}_oof.npy")
        test_cache = os.path.join(fold_cache_dir, f"{model_key}_fold{fold}_test.npy")

        if (
            args.resume
            and os.path.isfile(ckpt_path)
            and os.path.isfile(val_cache)
            and os.path.isfile(test_cache)
        ):
            if args.resume_epochs and not args.final_only and fold == args.folds[-1]:
                # A shutdown can occur between saving the last fold and merging.
                merge_and_save_predictions(model_key, folds_df, len(test_df), args.out_dir)
            print(f"\n[Fold {fold}] Found existing weights & cached predictions (--resume). Skipping.")
            continue

        print(f"\n-------------------- Fold {fold} / 4 --------------------")
        tf.keras.backend.clear_session()
        set_global_seed(args.seed + fold)

        train_df = folds_df[folds_df["fold"] != fold].reset_index(drop=True)
        val_df = folds_df[folds_df["fold"] == fold].reset_index(drop=True)

        train_ds = build_train_dataset(
            train_df,
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            cache=use_cache,
            augment=True,
            color_jitter=not args.no_color_jitter,
            grayscale_prob=args.grayscale_prob,
            mixup=args.mixup,
            cutmix=args.cutmix,
            mixup_alpha=args.mixup_alpha,
            cutmix_alpha=args.cutmix_alpha,
            seed=args.seed + fold,
        )
        val_ds = build_val_dataset(
            val_df,
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            cache=use_cache,
        )

        steps_per_epoch = math.ceil(len(train_df) / args.batch_size)
        model = get_model(
            model_key,
            input_shape=(*DEFAULT_IMG_SIZE, 3),
            num_classes=NUM_CLASSES,
            dropout_rate=args.dropout,
        )
        if fold == args.folds[0]:
            print(f"Model '{model.name}' parameters: {model.count_params():,}")

        optimizer, loss_fn = build_optimizer_and_loss(
            lr=args.lr,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            steps_per_epoch=steps_per_epoch,
            epochs=args.epochs,
            warmup_epochs=args.warmup_epochs,
            min_lr_ratio=args.min_lr_ratio,
        )
        model.compile(optimizer=optimizer, loss=loss_fn, metrics=["accuracy"])

        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=ckpt_path,
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                save_weights_only=True,
                verbose=int(args.verbose == 1),
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=args.patience,
                restore_best_weights=True,
                verbose=int(args.verbose > 0),
            ),
            tf.keras.callbacks.CSVLogger(log_path),
        ]

        initial_epoch = 0
        stopped = False
        if args.resume_epochs:
            import hashlib
            from vgg_resume import EpochRecovery

            config = {k: v for k, v in vars(args).items() if k not in
                      {"folds", "data_dir", "out_dir", "folds_csv", "no_cache", "verbose", "final_only"}}
            with open(args.folds_csv, "rb") as f:
                config.update(fold=fold, policy=policy, splits=hashlib.sha256(f.read()).hexdigest())
            recovery = EpochRecovery(model, ckpt_path, log_path, steps_per_epoch,
                                     args.patience, config)
            callbacks = [recovery]
            initial_epoch = recovery.initial_epoch
            stopped = recovery.wait > 0 and recovery.wait >= args.patience
        if initial_epoch < args.epochs and not stopped:
            model.fit(
                train_ds,
                validation_data=val_ds,
                initial_epoch=initial_epoch,
                epochs=args.epochs,
                callbacks=callbacks,
                shuffle=False,
                verbose=args.verbose,
            )

        # Ensure exact best checkpoint weights are loaded before inference
        if os.path.isfile(ckpt_path):
            model.load_weights(ckpt_path)

        val_preds = np.asarray(model.predict(val_ds, verbose=0), dtype=np.float32)
        test_preds = np.asarray(model.predict(test_ds, verbose=0), dtype=np.float32)
        validate_probs_array(val_preds, (len(val_df), NUM_CLASSES), f"fold{fold}_val_preds")
        validate_probs_array(test_preds, (len(test_df), NUM_CLASSES), f"fold{fold}_test_preds")

        fold_acc = float((val_preds.argmax(axis=1) == val_df["label_idx"].to_numpy()).mean())
        print(f"[Fold {fold}] Best Val Accuracy: {fold_acc * 100:.2f}%")

        for path, predictions in ((val_cache, val_preds), (test_cache, test_preds)):
            temp_path = path + ".partial.npy"
            np.save(temp_path, predictions)
            os.replace(temp_path, path)

        if args.save_tta in (4, 8):
            print(f"[Fold {fold}] Computing {args.save_tta}x Dihedral TTA predictions...")
            val_tta = predict_val_tta(
                model, val_df, data_dir=args.data_dir, batch_size=args.batch_size, num_views=args.save_tta
            )
            test_tta = predict_test_tta(
                model, test_df, data_dir=args.data_dir, batch_size=args.batch_size, num_views=args.save_tta
            )
            validate_probs_array(val_tta, (len(val_df), NUM_CLASSES), f"fold{fold}_val_tta")
            validate_probs_array(test_tta, (len(test_df), NUM_CLASSES), f"fold{fold}_test_tta")
            tta_acc = float((val_tta.argmax(axis=1) == val_df["label_idx"].to_numpy()).mean())
            print(f"[Fold {fold}] {args.save_tta}x TTA Val Accuracy: {tta_acc * 100:.2f}%")

            np.save(
                os.path.join(fold_cache_dir, f"{model_key}_tta_fold{fold}_oof.npy"),
                val_tta,
            )
            np.save(
                os.path.join(fold_cache_dir, f"{model_key}_tta_fold{fold}_test.npy"),
                test_tta,
            )

        if not args.final_only:
            merge_and_save_predictions(model_key, folds_df, len(test_df), args.out_dir)
            if args.save_tta in (4, 8):
                merge_and_save_predictions(model_key, folds_df, len(test_df), args.out_dir, suffix="_tta")

    if args.final_only:
        merge_and_save_predictions(model_key, folds_df, len(test_df), args.out_dir, require_all_folds=True)
        if args.save_tta in (4, 8):
            merge_and_save_predictions(
                model_key, folds_df, len(test_df), args.out_dir, suffix="_tta", require_all_folds=True,
            )


if __name__ == "__main__":
    main()
