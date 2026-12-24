"""Unified 5-fold trainer for all registered from-scratch models.

- Uses locked `outputs/folds.csv` and shared `src/dataset.py` + `src/models.py`.
- Trains with `AdamW`, linear warmup + `CosineDecay`, label smoothing, and optional `mixed_float16`.
- Checkpoints best `val_accuracy` weights, logs per-epoch CSV metrics, and supports `--resume`.
- Merges per-fold caches into validated `(11476, 11)` OOF and `(1100, 11)` test `.npy` arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import math
import os
import random
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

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
    """Enable GPU memory growth and `mixed_float16` when requested on a GPU."""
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
        print("[INFO] --mixed-precision requested, but no GPU detected. Using float32.")
    tf.keras.mixed_precision.set_global_policy("float32")
    return "float32"


class _WarmupCosine(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Fallback warmup + cosine schedule for older TF 2.10 environments."""

    def __init__(self, lr: float, warmup_steps: int, decay_steps: int, alpha: float):
        super().__init__()
        self.lr = lr
        self.warmup_steps = warmup_steps
        self.decay_steps = decay_steps
        self.alpha = alpha
        self.decay = tf.keras.optimizers.schedules.CosineDecay(lr, decay_steps, alpha=alpha)

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        ramp = self.lr * (0.01 + 0.99 * step / self.warmup_steps)
        return tf.where(
            step < self.warmup_steps,
            ramp,
            self.decay(tf.maximum(step - self.warmup_steps, 0.0)),
        )

    def get_config(self):
        return dict(
            lr=self.lr,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
            alpha=self.alpha,
        )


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
        schedule = cosine(
            initial_learning_rate=lr * 1e-2,
            decay_steps=max(1, total_steps - warmup_steps),
            alpha=min_lr_ratio,
            warmup_target=lr,
            warmup_steps=warmup_steps,
        )
    else:
        schedule = cosine(initial_learning_rate=lr, decay_steps=total_steps, alpha=min_lr_ratio)

    if hasattr(tf.keras.optimizers, "AdamW"):
        optimizer = tf.keras.optimizers.AdamW(learning_rate=schedule, weight_decay=weight_decay)
    else:
        optimizer = tf.keras.optimizers.experimental.AdamW(
            learning_rate=schedule, weight_decay=weight_decay, jit_compile=False
        )
    loss_fn = tf.keras.losses.CategoricalCrossentropy(
        from_logits=False, label_smoothing=label_smoothing
    )
    return optimizer, loss_fn


def validate_probs_array(arr: np.ndarray, expected_shape: Tuple[int, int], name: str) -> None:
    """Assert `(N, 11)` float32 probability array contract."""
    if arr.shape != expected_shape:
        raise AssertionError(f"{name}: expected shape {expected_shape}, got {arr.shape}")
    if arr.dtype != np.float32:
        raise AssertionError(f"{name}: expected dtype float32, got {arr.dtype}")
    if not np.isfinite(arr).all():
        raise AssertionError(f"{name}: contains NaN or Inf values!")
    if (arr < -1e-5).any() or (arr > 1.0 + 1e-5).any():
        raise AssertionError(
            f"{name}: values out of [0, 1] (min={arr.min():.6f}, max={arr.max():.6f})"
        )
    max_dev = float(np.max(np.abs(arr.sum(axis=1) - 1.0)))
    if max_dev > 1e-2:
        raise AssertionError(f"{name}: rows do not sum to ~1.0 (max dev={max_dev:.5f})")


def merge_and_save_predictions(
    model_key: str,
    folds_df: pd.DataFrame,
    num_test: int,
    out_dir: str,
    require_all_folds: bool = False,
) -> None:
    """Merge per-fold cached predictions into `oof_preds/<model>.npy` and `test_preds/<model>.npy`."""
    oof_dir = os.path.join(out_dir, "oof_preds")
    test_dir = os.path.join(out_dir, "test_preds")
    cache_dir = os.path.join(out_dir, ".fold_cache")
    os.makedirs(oof_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    oof_array = np.zeros((len(folds_df), NUM_CLASSES), dtype=np.float32)
    completed_folds: List[int] = []
    test_folds: List[np.ndarray] = []

    for f in range(5):
        val_p = os.path.join(cache_dir, f"{model_key}_fold{f}_oof.npy")
        tst_p = os.path.join(cache_dir, f"{model_key}_fold{f}_test.npy")
        if os.path.isfile(val_p) and os.path.isfile(tst_p):
            mask = folds_df["fold"].to_numpy() == f
            vp = np.load(val_p).astype(np.float32)
            tp = np.load(tst_p).astype(np.float32)
            if vp.shape == (int(mask.sum()), NUM_CLASSES) and tp.shape == (num_test, NUM_CLASSES):
                oof_array[mask] = vp
                test_folds.append(tp)
                completed_folds.append(f)

    if require_all_folds and completed_folds != list(range(5)):
        raise ValueError(f"Expected predictions for all 5 folds, found {completed_folds}.")
    if not completed_folds:
        return

    avg_test = np.mean(np.stack(test_folds, axis=0), axis=0).astype(np.float32)
    validate_probs_array(avg_test, (num_test, NUM_CLASSES), f"test_preds/{model_key}.npy")
    if len(completed_folds) == 5:
        validate_probs_array(oof_array, (len(folds_df), NUM_CLASSES), f"oof_preds/{model_key}.npy")

    oof_path = os.path.join(oof_dir, f"{model_key}.npy")
    test_path = os.path.join(test_dir, f"{model_key}.npy")
    np.save(oof_path, oof_array)
    np.save(test_path, avg_test)

    print(f"\n=== Summary for '{model_key}' (completed folds: {completed_folds}) ===")
    y_true = folds_df["label_idx"].to_numpy()
    fold_accs = []
    for f in completed_folds:
        mask = folds_df["fold"].to_numpy() == f
        acc = float((oof_array[mask].argmax(axis=1) == y_true[mask]).mean())
        fold_accs.append(acc)
        print(f"  Fold {f} Val Accuracy: {acc * 100:.2f}%")

    if len(completed_folds) == 5:
        overall = float((oof_array.argmax(axis=1) == y_true).mean())
        print(f"  5-Fold Mean ± Std:  {np.mean(fold_accs) * 100:.2f}% ± {np.std(fold_accs) * 100:.2f}%")
        print(f"  Overall OOF Acc:    {overall * 100:.2f}%")
    else:
        done = np.isin(folds_df["fold"].to_numpy(), completed_folds)
        part = float((oof_array[done].argmax(axis=1) == y_true[done]).mean())
        print(f"  Partial OOF Acc ({len(completed_folds)}/5 folds): {part * 100:.2f}%")
    print(f"  Saved OOF  -> {oof_path} {oof_array.shape} ({oof_array.dtype})")
    print(f"  Saved Test -> {test_path} {avg_test.shape} ({avg_test.dtype})")


def run_smoke_test(args: argparse.Namespace) -> None:
    """Fast 2-batch end-to-end check into a scratch folder without touching real outputs."""
    print("=== RUNNING PIPELINE SMOKE TEST ===")
    set_global_seed(args.seed)
    policy = configure_precision(args.mixed_precision)
    model_key = args.model.strip().lower()
    if model_key not in MODEL_REGISTRY:
        print(f"[SMOKE] Model '{args.model}' not registered; falling back to 'smoke' CNN.")
        model_key = "smoke"

    smoke_dir = os.path.join(args.out_dir, "_smoke_test")
    os.makedirs(os.path.join(smoke_dir, "weights"), exist_ok=True)
    os.makedirs(os.path.join(smoke_dir, "logs"), exist_ok=True)
    bs = min(args.batch_size, 4)
    n = bs * 2

    has_real = os.path.isfile(args.folds_csv) and (
        os.path.isdir(os.path.join(args.data_dir, "Data"))
        or os.path.isdir(os.path.join(args.data_dir, "data"))
    )
    if has_real:
        folds_df, test_df = load_folds_df(args.folds_csv), load_test_df(args.data_dir)
        train_ds = build_train_dataset(
            folds_df[folds_df["fold"] != 0].head(n).reset_index(drop=True),
            args.data_dir, batch_size=bs, cache=False, augment=True, mixup=args.mixup, seed=args.seed,
        )
        val_ds = build_val_dataset(
            folds_df[folds_df["fold"] == 0].head(n).reset_index(drop=True),
            args.data_dir, batch_size=bs, cache=False,
        )
        test_ds = build_test_dataset(test_df.head(n).reset_index(drop=True), args.data_dir, batch_size=bs)
    else:
        x_tr = tf.random.uniform((n, *DEFAULT_IMG_SIZE, 3), 0.0, 1.0, dtype=tf.float32)
        y_tr = tf.one_hot(np.arange(n) % NUM_CLASSES, NUM_CLASSES, dtype=tf.float32)
        train_ds = tf.data.Dataset.from_tensor_slices((x_tr, y_tr)).batch(bs)
        val_ds = tf.data.Dataset.from_tensor_slices((x_tr, y_tr)).batch(bs)
        test_ds = tf.data.Dataset.from_tensor_slices(x_tr).batch(bs)

    model = get_model(model_key, (*DEFAULT_IMG_SIZE, 3), NUM_CLASSES, args.dropout)
    opt, loss_fn = build_optimizer_and_loss(args.lr, args.weight_decay, args.label_smoothing, 2, 1, 0)
    model.compile(optimizer=opt, loss=loss_fn, metrics=["accuracy"])

    ckpt = os.path.join(smoke_dir, "weights", f"{model_key}_fold0.weights.h5")
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", mode="max", save_best_only=True, save_weights_only=True),
        tf.keras.callbacks.CSVLogger(os.path.join(smoke_dir, "logs", f"{model_key}_fold0.csv")),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=1, callbacks=cbs, shuffle=False, verbose=1)
    model.load_weights(ckpt)

    vp = np.asarray(model.predict(val_ds, verbose=0), dtype=np.float32)
    tp = np.asarray(model.predict(test_ds, verbose=0), dtype=np.float32)
    validate_probs_array(vp, (n, NUM_CLASSES), "smoke_val_preds")
    validate_probs_array(tp, (n, NUM_CLASSES), "smoke_test_preds")
    print(f"[SMOKE TEST PASSED] policy={policy} | model='{model_key}' | params={model.count_params():,} | val={vp.shape} | test={tp.shape}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified 5-Fold Trainer for Top-View Scene Classification")
    p.add_argument("--model", type=str, default="vgg")
    p.add_argument("--data-dir", type=str, default=".")
    p.add_argument("--folds-csv", type=str, default="./outputs/folds.csv")
    p.add_argument("--out-dir", type=str, default="./outputs")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr-ratio", type=float, default=1e-2)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--mixed-precision", action="store_true")
    p.add_argument("--mixup", action="store_true")
    p.add_argument("--mixup-alpha", type=float, default=0.4)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--no-color-jitter", action="store_true")
    p.add_argument("--grayscale-prob", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verbose", type=int, choices=(0, 1, 2), default=1)
    p.add_argument("--final-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-epochs", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.resume_epochs and (not args.resume or args.model.lower() != "vgg"):
        raise ValueError("--resume-epochs requires --model vgg --resume")
    if args.smoke_test:
        run_smoke_test(args)
        return
    if args.final_only and args.folds != list(range(5)):
        raise ValueError("--final-only requires folds 0 1 2 3 4 in order.")
    if any(f not in range(5) for f in args.folds):
        raise ValueError(f"Invalid folds {args.folds}; expected values in 0..4.")

    set_global_seed(args.seed)
    policy = configure_precision(args.mixed_precision)
    model_key = args.model.strip().lower()

    folds_df = load_folds_df(args.folds_csv)
    test_df = load_test_df(args.data_dir)

    weights_dir = os.path.join(args.out_dir, "weights")
    logs_dir = os.path.join(args.out_dir, "logs")
    cache_dir = os.path.join(args.out_dir, ".fold_cache")
    for d in (weights_dir, logs_dir, cache_dir):
        os.makedirs(d, exist_ok=True)

    print(
        f"=== Training model='{model_key}' | folds={args.folds} | epochs={args.epochs} | "
        f"bs={args.batch_size} | lr={args.lr} | wd={args.weight_decay} | mixup={args.mixup} | policy={policy} ==="
    )

    use_cache = not args.no_cache
    test_ds = build_test_dataset(test_df, args.data_dir, batch_size=args.batch_size, cache=use_cache)

    for fold in args.folds:
        ckpt_path = os.path.join(weights_dir, f"{model_key}_fold{fold}.weights.h5")
        log_path = os.path.join(logs_dir, f"{model_key}_fold{fold}.csv")
        val_cache = os.path.join(cache_dir, f"{model_key}_fold{fold}_oof.npy")
        test_cache = os.path.join(cache_dir, f"{model_key}_fold{fold}_test.npy")

        if args.resume and all(os.path.isfile(p) for p in (ckpt_path, val_cache, test_cache)):
            if args.resume_epochs and not args.final_only and fold == args.folds[-1]:
                merge_and_save_predictions(model_key, folds_df, len(test_df), args.out_dir)
            print(f"\n[Fold {fold}] Found existing weights & cached predictions (--resume). Skipping.")
            continue

        print(f"\n-------------------- Fold {fold} / 4 --------------------")
        tf.keras.backend.clear_session()
        set_global_seed(args.seed + fold)

        train_df = folds_df[folds_df["fold"] != fold].reset_index(drop=True)
        val_df = folds_df[folds_df["fold"] == fold].reset_index(drop=True)

        train_ds = build_train_dataset(
            train_df, args.data_dir, batch_size=args.batch_size, cache=use_cache,
            augment=True, color_jitter=not args.no_color_jitter, grayscale_prob=args.grayscale_prob,
            mixup=args.mixup, mixup_alpha=args.mixup_alpha, seed=args.seed + fold,
        )
        val_ds = build_val_dataset(val_df, args.data_dir, batch_size=args.batch_size, cache=use_cache)

        steps_per_epoch = math.ceil(len(train_df) / args.batch_size)
        model = get_model(model_key, (*DEFAULT_IMG_SIZE, 3), NUM_CLASSES, args.dropout)
        if fold == args.folds[0]:
            print(f"Model '{model.name}' parameters: {model.count_params():,}")

        optimizer, loss_fn = build_optimizer_and_loss(
            args.lr, args.weight_decay, args.label_smoothing,
            steps_per_epoch, args.epochs, args.warmup_epochs, args.min_lr_ratio,
        )
        model.compile(optimizer=optimizer, loss=loss_fn, metrics=["accuracy"])

        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                ckpt_path, monitor="val_accuracy", mode="max",
                save_best_only=True, save_weights_only=True, verbose=int(args.verbose == 1),
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", mode="max",
                patience=args.patience, restore_best_weights=True, verbose=int(args.verbose > 0),
            ),
            tf.keras.callbacks.CSVLogger(log_path),
        ]

        initial_epoch, stopped = 0, False
        if args.resume_epochs:
            from vgg_resume import EpochRecovery

            skip = {"folds", "data_dir", "out_dir", "folds_csv", "no_cache", "verbose", "final_only"}
            config = {k: v for k, v in vars(args).items() if k not in skip}
            with open(args.folds_csv, "rb") as f:
                config.update(fold=fold, policy=policy, splits=hashlib.sha256(f.read()).hexdigest())
            recovery = EpochRecovery(model, ckpt_path, log_path, steps_per_epoch, args.patience, config)
            callbacks = [recovery]
            initial_epoch = recovery.initial_epoch
            stopped = recovery.wait > 0 and recovery.wait >= args.patience

        if initial_epoch < args.epochs and not stopped:
            model.fit(
                train_ds, validation_data=val_ds, initial_epoch=initial_epoch,
                epochs=args.epochs, callbacks=callbacks, shuffle=False, verbose=args.verbose,
            )

        if os.path.isfile(ckpt_path):
            model.load_weights(ckpt_path)

        val_preds = np.asarray(model.predict(val_ds, verbose=0), dtype=np.float32)
        test_preds = np.asarray(model.predict(test_ds, verbose=0), dtype=np.float32)
        validate_probs_array(val_preds, (len(val_df), NUM_CLASSES), f"fold{fold}_val_preds")
        validate_probs_array(test_preds, (len(test_df), NUM_CLASSES), f"fold{fold}_test_preds")

        fold_acc = float((val_preds.argmax(axis=1) == val_df["label_idx"].to_numpy()).mean())
        print(f"[Fold {fold}] Best Val Accuracy: {fold_acc * 100:.2f}%")

        for path, preds in ((val_cache, val_preds), (test_cache, test_preds)):
            tmp = path + ".partial.npy"
            np.save(tmp, preds)
            os.replace(tmp, path)

        if not args.final_only:
            merge_and_save_predictions(model_key, folds_df, len(test_df), args.out_dir)

    if args.final_only:
        merge_and_save_predictions(model_key, folds_df, len(test_df), args.out_dir, require_all_folds=True)


if __name__ == "__main__":
    main()
