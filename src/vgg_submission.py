"""Validate the five-fold VGG predictions and export the baseline submission."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

def export_submission(data_dir: Path, folds_csv: Path, out_dir: Path) -> None:
    folds = pd.read_csv(folds_csv, dtype={"image_id": str})
    test = pd.read_csv(data_dir / "test.csv", dtype={"image_id": str})
    for frame, count in ((folds, 11476), (test, 1100)):
        ids = frame["image_id"]
        if len(ids) != count or ids.isna().any() or ids.str.strip().eq("").any() or not ids.is_unique:
            raise ValueError(f"Expected {count} distinct, nonempty image IDs.")
    if set(folds["fold"]) != set(range(5)):
        raise ValueError("Expected the locked five-fold split.")
    classes = sorted(folds["label"].dropna().unique())
    indices = folds["label"].map({name: i for i, name in enumerate(classes)})
    if len(classes) != 11 or not indices.equals(folds["label_idx"]):
        raise ValueError("Invalid class mapping in the locked folds.")

    oof = np.load(out_dir / "oof_preds" / "vgg.npy", allow_pickle=False)
    predictions = np.load(out_dir / "test_preds" / "vgg.npy", allow_pickle=False)
    for probs, count in ((oof, len(folds)), (predictions, len(test))):
        if probs.shape != (count, 11) or probs.dtype != np.float32:
            raise ValueError(f"Expected float32 probabilities of shape ({count}, 11).")
        if not (np.isfinite(probs).all() and probs.min() >= 0 and probs.max() <= 1
                and np.allclose(probs.sum(axis=1), 1, atol=1e-4)):
            raise ValueError("Invalid probabilities. Confirm that all five folds finished.")
    correct = oof.argmax(axis=1) == folds["label_idx"].to_numpy()
    for fold in range(5):
        print(f"Fold {fold} accuracy: {correct[folds['fold'] == fold].mean():.2%}")
    print(f"Overall OOF accuracy: {correct.mean():.2%}")

    submission = test[["image_id"]].copy()
    submission["label"] = np.asarray(classes)[predictions.argmax(axis=1)]
    destination = out_dir / "submission.csv"
    submission.to_csv(destination, index=False)
    print(f"Saved {len(submission)} predictions to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--folds-csv", type=Path, default=Path("outputs/folds.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    export_submission(args.data_dir, args.folds_csv, args.out_dir)
