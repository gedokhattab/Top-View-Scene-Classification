"""Validate Hybrid ViT predictions and package the five-fold results."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd


def package_results(project_root: Path, out_dir: Path, test_csv: Path, archive: Path) -> None:
    folds_csv = project_root / "outputs" / "folds.csv"
    folds = pd.read_csv(folds_csv, dtype={"image_id": str})
    test = pd.read_csv(test_csv, dtype={"image_id": str})
    if set(folds["fold"]) != set(range(5)):
        raise ValueError("The locked split must contain exactly five folds.")

    oof_file = out_dir / "oof_preds" / "hybrid_vit.npy"
    test_file = out_dir / "test_preds" / "hybrid_vit.npy"
    oof = np.load(oof_file)
    test_predictions = np.load(test_file)
    for path, predictions, rows in ((oof_file, oof, len(folds)),
                                    (test_file, test_predictions, len(test))):
        if predictions.shape != (rows, 11) or predictions.dtype != np.float32:
            raise ValueError(f"Unexpected prediction shape or dtype: {path}")
        if not np.isfinite(predictions).all() or (predictions < 0).any():
            raise ValueError(f"Invalid probabilities: {path}")
        np.testing.assert_allclose(predictions.sum(axis=1), 1, atol=1e-4)

    correct = oof.argmax(axis=1) == folds["label_idx"].to_numpy()
    metrics = [f"Overall OOF accuracy: {correct.mean():.2%}"]
    artifacts = [oof_file, test_file]
    individual_test_predictions = []
    for fold in range(5):
        tag = f"hybrid_vit_fold{fold}"
        weights = out_dir / "weights" / f"{tag}.weights.h5"
        log = out_dir / "logs" / f"{tag}.csv"
        fold_oof = out_dir / ".fold_cache" / f"{tag}_oof.npy"
        fold_test = out_dir / ".fold_cache" / f"{tag}_test.npy"
        if weights.stat().st_size == 0:
            raise ValueError(f"Empty checkpoint: {weights}")
        history = pd.read_csv(log)
        best_epoch = int(history.loc[history["val_accuracy"].idxmax(), "epoch"]) + 1
        mask = folds["fold"].to_numpy() == fold
        np.testing.assert_array_equal(oof[mask], np.load(fold_oof))
        predictions = np.load(fold_test)
        if predictions.shape != test_predictions.shape or predictions.dtype != np.float32:
            raise ValueError(f"Unexpected per-fold test predictions: {fold_test}")
        individual_test_predictions.append(predictions)
        metrics.append(f"Fold {fold}: {correct[mask].mean():.2%} (best epoch {best_epoch})")
        artifacts.extend((weights, log, fold_oof, fold_test))
    np.testing.assert_allclose(test_predictions, np.mean(individual_test_predictions, axis=0), atol=1e-7)

    sources = (
        "src/train.py", "src/dataset.py", "src/models.py", "src/convnext.py",
        "src/hybrid_vit.py", "HybridViT/run.py", "HybridViT/package_results.py",
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=archive.parent) as temporary:
        pending = Path(temporary) / archive.name
        with ZipFile(pending, "w", ZIP_DEFLATED, compresslevel=1) as package:
            for source in sources:
                package.write(project_root / source, source)
            for artifact in artifacts:
                relative = (Path("outputs") / artifact.relative_to(out_dir)).as_posix()
                package.write(artifact, relative)
            package.write(folds_csv, "outputs/folds.csv")
            package.write(test_csv, "test.csv")
            package.writestr("metrics.txt", "\n".join(metrics) + "\n")
        with ZipFile(pending) as package:
            damaged = package.testzip()
            if damaged is not None:
                raise OSError(f"Invalid ZIP member: {damaged}")
        pending.replace(archive)

    print("\n".join(metrics))
    print(f"Verified archive: {archive}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=root / "outputs")
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    package_results(root, args.out_dir, args.data_dir / "test.csv", args.archive)
