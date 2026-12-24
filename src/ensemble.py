"""Run from the project root: python src/ensemble_weighted.py"""
from pathlib import Path

import numpy as np
import pandas as pd

# Mean weights from the original 5-fold OOF accuracy search.
# Refit with ensemble.py if the models or training data change.
WEIGHTS = {
    "vgg": 0.2420385123574101,
    "resnet": 0.26588913432274,
    "multiscale_se": 0.31070132303751286,
    "convnext": 0.103768369990019,
    "hybrid_vit": 0.0776026602923181,
}
CLASSES = [
    "baseball_field", "beach", "dense_residential", "farmland",
    "forest", "harbor", "medium_residential", "parking_lot",
    "river", "sparse_residential", "storage_tanks",
]


def main():
    outputs = Path("outputs")
    # Use only IDs, never the labels from an existing submission.
    source = Path("test.csv")
    if not source.exists():
        source = outputs / "submission.csv"
        print("Using existing submission ID order. Verify it matches the prediction rows.")

    ids = pd.read_csv(source, usecols=["image_id"], dtype=str)["image_id"]
    if len(ids) != 1100 or ids.isna().any() or ids.duplicated().any():
        raise ValueError("Expected 1100 unique, non-empty test IDs.")

    # Each row is one image. Each column is one class.
    combined = np.zeros((len(ids), len(CLASSES)), dtype=np.float64)
    for model, weight in WEIGHTS.items():
        probs = np.load(outputs / "test_preds" / f"{model}.npy", allow_pickle=False)
        if probs.shape != combined.shape or not np.isfinite(probs).all():
            raise ValueError(f"Invalid shape or non-finite values in {model}")
        if probs.min() < -1e-6 or probs.max() > 1.000001 or not np.allclose(probs.sum(axis=1), 1, atol=0.01):
            raise ValueError(f"Invalid probabilities in {model}")
        combined += weight * probs.astype(np.float64)

    # Choose the class with the highest weighted probability for each image.
    predictions = np.argmax(combined.astype(np.float32), axis=1)
    labels = [CLASSES[i] for i in predictions]
    submission = pd.DataFrame({"image_id": ids, "label": labels})
    destination = outputs / "submission_weighted.csv"
    submission.to_csv(destination, index=False)
    print(f"Saved {len(submission)} predictions to {destination}")


if __name__ == "__main__":
    main()
