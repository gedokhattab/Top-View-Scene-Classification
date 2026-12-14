"""Train Hybrid ViT on the team's five locked folds."""

import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "src"))
    import train

    if len(sys.argv) == 1:
        sys.argv.append("--smoke-test")
    sys.argv[1:1] = [
        "--out-dir", str(root / "outputs"),
        "--batch-size", "16",
        "--lr", "0.001",
        "--weight-decay", "0.01",
        "--warmup-epochs", "3",
        "--mixup",
    ]
    sys.argv.extend([
        "--model", "hybrid_vit",
        "--folds-csv", str(root / "outputs" / "folds.csv"),
        "--folds", "0", "1", "2", "3", "4",
        "--verbose", "2",
        "--final-only",
    ])
    train.main()


if __name__ == "__main__":
    main()
