from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold

EXPECTED_N_OOF = 11476
EXPECTED_N_TEST = 1100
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
CLASS_SET = set(CLASS_NAMES)

DEFAULT_FOLDS_CSV = Path("outputs/folds.csv")
DEFAULT_TEST_CSV = Path("test.csv")
DEFAULT_OOF_DIR = Path("outputs/oof_preds")
DEFAULT_TEST_DIR = Path("outputs/test_preds")
DEFAULT_WEIGHTS_DIR = Path("outputs/weights")
DEFAULT_SUBMISSION_CSV = Path("outputs/submission.csv")


def validate_probs(name: str, probs: np.ndarray, expected_n: int) -> None:
    if not isinstance(probs, np.ndarray):
        raise TypeError(f"[{name}] Expected ndarray, got {type(probs)}")
    if probs.shape != (expected_n, EXPECTED_N_CLASSES):
        raise ValueError(f"[{name}] Invalid shape {probs.shape}")
    if probs.dtype != np.float32:
        raise ValueError(f"[{name}] Invalid dtype {probs.dtype}")
    if np.isnan(probs).any() or np.isinf(probs).any():
        raise ValueError(f"[{name}] Contains NaN/Inf")
    row_sums = probs.sum(axis=1)
    if np.max(np.abs(row_sums - 1.0)) > 1e-2:
        raise ValueError(f"[{name}] Row sums deviate from 1.0")


def load_available_preds(
    pred_dir: Path,
    models: List[str],
    expected_n: int,
    prefer_tta: bool = False,
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for m in models:
        tta_path = pred_dir / f"{m}_tta.npy"
        raw_path = pred_dir / f"{m}.npy"
        chosen = tta_path if (prefer_tta and tta_path.exists()) else raw_path
        if not chosen.exists():
            continue
        arr = np.load(chosen)
        validate_probs(chosen.name, arr, expected_n)
        out[m] = arr
    return out


def geometric_mean_probs(probs_list: List[np.ndarray], weights: np.ndarray | None = None) -> np.ndarray:
    eps = 1e-7
    logs = [np.log(np.clip(p, eps, 1.0)) for p in probs_list]
    if weights is None:
        w = np.ones(len(probs_list), dtype=np.float64) / len(probs_list)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.sum(w)
    agg = np.zeros_like(logs[0], dtype=np.float64)
    for wi, lp in zip(w, logs):
        agg += wi * lp
    agg -= np.max(agg, axis=1, keepdims=True)
    exp_a = np.exp(agg)
    return (exp_a / np.sum(exp_a, axis=1, keepdims=True)).astype(np.float32)


def fit_simplex_weights(oof_list: List[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    k = len(oof_list)
    init_w = np.ones(k, dtype=np.float64) / k
    bounds = [(0.0, 1.0)] * k
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    eps = 1e-7
    clipped = [np.clip(p.astype(np.float64), eps, 1.0) for p in oof_list]

    def loss_fn(w: np.ndarray) -> float:
        w = np.maximum(w, 0.0)
        s = float(np.sum(w))
        if s <= 0.0:
            return 1e9
        w = w / s
        blend = np.zeros_like(clipped[0])
        for wi, p in zip(w, clipped):
            blend += wi * p
        blend = np.clip(blend, eps, 1.0)
        blend = blend / np.sum(blend, axis=1, keepdims=True)
        return float(log_loss(y_true, blend, labels=list(range(EXPECTED_N_CLASSES))))

    res = minimize(loss_fn, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
    w = np.maximum(res.x, 0.0)
    if np.sum(w) <= 0:
        return init_w
    return w / np.sum(w)


def evaluate_nested_weighted_oof(
    oof_list: List[np.ndarray],
    y_true: np.ndarray,
    n_splits: int = 5,
) -> Tuple[float, np.ndarray]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_blend = np.zeros_like(oof_list[0], dtype=np.float32)
    weights_per_fold = []

    for _, val_idx in skf.split(np.zeros(len(y_true)), y_true):
        tr_mask = np.ones(len(y_true), dtype=bool)
        tr_mask[val_idx] = False
        tr_list = [p[tr_mask] for p in oof_list]
        w = fit_simplex_weights(tr_list, y_true[tr_mask])
        weights_per_fold.append(w)
        val_blend = np.zeros((len(val_idx), EXPECTED_N_CLASSES), dtype=np.float32)
        for wi, p in zip(w, oof_list):
            val_blend += (wi * p[val_idx]).astype(np.float32)
        oof_blend[val_idx] = val_blend

    acc = float(accuracy_score(y_true, np.argmax(oof_blend, axis=1)))
    mean_w = np.mean(weights_per_fold, axis=0)
    return acc, mean_w / np.sum(mean_w)


def fit_accuracy_weights(
    oof_list: List[np.ndarray],
    y_true: np.ndarray,
    n_samples: int = 2500,
    seed: int = 42,
) -> np.ndarray:
    """Find non-negative simplex weights maximizing accuracy (tie-broken by log-loss)."""
    k = len(oof_list)
    rng = np.random.default_rng(seed)
    probs = np.stack([p.astype(np.float64) for p in oof_list], axis=0)  # (K, N, C)
    eps = 1e-7

    # Candidate weights: uniform, single models, and Dirichlet samples across sharp/flat priors
    candidates = [np.ones(k, dtype=np.float64) / k]
    for i in range(k):
        e = np.zeros(k, dtype=np.float64)
        e[i] = 1.0
        candidates.append(e)
    for alpha in (0.5, 1.0, 2.0, 5.0):
        candidates.extend(rng.dirichlet(np.full(k, alpha), size=n_samples // 4))

    best_w = candidates[0]
    best_acc = -1.0
    best_ll = float("inf")
    row_idx = np.arange(len(y_true))

    for w in candidates:
        blend = np.tensordot(w, probs, axes=(0, 0))
        acc = float(np.mean(np.argmax(blend, axis=1) == y_true))
        if acc > best_acc or (acc == best_acc):
            p_true = np.clip(blend[row_idx, y_true], eps, 1.0)
            ll = float(-np.mean(np.log(p_true)))
            if acc > best_acc or ll < best_ll:
                best_acc = acc
                best_ll = ll
                best_w = w

    # Local coordinate refinement around best Dirichlet point
    for step in (0.05, 0.02, 0.01):
        improved = True
        while improved:
            improved = False
            for i in range(k):
                for delta in (step, -step):
                    w_try = best_w.copy()
                    w_try[i] = max(0.0, w_try[i] + delta)
                    s = float(np.sum(w_try))
                    if s <= 0.0:
                        continue
                    w_try /= s
                    blend = np.tensordot(w_try, probs, axes=(0, 0))
                    acc = float(np.mean(np.argmax(blend, axis=1) == y_true))
                    if acc >= best_acc:
                        p_true = np.clip(blend[row_idx, y_true], eps, 1.0)
                        ll = float(-np.mean(np.log(p_true)))
                        if acc > best_acc or ll < best_ll - 1e-7:
                            best_acc = acc
                            best_ll = ll
                            best_w = w_try
                            improved = True

    return best_w / np.sum(best_w)


def evaluate_nested_accuracy_oof(
    oof_list: List[np.ndarray],
    y_true: np.ndarray,
    n_splits: int = 5,
) -> Tuple[float, np.ndarray]:
    """Nested 5-fold CV for accuracy-optimized simplex weights (zero OOF weight leakage)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_blend = np.zeros_like(oof_list[0], dtype=np.float32)
    weights_per_fold = []

    for fold_i, (_, val_idx) in enumerate(skf.split(np.zeros(len(y_true)), y_true)):
        tr_mask = np.ones(len(y_true), dtype=bool)
        tr_mask[val_idx] = False
        tr_list = [p[tr_mask] for p in oof_list]
        w = fit_accuracy_weights(tr_list, y_true[tr_mask], seed=42 + fold_i)
        weights_per_fold.append(w)
        val_blend = np.zeros((len(val_idx), EXPECTED_N_CLASSES), dtype=np.float32)
        for wi, p in zip(w, oof_list):
            val_blend += (wi * p[val_idx]).astype(np.float32)
        oof_blend[val_idx] = val_blend

    acc = float(accuracy_score(y_true, np.argmax(oof_blend, axis=1)))
    mean_w = np.mean(weights_per_fold, axis=0)
    return acc, mean_w / np.sum(mean_w)


def run_tta_placeholder(models: List[str], weights_dir: Path, oof_dir: Path, test_dir: Path) -> None:
    try:
        from src.dataset import apply_dihedral_tta_view
    except Exception as exc:
        raise RuntimeError(f"Could not import apply_dihedral_tta_view from src.dataset: {exc}")

    print("[TTA] Checking saved weights...")
    for m in models:
        found = list(weights_dir.glob(f"{m}_fold*.weights.h5"))
        print(f"  {m}: {len(found)} fold weight files found in {weights_dir}")
        _ = apply_dihedral_tta_view


def verify_and_save_submission(
    test_ids: List[str],
    test_probs: np.ndarray,
    out_csv: Path,
) -> None:
    if len(test_ids) != EXPECTED_N_TEST:
        raise ValueError(f"Expected {EXPECTED_N_TEST} test IDs, got {len(test_ids)}")
    if test_probs.shape != (EXPECTED_N_TEST, EXPECTED_N_CLASSES):
        raise ValueError(f"Invalid test_probs shape {test_probs.shape}")

    pred_idx = np.argmax(test_probs, axis=1)
    pred_labels = [CLASS_NAMES[i] for i in pred_idx]

    sub = pd.DataFrame({
        "image_id": [str(x) for x in test_ids],
        "label": pred_labels,
    })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_csv, index=False)

    reloaded = pd.read_csv(out_csv, dtype={"image_id": str})
    assert len(reloaded) == EXPECTED_N_TEST, f"Row count mismatch: {len(reloaded)}"
    lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert len(lines) == EXPECTED_N_TEST + 1 and lines[0] == "image_id,label", "Header/line count invalid"
    assert reloaded["image_id"].tolist() == [str(x) for x in test_ids], "image_id order/value mismatch"
    assert not reloaded.isna().any().any(), "NaN/null values found in submission"
    assert (reloaded["label"].astype(str).str.len() > 0).all(), "Empty labels found"
    assert set(reloaded["label"]).issubset(CLASS_SET), "Invalid class names in submission"

    print("\n[SUBMISSION VERIFIED] Saved to:", out_csv)
    print("Predicted test class distribution:")
    vc = reloaded["label"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    for k, v in vc.items():
        print(f"  {k:<20}: {int(v):>4}")


def run_ensemble(
    folds_csv: Path,
    test_csv: Path,
    oof_dir: Path,
    test_dir: Path,
    out_csv: Path,
    models: List[str],
    prefer_tta: bool = False,
) -> None:
    folds_df = pd.read_csv(folds_csv, dtype={"image_id": str})
    test_df = pd.read_csv(test_csv, dtype={"image_id": str})
    y_true = folds_df["label_idx"].to_numpy(dtype=np.int64)

    oof_map = load_available_preds(oof_dir, models, len(folds_df), prefer_tta=prefer_tta)
    test_map = load_available_preds(test_dir, models, len(test_df), prefer_tta=prefer_tta)

    common = [m for m in models if m in oof_map and m in test_map]
    if not common:
        raise RuntimeError("No matching models found in both oof_preds and test_preds.")

    oof_list = [oof_map[m] for m in common]
    test_list = [test_map[m] for m in common]

    single_accs = {m: float(accuracy_score(y_true, np.argmax(oof_map[m], axis=1))) for m in common}
    best_model = max(single_accs, key=single_accs.get)
    best_acc = single_accs[best_model]

    print("\nSingle-model OOF accuracies:")
    for m in common:
        print(f"  {m:<16}: {single_accs[m]:.5f}")

    eq_oof = np.mean(oof_list, axis=0).astype(np.float32)
    eq_test = np.mean(test_list, axis=0).astype(np.float32)
    eq_acc = float(accuracy_score(y_true, np.argmax(eq_oof, axis=1)))

    opt_acc, opt_w = evaluate_nested_weighted_oof(oof_list, y_true, n_splits=5)
    opt_oof = np.sum([wi * p for wi, p in zip(opt_w, oof_list)], axis=0).astype(np.float32)
    opt_test = np.sum([wi * p for wi, p in zip(opt_w, test_list)], axis=0).astype(np.float32)

    acc_opt_acc, acc_opt_w = evaluate_nested_accuracy_oof(oof_list, y_true, n_splits=5)
    acc_opt_oof = np.sum([wi * p for wi, p in zip(acc_opt_w, oof_list)], axis=0).astype(np.float32)
    acc_opt_test = np.sum([wi * p for wi, p in zip(acc_opt_w, test_list)], axis=0).astype(np.float32)

    geom_oof = geometric_mean_probs(oof_list)
    geom_test = geometric_mean_probs(test_list)
    geom_acc = float(accuracy_score(y_true, np.argmax(geom_oof, axis=1)))

    wgeom_oof = geometric_mean_probs(oof_list, weights=acc_opt_w)
    wgeom_test = geometric_mean_probs(test_list, weights=acc_opt_w)
    wgeom_acc = float(accuracy_score(y_true, np.argmax(wgeom_oof, axis=1)))

    candidates = {
        "best_single": (best_acc, oof_map[best_model], test_map[best_model]),
        "equal_mean": (eq_acc, eq_oof, eq_test),
        "nested_logloss_mean": (opt_acc, opt_oof, opt_test),
        "nested_acc_mean": (acc_opt_acc, acc_opt_oof, acc_opt_test),
        "geometric_mean": (geom_acc, geom_oof, geom_test),
        "weighted_geom_mean": (wgeom_acc, wgeom_oof, wgeom_test),
    }

    print("\nStrategy comparison vs best single:")
    for name, (acc, _, _) in candidates.items():
        print(f"  {name:<22}: {acc:.5f} (delta={acc - best_acc:+.5f})")
    print("  Nested log-loss weights:", {m: round(float(w), 4) for m, w in zip(common, opt_w)})
    print("  Nested accuracy weights:", {m: round(float(w), 4) for m, w in zip(common, acc_opt_w)})

    best_strat = max(
        [k for k in candidates if k != "best_single"],
        key=lambda k: candidates[k][0],
    )
    if candidates[best_strat][0] > best_acc:
        chosen_name, chosen_acc, _, chosen_test = (
            best_strat,
            candidates[best_strat][0],
            candidates[best_strat][1],
            candidates[best_strat][2],
        )
    else:
        chosen_name, chosen_acc, _, chosen_test = (
            "best_single",
            best_acc,
            oof_map[best_model],
            test_map[best_model],
        )

    print(f"\nSelected strategy: {chosen_name} (OOF Acc={chosen_acc:.5f})")
    verify_and_save_submission(test_df["image_id"].tolist(), chosen_test, out_csv)


def run_self_test() -> None:
    print("[SELF-TEST] Running synthetic ensemble & submission verification...")
    rng = np.random.default_rng(42)
    n_oof = EXPECTED_N_OOF
    n_test = EXPECTED_N_TEST

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        folds_csv = tmp / "folds.csv"
        test_csv = tmp / "test.csv"
        oof_dir = tmp / "oof_preds"
        test_dir = tmp / "test_preds"
        out_csv = tmp / "submission.csv"
        oof_dir.mkdir(parents=True, exist_ok=True)
        test_dir.mkdir(parents=True, exist_ok=True)

        y_true = np.repeat(np.arange(EXPECTED_N_CLASSES), n_oof // EXPECTED_N_CLASSES)
        rem = n_oof - len(y_true)
        if rem > 0:
            y_true = np.concatenate([y_true, np.arange(rem)])
        rng.shuffle(y_true)

        pd.DataFrame({
            "image_id": [f"{i:012d}" for i in range(n_oof)],
            "label": [CLASS_NAMES[i] for i in y_true],
            "label_idx": y_true,
            "fold": np.arange(n_oof) % 5,
        }).to_csv(folds_csv, index=False)

        pd.DataFrame({
            "image_id": [f"test_{i:04d}" for i in range(n_test)],
        }).to_csv(test_csv, index=False)

        models = ["vgg", "resnet", "multiscale_se", "convnext"]
        strengths = [2.2, 2.5, 2.6, 2.7]
        for m, s in zip(models, strengths):
            l_oof = rng.normal(0.0, 1.0, size=(n_oof, EXPECTED_N_CLASSES))
            l_oof[np.arange(n_oof), y_true] += s
            e_oof = np.exp(l_oof - l_oof.max(axis=1, keepdims=True))
            np.save(oof_dir / f"{m}.npy", (e_oof / e_oof.sum(axis=1, keepdims=True)).astype(np.float32))

            l_test = rng.normal(0.0, 1.0, size=(n_test, EXPECTED_N_CLASSES))
            e_test = np.exp(l_test - l_test.max(axis=1, keepdims=True))
            np.save(test_dir / f"{m}.npy", (e_test / e_test.sum(axis=1, keepdims=True)).astype(np.float32))

        run_ensemble(
            folds_csv=folds_csv,
            test_csv=test_csv,
            oof_dir=oof_dir,
            test_dir=test_dir,
            out_csv=out_csv,
            models=models,
        )
        print("[SELF-TEST PASSED] src/ensemble.py end-to-end.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Member 6: TTA, Ensemble & Submission")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["vgg", "resnet", "multiscale_se", "convnext", "hybrid_vit"],
    )
    parser.add_argument("--folds-csv", type=Path, default=DEFAULT_FOLDS_CSV)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--oof-dir", type=Path, default=DEFAULT_OOF_DIR)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_SUBMISSION_CSV)
    parser.add_argument("--prefer-tta", action="store_true")
    parser.add_argument("--run-tta", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.run_tta:
        run_tta_placeholder(args.models, args.weights_dir, args.oof_dir, args.test_dir)

    run_ensemble(
        folds_csv=args.folds_csv,
        test_csv=args.test_csv,
        oof_dir=args.oof_dir,
        test_dir=args.test_dir,
        out_csv=args.out_csv,
        models=args.models,
        prefer_tta=args.prefer_tta,
    )


if __name__ == "__main__":
    main()