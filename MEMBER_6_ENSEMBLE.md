# Member 6 Report — 5-Model Error Analysis, Ensembling & Final Submission Audit

## Scope & Ownership
- **Role:** Member 6 (Error Analysis, Ensembling & Final Submission Lead)
- **Scripts:** `src/analysis.py`, `src/ensemble.py`, `src/make_report_plots.py`
- **Verified Outputs:** `outputs/plots/`, `outputs/worst_errors.csv`, `outputs/submission.csv`
- **Constraint respected:** Locked `outputs/folds.csv` (`StratifiedKFold(5, shuffle=True, random_state=42)`) was never modified.

---

## 1. Individual From-Scratch Model Results (All 5 Models, 5-Fold OOF)

| Model | Params | Overall OOF Acc | Fold Mean ± Std | Per-Fold Accuracies (`0..4`) |
| :--- | --: | :-: | :-: | :--- |
| **`CustomVGG`** (`vgg`) | 4,853,099 | **97.94%** (`0.97944`) | `97.94% ± 0.34%` | `98.21, 98.08, 97.91, 98.21, 97.30` |
| **`CustomResNet`** (`resnet`) | 11,221,195 | **97.86%** (`0.97856`) | `97.86% ± 0.21%` | `98.08, 97.95, 97.65, 98.04, 97.56` |
| **`CustomMultiScaleSE`** (`multiscale_se`) | 5,907,567 | **97.80%** (`0.97804`) | `97.80% ± 0.94%` | `98.43, 98.21, 98.04, 98.39, 95.95` |
| **`CustomHybridViT`** (`hybrid_vit`) | 723,179 | **94.50%** (`0.94502`) | `94.50% ± 0.34%` | `94.86, 94.51, 94.47, 94.77, 93.90` |
| **`CustomConvNeXt`** (`convnext`) | 7,460,043 | **91.96%** (`0.91957`) | `91.96% ± 1.26%` | `90.94, 92.68, 90.89, 94.12, 91.15` |

### Pairwise Error Correlation (Lower = Stronger Ensemble Synergy)
| Model | `vgg` | `resnet` | `multiscale_se` | `convnext` | `hybrid_vit` |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **`vgg`** | 1.0000 | 0.5848 | 0.4601 | 0.2664 | 0.3098 |
| **`resnet`** | 0.5848 | 1.0000 | 0.4582 | 0.2571 | 0.2916 |
| **`multiscale_se`** | 0.4601 | 0.4582 | 1.0000 | 0.2880 | 0.3317 |
| **`convnext`** | 0.2664 | 0.2571 | 0.2880 | 1.0000 | 0.4530 |
| **`hybrid_vit`** | 0.3098 | 0.2916 | 0.3317 | 0.4530 | 1.0000 |

---

## 2. Ensemble Strategy Comparison (Zero-Leakage Nested 5-Fold CV)

| Strategy | OOF Accuracy | Gain vs Best Single (`vgg`) |
| :--- | :-: | :-: |
| `best_single` (`vgg`) | `97.944%` (`0.97944`) | `+0.000%` |
| `nested_logloss_mean` *(raw log-loss on label-smoothed probs)* | `98.179%` (`0.98179`) | `+0.235%` |
| `equal_mean` (5 models) | `98.301%` (`0.98301`) | `+0.357%` |
| `geometric_mean` (5 models) | `98.362%` (`0.98362`) | `+0.418%` |
| `weighted_geom_mean` (5 models) | `98.458%` (`0.98458`) | `+0.514%` |
| **`nested_acc_mean` (Selected Final Strategy)** | **`98.466%` (`0.98466`)** | **`+0.523%`** |

- **Selected Nested Accuracy-Optimized Weights (all 5 models contribute):**
  - `multiscale_se`: `0.3107`
  - `resnet`: `0.2659`
  - `vgg`: `0.2420`
  - `convnext`: `0.1038`
  - `hybrid_vit`: `0.0776`
- **Why accuracy-optimized simplex search beat raw log-loss optimization:** Because all models were trained with `label_smoothing=0.1`, raw un-sharpened log-loss penalizes slight calibration differences and drops lower-confidence models (`resnet`, `convnext`, `hybrid_vit`), whereas nested Dirichlet + coordinate search on Accuracy utilizes all 5 diverse architectures and reduces total errors by **>25%** (`236` errors → `~170–176` errors out of `11,476` images).

---

## 3. Final 5-Model Weighted Ensemble Per-Class Metrics

| Idx | Class | Recall | Precision | F1 | Support |
| :-: | :--- | :---: | :---: | :---: | :---: |
| 0 | `baseball_field` | 0.9978 | 0.9989 | 0.9984 | 919 |
| 1 | `beach` | 0.9973 | 0.9973 | 0.9973 | 1099 |
| 2 | `dense_residential` | 0.9666 | 0.9666 | 0.9666 | 1109 |
| 3 | `farmland` | 0.9953 | 0.9834 | 0.9893 | 1070 |
| 4 | `forest` | 0.9905 | 0.9916 | 0.9910 | 950 |
| 5 | `harbor` | 0.9935 | 0.9972 | 0.9954 | 1079 |
| 6 | `medium_residential` | 0.9525 | 0.9392 | 0.9458 | 990 |
| 7 | `parking_lot` | 0.9963 | 0.9972 | 0.9968 | 1090 |
| 8 | `river` | 0.9793 | 0.9891 | 0.9842 | 1110 |
| 9 | `sparse_residential` | 0.9720 | 0.9798 | 0.9759 | 1000 |
| 10 | `storage_tanks` | 0.9953 | 0.9962 | 0.9958 | 1060 |

### Top-10 Most Confused Pairs (Final Weighted Ensemble)
1. `medium_residential -> dense_residential`: 35 errors
2. `dense_residential -> medium_residential`: 34 errors
3. `sparse_residential -> medium_residential`: 23 errors
4. `river -> farmland`: 15 errors
5. `medium_residential -> sparse_residential`: 11 errors
6. `forest -> sparse_residential`: 6 errors
7. `sparse_residential -> forest`: 4 errors
8. `harbor -> river`: 3 errors
9. `farmland -> river`: 3 errors
10. `storage_tanks -> sparse_residential`: 2 errors

---

## 4. Final Submission Verification (`outputs/submission.csv`)
- **Lines:** `1,101` (`image_id,label` header + `1,100` predictions)
- **ID Ordering:** Programmatically verified exact 1-to-1 match with official `test.csv`
- **Nulls / NaNs / Invalid Labels:** `0`
- **Predicted Test Class Distribution:** `96` (`river`) to `102` (`farmland`, `sparse_residential`) across all 11 classes (tightly centered around `100/class`).

---

## 5. Presentation Visuals Generated (`outputs/plots/`)
- `outputs/plots/model_comparison.png` — 5-fold OOF accuracy & error counts across all 5 models and ensembles
- `outputs/plots/learning_curves.png` — 5-fold mean ± std train & validation convergence curves
- `outputs/plots/cm_final_ensemble_norm.png` — Normalized OOF confusion matrix for the final 5-model ensemble
- `outputs/plots/cm_vgg_raw.png`, `cm_vgg_norm.png`, `cm_ensemble_equal_raw.png`, `cm_ensemble_equal_norm.png`
- `outputs/plots/worst_errors_grid.png` — Visual 3×4 gallery of the 12 highest-confidence ensemble mistakes
