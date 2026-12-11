# Top-View Scene Classification — Ultimate Project Definition & 6-Person Team Playbook

> **How to use this file with your AI agent:**
> Give your AI agent **this entire file** as context, then paste **your specific Member Prompt** from [Section 6](#6-member-assignments--copy-paste-ai-prompts). Every member's prompt is self-contained and adheres to the shared contract so all outputs plug together without merge conflicts or mismatched shapes.

---

## 1. Project Overview & Strict Competition Rules

- **Task:** Multi-class image classification of overhead / top-view scenes into **11 classes**.
- **Competition Dataset Path (Kaggle):** `/kaggle/input/fcis-2026-nn-top-view-scene-classification`
- **Evaluation Metric:** **Accuracy** (higher is better). Final ranking uses a hidden private test split, so **Stratified 5-Fold Cross-Validation (CV)** and **Out-of-Fold (OOF) ensembling** take priority over public leaderboard overfitting.
- **Strict From-Scratch Rule:**
  - Must submit at least **4 models built completely from scratch** using manual `tf.keras.layers`.
  - **FORBIDDEN:** `tf.keras.applications.*`, `torchvision.models.*`, `timm`, or any pretrained / ready-made backbone weights or factories.
- **Compute Strategy:**
  - **Local PC:** Code writing, CSV/shape checks, and 1-batch CPU smoke tests (TF `2.22.0`, CPU-only locally).
  - **Training & Inference:** Run on any **GPU environment** each member prefers (e.g., Google Colab, Kaggle Notebooks, cloud GPU, or a teammate's local NVIDIA GPU — **Member 1 is not using Kaggle for training**). Because we have 6 people, **each model owner trains their own model on their own GPU environment in parallel**.
  - Enable `mixed_float16` on GPUs that support it for ~2× speedup (always keep the final `Dense(11)` classification output/logits in `float32`!).

---

## 2. Verified Dataset Facts (Milestone 0 Complete)

All audits below were verified across every single image using [`src/eda_and_folds.py`](src/eda_and_folds.py) (see [`milestone_0.md`](milestone_0.md)):

- **Train:** `11,476` labeled images | `0` missing | `0` corrupted | `0` nulls | `0` exact MD5 duplicates
- **Test:** `1,100` unlabeled images | `0` missing | `0` corrupted
- **Sample Submission:** `1,100` rows with columns `image_id,label`
- **Resolution & Format:** **100% are `(256, 256)` RGB JPEGs** (both train and test)
- **Path Caveat:** Locally the train folder is capitalized `Data/` (Windows is case-insensitive); on Kaggle/Linux it may be `data/` or `Data/`. Always resolve dynamically (`Data` if it exists else `data`).
- **CSV Caveat:** Always read `labels.csv`, `test.csv`, `sample_submission.csv`, and `outputs/folds.csv` with `dtype={"image_id": str}` because 23 train IDs are all-numeric 12-digit strings that Excel/pandas could otherwise corrupt into scientific notation. (Local `labels.csv` has already been cleaned and repaired.)

### Locked Class Mapping (`label_idx` = Alphabetical Order)

> **CRITICAL:** Do NOT alter this mapping. Every model's output probability vector index `0..10` MUST match this exact order.

| `label_idx` | Class Name (`label`) | Train Count | Key Visual Challenge |
| :---: | :--- | :---: | :--- |
| `0` | `baseball_field` | 919 | Diamond-shaped infields |
| `1` | `beach` | 1,099 | Sand + open water/waves (confusable with `river`/`harbor`) |
| `2` | `dense_residential` | 1,109 | Tightly packed houses (**keep `256×256` resolution!**) |
| `3` | `farmland` | 1,070 | Cultivated parcels (varies heavily by season/color) |
| `4` | `forest` | 950 | Continuous tree cover |
| `5` | `harbor` | 1,079 | Water + docks, piers, boats (confusable with `river`/`beach`) |
| `6` | `medium_residential` | 990 | Regularly spaced houses + yards |
| `7` | `parking_lot` | 1,090 | Rows of cars / painted lines |
| `8` | `river` | 1,110 | Water + winding banks |
| `9` | `sparse_residential` | 1,000 | Scattered houses + open land/trees |
| `10` | `storage_tanks` | 1,060 | Groups of round tanks |
| — | **Total** | **11,476** | Well-balanced (`919`–`1,110` per class) |

### Locked Cross-Validation Split
- File: `outputs/folds.csv`
- Method: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Columns: `image_id` (str), `label` (str), `label_idx` (`0..10`), `fold` (`0..4`)
- **Rule:** NEVER regenerate or reshuffle folds. Everyone uses the exact same `outputs/folds.csv`.

---

## 3. Repository Structure

```text
Project/
├── Data/                          # Train images (11,476 .jpg, 256×256 RGB)
├── test/                          # Test images (1,100 .jpg, 256×256 RGB)
├── labels.csv                     # Repaired clean 2-col: image_id,label (11,476 rows)
├── test.csv                       # 1,100 image_id rows
├── sample_submission.csv          # 1,100 image_id,label rows
├── milestone_0.md                 # Completed Milestone 0 audit report
├── plan.md                        # Original phased roadmap
├── PROJECT_PLAYBOOK.md            # This file (single source of truth)
├── src/
│   ├── eda_and_folds.py           # [DONE] Milestone 0 audit + locked folds.csv
│   ├── dataset.py                 # [Member 1] Shared tf.data pipeline & augmentations
│   ├── train.py                   # [Member 1] Unified 5-fold trainer & .npy exporter
│   ├── models.py                  # [Members 2-5] Shared registry of custom models
│   ├── analysis.py                # [Member 6] OOF metrics, confusion matrix & error audit
│   └── ensemble.py                # [Member 6] Dihedral TTA, blend optimization & submission
└── outputs/
    ├── folds.csv                  # [DONE] Locked Stratified 5-Fold split
    ├── weights/                   # Saved best fold weights (<model>_fold<k>.weights.h5)
    ├── oof_preds/                 # <model>.npy  -> float32, shape (11476, 11)
    ├── test_preds/                # <model>.npy  -> float32, shape (1100, 11)
    ├── plots/                     # Confusion matrices & training curves
    └── submission.csv             # Final verified submission (1,101 lines incl. header)
```

---

## 4. Shared Technical Contract (Mandatory for ALL Members)

To ensure zero integration bugs, every file and model MUST adhere to these exact interfaces:

### A. Model Builder Contract (`src/models.py`)
Every model is a factory function registered in `MODEL_REGISTRY`:
```python
def build_<model_name>(
    input_shape=(256, 256, 3),
    num_classes=11,
    dropout_rate=0.3,
) -> tf.keras.Model:
    ...
```
- **Input:** `float32` tensor in `[0.0, 1.0]` of shape `(batch, 256, 256, 3)`.
- **Output:** Softmax probabilities of shape `(batch, 11)` with `dtype="float32"` on the final layer (safe for `mixed_float16` training!).
- **From-Scratch Only:** Every layer must come from `tf.keras.layers` (or custom `tf.keras.layers.Layer` subclasses). No `tf.keras.applications.*`.
- **Registry keys:** `"vgg"`, `"resnet"`, `"multiscale_se"`, `"convnext"`, `"hybrid_vit"` (Member 5 picks one as primary; optional 5th model can use the other).

### B. Saved Prediction Contract
For every trained model `<name>`:
- `outputs/oof_preds/<name>.npy`
  - `dtype`: `np.float32`
  - `shape`: `(11476, 11)`
  - **Row order:** Exact row order of `outputs/folds.csv`
  - **Values:** Valid probabilities (`>= 0`, `<= 1`, each row sums to `~1.0`, zero `NaN`/`Inf`)
- `outputs/test_preds/<name>.npy`
  - `dtype`: `np.float32`
  - `shape`: `(1100, 11)`
  - **Row order:** Exact row order of `test.csv`
  - **Values:** Average of the 5 fold models' predicted probabilities (with or without TTA — if TTA is saved separately, name it `<name>_tta.npy` so raw predictions stay comparable!)

### C. Shared Training Recipe (Baseline Defaults)
- **Optimizer:** `AdamW` (weight decay e.g. `1e-4` to `1e-2`, tuned per architecture)
- **LR Schedule:** `CosineDecay` (with optional linear warmup for first 3–5 epochs, especially helpful for `ConvNeXt` / `HybridViT`)
- **Loss:** `CategoricalCrossentropy(label_smoothing=0.1)` (with one-hot labels)
- **Callbacks:** `ModelCheckpoint` (save best `val_accuracy` weights), `EarlyStopping` (patience `10–15`, `restore_best_weights=True`), `CSVLogger`
- **Precision:** `mixed_float16` on Kaggle GPU, `float32` on local CPU.
- **Reproducibility:** Fixed seed (`42`), resume-by-fold CLI flag (`--folds 0 1 2 3 4` or `--fold 0`).

### D. Final Submission Contract (`outputs/submission.csv`)
- Header: `image_id,label`
- Total lines: `1,101` (`1` header + `1,100` predictions)
- `image_id` column strictly equals `test.csv["image_id"]` in exact order (as strings!)
- `label` column contains only the 11 exact lowercase class names from Section 2
- Zero `NaN`, null, or empty values

---

## 5. Team Overview & Parallel Execution Timeline

| Member | Role | Primary Ownership | Model / Output Key |
| :-: | :--- | :--- | :--- |
| **1** | **Pipeline & Training Lead** | `src/dataset.py`, `src/train.py`, GPU runner template | Shared infra (+ optional 5th model) |
| **2** | **Model 1 — `CustomVGG` & Baseline** | `build_vgg` in `src/models.py` + first `submission.csv` | `vgg` |
| **3** | **Model 2 — `CustomResNet`** | `build_resnet` in `src/models.py` | `resnet` |
| **4** | **Model 3 — `CustomMultiScaleSE`** | `build_multiscale_se` in `src/models.py` | `multiscale_se` |
| **5** | **Model 4 — `CustomConvNeXt` / `CustomHybridViT`** | `build_convnext` or `build_hybrid_vit` in `src/models.py` | `convnext` or `hybrid_vit` |
| **6** | **Error Analysis, TTA & Ensemble Lead** | `src/analysis.py`, `src/ensemble.py`, final `submission.csv` | Final ensemble + submission |

### Execution Phases
1. **Phase 1 — Sync (Day 1):**
   - Member 1 builds `src/dataset.py` + `src/train.py` (environment-agnostic: works locally, on Colab, Kaggle, or any GPU machine).
   - Members 2–5 write their model code in `src/models.py` against the Section 4A contract (can run 1-batch CPU forward-pass checks locally!).
   - Member 6 builds `src/analysis.py` + `src/ensemble.py` and tests them on synthetic dummy `(11476, 11)` / `(1100, 11)` arrays.
2. **Phase 2 — Parallel 5-Fold Training:**
   - Member 2 runs Fold 0 smoke test first, verifies end-to-end training and generates the **first valid `submission.csv`** to prove the submission pipeline works.
   - Members 2, 3, 4, and 5 train all 5 folds in parallel on their own GPU environments (Colab/Kaggle/local GPU) and share their `oof_preds/<name>.npy`, `test_preds/<name>.npy`, and `weights/`.
3. **Phase 3 — Error Analysis & Iteration:**
   - Member 6 runs `src/analysis.py` on all 4 OOF arrays (per-model accuracy, confusion matrices, model correlation matrix, top confused pairs).
   - Team applies targeted improvements (e.g., enabling Mixup/CutMix, adjusting dropout/weight decay, tuning color jitter, or Member 1 training a 5th model like `hybrid_vit` / `convnext`).
4. **Phase 4 — TTA, Ensembling & Final Submission:**
   - Run 4× or 8× dihedral TTA (using saved fold weights) to produce `<name>_tta.npy`.
   - Member 6 optimizes blend weights via OOF CV (`scipy.optimize.minimize` / Dirichlet / grid search), checks CV gain over best single model, generates & validates final `outputs/submission.csv`.

---

## 6. Member Assignments & Copy-Paste AI Prompts

Each member should share this entire `PROJECT_PLAYBOOK.md` with their AI agent and then send their prompt below.

---

### Member 1 — Data Pipeline & Training Infrastructure Lead

- **Owns:** `src/dataset.py`, `src/train.py`, optional GPU runner notebook template.
- **Does NOT edit:** Other members' model definitions (only expose `MODEL_REGISTRY` import).

**Copy-Paste Prompt for Member 1's AI Agent:**
```text
You are helping Member 1 (Pipeline & Training Infrastructure Lead) on the project defined in PROJECT_PLAYBOOK.md.

Build two clean, modular, production-ready Python files that follow every contract in Section 4 of PROJECT_PLAYBOOK.md:

1. `src/dataset.py`:
   - Dynamically resolve image directory: use `Data/` if it exists, otherwise `data/` (for Kaggle Linux case-sensitivity).
   - Always load CSVs with `dtype={"image_id": str}`.
   - Keep native `256x256` RGB resolution, decode JPEG, normalize pixel values to float32 in `[0.0, 1.0]`.
   - Implement a `tf.data` pipeline with `.cache()` (optional flag for low-RAM local testing) and `.prefetch(tf.data.AUTOTUNE)`.
   - Top-view training augmentations (configurable):
     - Random horizontal & vertical flips + random 90° rotations (`tf.image.rot90`).
     - Mild random brightness, contrast, saturation, hue jitter (keep values clipped to `[0, 1]`).
     - Low-probability grayscale conversion (~10%, converted back to 3 channels) so models learn structure over seasonal color.
     - Optional batch-level **Mixup** and **CutMix** toggle (off by default, easy CLI flag `--mixup` / `--cutmix` for Milestone 3).
   - Clean functions: `build_train_dataset(...)`, `build_val_dataset(...)`, `build_test_dataset(...)`, plus a helper `apply_dihedral_tta_view(image, view_idx)` for view indices `0..7` (4 rotations × 2 flip states) so Member 6 can reuse it.
   - One-hot encode labels to `(11,)` float32 matching `label_idx` `0..10` from `outputs/folds.csv`.

2. `src/train.py`:
   - CLI interface using `argparse`: `--model`, `--data-dir`, `--folds-csv`, `--out-dir`, `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--label-smoothing`, `--dropout`, `--folds` (e.g., `0 1 2 3 4` or `0`), `--mixed-precision`, `--mixup`, `--cutmix`, `--seed`, `--save-tta` (optional).
   - Import `get_model(name, input_shape, num_classes, dropout_rate)` from `src/models.py` (do NOT import `tf.keras.applications.*`).
   - Enable `mixed_float16` policy when `--mixed-precision` is set and a GPU is present.
   - Use `AdamW` + warmup + `CosineDecay` LR schedule + `CategoricalCrossentropy(label_smoothing=...)`.
   - Save best weights per fold to `<out-dir>/weights/<model>_fold<k>.weights.h5` (monitor `val_accuracy`), log epoch metrics to CSV (`<out-dir>/logs/<model>_fold<k>.csv`), and use `EarlyStopping(patience=12, restore_best_weights=True)`.
   - Support **resume-by-fold** and safe partial runs: save per-fold OOF predictions & test predictions or merge cleanly into `<out-dir>/oof_preds/<model>.npy` (`(11476, 11)`, exact `folds.csv` row order) and `<out-dir>/test_preds/<model>.npy` (`(1100, 11)`, exact `test.csv` row order, float32).
   - Also support a `--smoke-test` flag that runs 1 batch forward/backward on CPU with dummy data or 2 real batches to verify shapes/dtypes/saving before running on a GPU.
   - Print final per-fold accuracy and overall OOF accuracy after completing folds.

Constraints:
- TensorFlow / Keras only (`tf.keras.layers`), no pretrained models.
- Environment-agnostic: works locally (Windows, `Data/`, CPU) and on any GPU environment (Linux/Windows, Colab, Kaggle, or local NVIDIA GPU) via `--data-dir`. Do NOT hardcode Kaggle paths.
- Finish with a quick verification script/command proving dataset shapes, augmentation ranges `[0, 1]`, and `train.py --smoke-test`.
```

---

### Member 2 — Model 1: `CustomVGG` & Baseline Submission

- **Owns:** `build_vgg` in `src/models.py`, `outputs/oof_preds/vgg.npy`, `outputs/test_preds/vgg.npy`, and the team's **first valid `submission.csv`**.

**Copy-Paste Prompt for Member 2's AI Agent:**
```text
You are helping Member 2 (Model 1: CustomVGG & Baseline Lead) on the project defined in PROJECT_PLAYBOOK.md.

Your tasks:
1. Implement `build_vgg(input_shape=(256, 256, 3), num_classes=11, dropout_rate=0.35)` from scratch in `src/models.py` (registering `"vgg"` in `MODEL_REGISTRY` and keeping `MODEL_REGISTRY` / `get_model()` clean so Members 3–5 can add theirs without conflicts):
   - Use ONLY `tf.keras.layers` (NO `tf.keras.applications.*`).
   - 5 progressive convolutional stages for native `256x256` input (e.g., channels `32 -> 64 -> 128 -> 256 -> 512` or `64 -> 128 -> 256 -> 512 -> 512`), each with 2× `Conv2D(3x3, padding="same", use_bias=False)` -> `BatchNormalization` -> `ReLU` -> `MaxPool2D(2x2)` (optional `SpatialDropout2D` in deeper blocks).
   - Head: `GlobalAveragePooling2D` -> `Dropout(dropout_rate)` -> `Dense(256, use_bias=False)` -> `BatchNormalization` -> `ReLU` -> `Dropout(dropout_rate)` -> `Dense(num_classes, activation="softmax", dtype="float32")`.
   - Keep parameter count reasonable for 11,476 images (avoid giant Flatten + 4096-unit FC layers that overfit heavily).

2. Run a local CPU sanity check:
   - Print `model.summary()` and total param count.
   - Verify a dummy input `(2, 256, 256, 3)` returns shape `(2, 11)`, dtype `float32`, rows sum to `~1.0`, no NaNs.

3. Provide exact Kaggle training commands using Member 1's `src/train.py`:
   - First a **Fold 0 smoke run** to verify GPU speed, memory, convergence, and validation accuracy.
   - Then all **5 folds** saving `outputs/weights/vgg_fold{0..4}.weights.h5`, `outputs/oof_preds/vgg.npy`, and `outputs/test_preds/vgg.npy`.
   - Write a small verification snippet that asserts `vgg.npy` shapes/dtypes/no-NaNs and generates the team's **first valid `outputs/submission.csv`** matching Section 4D of PROJECT_PLAYBOOK.md.
```

---

### Member 3 — Model 2: `CustomResNet`

- **Owns:** `build_resnet` in `src/models.py`, `outputs/oof_preds/resnet.npy`, `outputs/test_preds/resnet.npy`.

**Copy-Paste Prompt for Member 3's AI Agent:**
```text
You are helping Member 3 (Model 2: CustomResNet) on the project defined in PROJECT_PLAYBOOK.md.

Your tasks:
1. Implement `build_resnet(input_shape=(256, 256, 3), num_classes=11, dropout_rate=0.3)` from scratch in `src/models.py` and register `"resnet"` in `MODEL_REGISTRY`:
   - Use ONLY `tf.keras.layers` (NO `tf.keras.applications.*`).
   - Build a clean custom residual block helper `residual_block(x, filters, stride=1, drop_rate=0.0)`:
     - Main path: `Conv2D(3x3, strides=stride, padding="same", use_bias=False)` -> `BatchNormalization` -> `ReLU` -> `Conv2D(3x3, padding="same", use_bias=False)` -> `BatchNormalization`.
     - Shortcut path: identity if `stride == 1` and channels match, else `Conv2D(1x1, strides=stride, use_bias=False)` -> `BatchNormalization`.
     - Combine with `Add([main, shortcut])` -> `ReLU`. (Optional Stochastic Depth / DropPath for regularization.)
   - Recommended ResNet-18/34-style layout suited for 11,476 `256x256` images:
     - Stem: `Conv2D(64, 3x3, strides=2, padding="same", use_bias=False)` -> `BN` -> `ReLU` -> `Conv2D(64, 3x3, padding="same", use_bias=False)` -> `BN` -> `ReLU` -> `MaxPool2D(3x3, strides=2, padding="same")`.
     - 4 residual stages: e.g. `[2, 2, 2, 2]` or `[3, 4, 4, 2]` blocks with filters `64 -> 128 -> 256 -> 512`.
     - Head: `GlobalAveragePooling2D` -> `Dropout(dropout_rate)` -> `Dense(num_classes, activation="softmax", dtype="float32")`.
   - Use `he_normal` kernel initializer.

2. Verify locally on CPU:
   - Print `model.summary()` and total param count.
   - Verify dummy input `(2, 256, 256, 3)` outputs `(2, 11)` float32 probabilities summing to `~1.0` with no NaNs.
   - Confirm `float16` policy compatibility (final layer outputs `float32`).

3. Provide recommended Kaggle GPU hyperparameters (LR, weight decay, batch size, epochs, optional Mixup/CutMix) and the exact `src/train.py` command to train all 5 folds and verify `outputs/oof_preds/resnet.npy` `(11476, 11)` and `outputs/test_preds/resnet.npy` `(1100, 11)`.
```

---

### Member 4 — Model 3: `CustomMultiScaleSE`

- **Owns:** `build_multiscale_se` in `src/models.py`, `outputs/oof_preds/multiscale_se.npy`, `outputs/test_preds/multiscale_se.npy`.

**Copy-Paste Prompt for Member 4's AI Agent:**
```text
You are helping Member 4 (Model 3: CustomMultiScaleSE) on the project defined in PROJECT_PLAYBOOK.md.

Your goal is architectural diversity: capture BOTH fine local textures (packed houses in dense_residential, parked cars, boats) AND broader spatial context (winding rivers, shorelines, tank clusters, yards).

Your tasks:
1. Implement `build_multiscale_se(input_shape=(256, 256, 3), num_classes=11, dropout_rate=0.35)` from scratch in `src/models.py` and register `"multiscale_se"` in `MODEL_REGISTRY`:
   - Use ONLY `tf.keras.layers` (NO `tf.keras.applications.*`).
   - Implement a custom **Squeeze-and-Excitation (SE)** block:
     `GlobalAveragePooling2D` -> `Dense(channels // r, activation="relu")` -> `Dense(channels, activation="sigmoid")` -> `Reshape((1, 1, channels))` -> `Multiply([x, scale])`.
   - Implement a custom **Multi-Scale Block** with parallel branches concatenated along channels:
     - Branch 1: `1x1 Conv2D` -> `BN` -> `ReLU`
     - Branch 2: `1x1 Conv2D` -> `3x3 Conv2D` -> `BN` -> `ReLU`
     - Branch 3: `1x1 Conv2D` -> dilated `3x3 Conv2D (dilation_rate=2)` (captures 5×5 context cheaply) -> `BN` -> `ReLU`
     - Optional Branch 4: `MaxPool2D(3x3, strides=1, padding="same")` -> `1x1 Conv2D` -> `BN` -> `ReLU`
     - Concatenate -> `1x1` projection (if needed) -> SE block -> residual skip connection (`Add`) -> `ReLU`.
   - Stack a clean stem + 4 stages downsampling `256 -> 128 -> 64 -> 32 -> 16 -> 8` -> `GlobalAveragePooling2D` -> `Dropout(dropout_rate)` -> `Dense(num_classes, activation="softmax", dtype="float32")`.
   - Keep params balanced (roughly 5M–15M) so it trains quickly on Kaggle T4/P100 without severe overfitting on 11,476 images.

2. Verify locally on CPU:
   - Print `model.summary()` and total param count.
   - Verify dummy input `(2, 256, 256, 3)` outputs `(2, 11)` float32 probabilities summing to `~1.0` with no NaNs.

3. Provide recommended Kaggle GPU hyperparameters and exact `src/train.py` command to train all 5 folds and verify `outputs/oof_preds/multiscale_se.npy` `(11476, 11)` and `outputs/test_preds/multiscale_se.npy` `(1100, 11)`.
```

---

### Member 5 — Model 4: `CustomConvNeXt` or `CustomHybridViT`

- **Owns:** `build_convnext` (or `build_hybrid_vit`) in `src/models.py`, `outputs/oof_preds/<name>.npy`, `outputs/test_preds/<name>.npy`.

**Copy-Paste Prompt for Member 5's AI Agent:**
```text
You are helping Member 5 (Model 4: Modern Non-Standard-CNN Architecture) on the project defined in PROJECT_PLAYBOOK.md.

Your goal is maximum ensemble diversity against VGG, ResNet, and MultiScaleSE. Pick ONE primary architecture below (or implement both if time permits — `"convnext"` tends to converge fastest from scratch on 11.5k images, while `"hybrid_vit"` gives strong global self-attention diversity):

- **Option A (`"convnext"` — `build_convnext`):**
  - Patchify stem: `Conv2D(dim, 4x4, strides=4)` -> `LayerNormalization`.
  - 4 stages of ConvNeXt blocks: `DepthwiseConv2D(7x7, padding="same")` -> `LayerNormalization` -> `Dense(4 * dim)` -> `GELU` -> `Dense(dim)` -> optional LayerScale (`gamma` initialized small, e.g. `1e-6`) -> DropPath -> residual `Add`.
  - Downsample layers between stages: `LayerNormalization` -> `Conv2D(next_dim, 2x2, strides=2)`.
  - Head: `GlobalAveragePooling2D` -> `LayerNormalization` -> `Dropout(dropout_rate)` -> `Dense(num_classes, activation="softmax", dtype="float32")`.
  - Size appropriately for 11,476 images (e.g. dims `[64, 128, 256, 512]`, depths `[2, 2, 4, 2]`).

- **Option B (`"hybrid_vit"` — `build_hybrid_vit`):**
  - 3–4 stage CNN stem reducing `256x256` to `16x16` feature map (`256` spatial tokens) with rich local features.
  - Flatten spatial dims to `(batch, 256, embed_dim)` + learnable positional embedding (`tf.keras.layers.Layer` subclass so it serializes cleanly!).
  - 3–4 Transformer Encoder blocks: `LayerNorm` -> `MultiHeadAttention` -> residual `Add` -> `LayerNorm` -> MLP (`Dense -> GELU -> Dropout -> Dense -> Dropout`) -> residual `Add`.
  - Head: `GlobalAveragePooling1D` -> `LayerNorm` -> `Dropout(dropout_rate)` -> `Dense(num_classes, activation="softmax", dtype="float32")`.

Strict rules:
- Use ONLY `tf.keras.layers` (NO `tf.keras.applications.*`, NO `timm`, NO pretrained weights).
- Register your builder in `MODEL_REGISTRY` in `src/models.py`.
- Verify locally on CPU: print `model.summary()`, param count, and check dummy `(2, 256, 256, 3)` -> `(2, 11)` float32 probabilities summing to `~1.0` with no NaNs.
- Include recommended Kaggle training hyperparameters (note: ConvNeXt/ViT benefit strongly from linear LR warmup, `AdamW` weight decay `1e-2` to `5e-2`, and Mixup/CutMix!) and the exact `src/train.py` command for 5 folds.
```

---

### Member 6 — Error Analysis, TTA, Ensembling & Final Submission Lead

- **Owns:** `src/analysis.py`, `src/ensemble.py`, `outputs/plots/`, and the **verified final `outputs/submission.csv`**.

**Copy-Paste Prompt for Member 6's AI Agent:**
```text
You are helping Member 6 (Error Analysis, Dihedral TTA, Ensembling & Final Submission Lead) on the project defined in PROJECT_PLAYBOOK.md.

Build two clean scripts that work both immediately on synthetic dummy `.npy` arrays (for testing) and later on all real model outputs:

1. `src/analysis.py` (Milestone 3 — Error Analysis):
   - Load `outputs/folds.csv` (`dtype={"image_id": str}`) and all available `outputs/oof_preds/<model>.npy` arrays (CLI arg `--models vgg resnet multiscale_se convnext`).
   - Validate every `.npy` file against Section 4B of PROJECT_PLAYBOOK.md (shape `(11476, 11)`, float32, no NaN/Inf, rows sum to `~1.0`).
   - Print per-model overall OOF accuracy, per-fold accuracy mean ± std, and per-class accuracy / precision / recall / F1.
   - Print pairwise prediction disagreement / correlation matrix across models (so we verify ensemble diversity).
   - Plot and save **OOF Confusion Matrices** (raw counts & row-normalized) for the best single model and the simple equal-weight average to `outputs/plots/`.
   - Print the top-10 most confused `(true_class -> predicted_class)` pairs (expected trouble spots: `dense`/`medium`/`sparse_residential` and `river`/`harbor`/`beach`) and optionally dump the worst-error `image_id`s to CSV for visual inspection.

2. `src/ensemble.py` (Milestone 4 — TTA, Blending & Submission):
   - **Dihedral TTA runner (optional mode `--run-tta`):** Using saved fold weights in `outputs/weights/<model>_fold<k>.weights.h5` and `apply_dihedral_tta_view` from `src/dataset.py`, compute **4× or 8× dihedral TTA** (original, flips, 90°/180°/270° rotations) and save `<model>_tta.npy` for both OOF and test.
   - **Ensemble weight optimization:** Compare:
     1. Equal-weight probability average
     2. Optimized weighted probability average (`scipy.optimize.minimize` on log-loss/negative accuracy with non-negative simplex weights summing to 1, evaluated carefully with nested CV or Dirichlet/grid search to avoid overfitting weights to OOF!)
     3. Geometric mean (log-probability average) / rank or temperature-scaled blend
     Print the exact OOF accuracy of EVERY strategy vs. the best single model. Only keep strategies that genuinely improve CV.
   - **Final Submission Generation & Strict Verification (`outputs/submission.csv`):**
     - Map `argmax` indices `0..10` back to the exact alphabetical lowercase class names from Section 2 of PROJECT_PLAYBOOK.md.
     - Assert:
       1. Exactly `1,100` rows (`1,101` lines including header `image_id,label`).
       2. `sub["image_id"].tolist() == test_df["image_id"].tolist()` (exact string match & order).
       3. Zero NaN, null, or empty values.
       4. Every predicted label is inside the valid 11-class set.
     - Print predicted test class distribution so the team can sanity-check against the balanced train distribution (~90–110 images per class expected if test is balanced).

Constraints:
- Never touch `outputs/folds.csv`.
- Include a `--self-test` mode that tests both scripts end-to-end on synthetic dummy arrays so everything is proven before real 5-fold runs finish.
```

---

## 7. Quick Checklist Before Submitting Final `submission.csv`

- [ ] At least **4 genuinely different architectures** trained completely from scratch (no `tf.keras.applications.*`, `torchvision`, `timm`).
- [ ] Every model used the exact same locked `outputs/folds.csv` (`StratifiedKFold(5, shuffle=True, random_state=42)`).
- [ ] All `oof_preds/<name>.npy` (`(11476, 11)`) and `test_preds/<name>.npy` (`(1100, 11)`) pass shape, dtype, range, and NaN checks.
- [ ] Error analysis run on all models; top confusion pairs reviewed.
- [ ] Dihedral TTA (4×/8×) tested and verified to improve OOF CV.
- [ ] Ensemble OOF CV beats every single model (report final CV score in the team summary/report).
- [ ] `outputs/submission.csv` passes all 4 assertions (`1,101` lines, exact `test.csv` ID order, zero nulls, valid 11 lowercase labels).
