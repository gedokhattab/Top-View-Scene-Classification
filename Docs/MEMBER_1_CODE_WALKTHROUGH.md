# Member 1 — Complete Line-by-Line Code Walkthrough (Viva Study Guide)

> **Purpose:** If an examiner asks you to **open your code in VS Code and explain any function or line**, this guide maps every block of your 4 files (`src/eda_and_folds.py`, `src/dataset.py`, `src/models.py` registry, and `src/train.py`) to exact line numbers, plain-English explanations, and *why* each design decision was made.

---

## Quick "Point to It in VS Code" Cheat Sheet

If the professor says *"Show me where in your code you..."*:

| Professor's Request | Exact File & Line Numbers |
| :--- | :--- |
| Prevent data leakage / create Stratified 5-Fold split | `src/eda_and_folds.py` **L68–L81** |
| Check for corrupted JPEGs & MD5 duplicates | `src/eda_and_folds.py` **L33–L66** |
| Keep image IDs from turning into scientific notation | `src/eda_and_folds.py` **L13–L15** & `src/dataset.py` **L69, L89** |
| Cache images in RAM *before* random augmentations | `src/dataset.py` **L219–L237** |
| Apply overhead flips, `rot90`, color jitter & 10% grayscale | `src/dataset.py` **L137–L170** |
| Implement Mixup in pure TensorFlow | `src/dataset.py` **L173–L196** |
| Implement 8× Dihedral TTA views | `src/dataset.py` **L118–L134** |
| Plug any teammate's model into the trainer (`MODEL_REGISTRY`) | `src/models.py` **L340–L368** |
| Keep final Softmax in `float32` during `mixed_float16` training | `src/models.py` **L50–L55** & `src/train.py` **L54–L72** |
| Configure `AdamW` + Warmup + `CosineDecay` + Label Smoothing | `src/train.py` **L101–L143** |
| Run the 5-fold training loop with `ModelCheckpoint` & `EarlyStopping` | `src/train.py` **L542–L665** |
| Merge partial/resumed folds into `(11476, 11)` OOF & `(1100, 11)` test `.npy` | `src/train.py` **L212–L285** |

---

## File 1: `src/eda_and_folds.py` (81 lines)
**Role:** Milestone 0 script — audits every image and CSV, then generates and locks `outputs/folds.csv` so all 6 teammates use the exact same 5-fold split.

### Block-by-Block Breakdown

#### 1. Paths & Safe CSV Loading (`L7–L20`)
- **`L8` (`TRAIN_DIR`):** Picks `./Data` if it exists, otherwise `./data`.
  - *Why:* Windows ignores folder capitalization (`Data` vs `data`), but Linux (Kaggle/Colab) is case-sensitive. This line makes the script work on both OSes without editing paths.
- **`L13–L15` (`dtype={"image_id": str}`):** Forces pandas to read `image_id` as text instead of guessing numbers.
  - *Why:* 23 training IDs are pure 12-digit numbers (e.g., `332618879058`). Without `dtype=str`, Excel/pandas can turn them into scientific notation (`3.32619E+11`) and break filename lookups (`3.32619E+11.jpg` doesn't exist).
- **`L17–L20`:** Prints row counts (`11,476` train, `1,100` test), null counts (`0`), and class distribution (`919` to `1,110` per class — proving the dataset is well-balanced).

#### 2. Full Image Integrity & Duplicate Audit (`L22–L66`)
- **`L23–L31`:** Checks that every single `image_id` in `labels.csv` and `test.csv` has a matching `.jpg` file on disk (`0` missing).
- **`L39–L45` (`with Image.open(path) as im: im.load()`):**
  - *Why `im.load()`?* Simply calling `Image.open()` only reads the JPEG header. Calling `im.load()` forces Python to **fully decode all pixels**, catching truncated or corrupted JPEGs early before a GPU run crashes at Epoch 20.
  - Confirmed 100% of train & test images are `(256, 256)` `'RGB'` with `0` corrupted files.
- **`L46–L51` (`hashlib.md5`):** Hashes the raw bytes of every training image and counts exact duplicates (`0` found).
  - *Why:* If duplicate images existed in both train and validation folds, validation accuracy would be artificially inflated (**data leakage**).

#### 3. Locking Class Indices & Stratified 5-Fold Split (`L68–L81`)
- **`L69–L72`:** Sorts the 11 class names alphabetically (`baseball_field = 0` ... `storage_tanks = 10`), asserts `len(CLASSES) == 11`, and maps each string label to `label_idx` (`0..10`).
- **`L74–L77` (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`):**
  - Assigns each image a `fold` number (`0, 1, 2, 3, or 4`).
  - *Why `Stratified`?* Guarantees every fold has the **exact same proportion** of all 11 classes.
  - *Why `random_state=42` + saving `outputs/folds.csv`?* Locks the exact split once so every teammate trains on identical folds and all 5 models' Out-of-Fold (OOF) predictions line up row-for-row.

---

## File 2: `src/dataset.py` (319 lines)
**Role:** The shared TensorFlow `tf.data` input pipeline used by all 5 models—handles file loading, fast RAM caching, top-view augmentations, Mixup, and Dihedral TTA.

### Block-by-Block Breakdown

#### 1. Locked Constants & Helpers (`L19–L92`)
- **`L20–L36` (`CLASSES`, `NUM_CLASSES = 11`, `DEFAULT_IMG_SIZE = (256, 256)`):** Hard-locks the alphabetical `0..10` class order across the codebase.
- **`L39–L62` (`resolve_train_dir`, `resolve_test_dir`):** Dynamically finds `Data/` or `data/` and `test/` or `Test/` inside whatever `--data-dir` the user passes (works locally, on Colab, or on Kaggle).
- **`L65–L92` (`load_folds_df`, `load_test_df`):** Reads CSVs with `dtype={"image_id": str}` and **verifies** (`L79–L80`) that `folds.csv`'s `label_idx` still matches `CLASSES`—catching silent class-order bugs immediately.

#### 2. Decoding & Scaling (`L95–L115`)
- **`L95–L110` (`_decode_image_uint8`):**
  - Reads the JPEG file, decodes 3 RGB channels (`tf.io.decode_jpeg(raw, channels=3)`), only resizes if an image isn't already `256×256` (so native `256×256` pixels stay 100% crisp with zero resizing blur!), and keeps pixels as **`uint8` (`0–255`, 1 byte/channel)**.
- **`L113–L115` (`_to_float32`):** Divides `uint8` pixels by `255.0` to produce `float32` tensors in `[0.0, 1.0]`.
  - *Why split `_decode_image_uint8` and `_to_float32`?* So we can call `.cache()` on compact `uint8` images (~1.8 GB RAM) and convert to `float32` (~4× larger) only on the fly per batch!

#### 3. Dihedral TTA Helper (`L118–L134`)
- **`apply_dihedral_tta_view(image, view_idx)` (`view_idx` in `0..7`):**
  - `view_idx 0..3`: `0°, 90°, 180°, 270°` rotations (`tf.image.rot90`).
  - `view_idx 4..7`: Horizontal flip (`tf.image.flip_left_right`) + `0°, 90°, 180°, 270°` rotations.
  - Together, these 8 transforms form the **Dihedral Group $D_4$** (all 8 exact symmetries of a square, including vertical flip).

#### 4. Top-View Training Augmentations (`L137–L170`)
- **`augment_top_view(image, color_jitter=True, grayscale_prob=0.10)`:**
  1. **Geometric (`L146–L149`):** Random horizontal flip, random vertical flip, and random `rot90` (`k ∈ {0,1,2,3}`). Valid because overhead satellite images have no "up" direction.
  2. **Color/Lighting Jitter (`L152–L157`):** Mild random brightness (`±0.10`), contrast (`0.85–1.15`), saturation (`0.85–1.15`), and hue (`±0.04`), clipped back to `[0.0, 1.0]`.
  3. **10% Random Grayscale (`L160–L166`):** With 10% chance, converts RGB to 1-channel grayscale and tiles it back to 3 identical channels (`tf.tile(..., [1, 1, 3])`) so the model input stays `(256, 256, 3)`.
     - *Why?* Stops models from cheating via seasonal colors (e.g., green vs brown `farmland`) and forces them to learn spatial structure.

#### 5. Pure-TensorFlow Batch Mixup (`L173–L196`)
- **`L173–L178` (`_sample_beta`):** Samples `λ ~ Beta(α, α)` using two Gamma draws (`g1 / (g1 + g2)`).
  - *Why?* Pure TensorFlow—works inside compiled `tf.data` graphs without needing extra libraries like `tensorflow_probability`.
- **`L181–L196` (`apply_mixup_batch`):** Shuffles the batch (`perm`), blends pixels `λ·x + (1−λ)·x[perm]`, and blends one-hot labels `λ·y + (1−λ)·y[perm]`. Used by Member 5's `ConvNeXt` and `HybridViT` via `--mixup`.

#### 6. Dataset Builders (`L199–L319`)
- **`L199–L251` (`build_train_dataset`):** Look at the exact order of operations—**every single line's order matters**:
  1. `from_tensor_slices((paths, label_indices))` → decodes `uint8` image + one-hot encodes label `(11,)` (`L219–L226`).
  2. `.cache()` (`L228–L229`) → **Placed BEFORE shuffle & augment** so JPEG disk decoding happens only once on Epoch 1, while every subsequent epoch still gets a brand-new shuffle and brand-new random augmentations!
  3. `.shuffle(buffer_size=len(paths), reshuffle_each_iteration=True)` (`L231`) → full-dataset shuffle every epoch.
  4. `_prep` (`L233–L242`) → casts `uint8 → float32 [0, 1]` and runs `augment_top_view`.
  5. `.batch(batch_size)` (`L243`) → groups images into batches.
  6. Optional `Mixup` (`L245–L249`) → runs at batch level when `--mixup` is enabled.
  7. `.prefetch(tf.data.AUTOTUNE)` (`L251`) → CPU prepares Batch `N+1` in the background while GPU trains on Batch `N` (prevents GPU idle time).
- **`L254–L287` (`build_val_dataset`) & `L290–L319` (`build_test_dataset`):**
  - **NO shuffling, NO random augmentation, `drop_remainder=False`!**
  - *Why?* Predictions MUST stay in the exact deterministic row order of `val_df` and `test.csv`, and must never drop the last partial batch (otherwise `len(test_preds)` wouldn't equal `1,100`!). Supports optional `tta_view` (`0..7`).

---

## File 3: `src/models.py` — The `MODEL_REGISTRY` Contract (`L1–L57`, `L340–L368`)
**Role:** Decouples the training loop (`src/train.py`) from the 5 model architectures so all teammates plug in with zero code duplication.

### Key Parts You Own
- **`L23–L28`:** Imports Member 5's modular model files (`convnext.py`, `hybrid_vit.py`) cleanly whether called as `python src/train.py` or `python -m src.train`.
- **`L30` (`ModelBuilder` type alias):** Defines the strict function contract every teammate must follow:
  ```python
  def build_<name>(input_shape=(256, 256, 3), num_classes=11, dropout_rate=0.3) -> tf.keras.Model
  ```
- **`L33–L56` (`_build_smoke_cnn`):** A tiny 5,595-parameter 2-conv CNN used strictly by `--smoke-test` so anyone can verify the full pipeline on CPU in 2 seconds before spending GPU hours.
  - Notice **`L50–L55`**: `Dense(num_classes, activation="softmax", dtype="float32")` — sets the pattern that every teammate followed for safe `mixed_float16` training.
- **`L340–L347` (`MODEL_REGISTRY`):** Simple dictionary mapping CLI strings (`"vgg"`, `"resnet"`, `"multiscale_se"`, `"convnext"`, `"hybrid_vit"`) to builder functions.
- **`L349–L368` (`get_model`):** Looks up the normalized lowercase key in `MODEL_REGISTRY` (raising a helpful `KeyError` listing registered models if mistyped) and returns the compiled-ready Keras model.
  - *Why is this good software architecture?* Adding a 6th model requires **zero changes** to `train.py` or `dataset.py`—just add 1 entry to `MODEL_REGISTRY` and run `--model <new_name>`!

---

## File 4: `src/train.py` (714 lines)
**Role:** The unified 5-fold training engine that ran all 5 models (`VGG`, `ResNet`, `MultiScaleSE`, `ConvNeXt`, `HybridViT`) and produced every `outputs/oof_preds/*.npy` and `outputs/test_preds/*.npy` file.

### Block-by-Block Breakdown

#### 1. Reproducibility & GPU Mixed Precision (`L46–L72`)
- **`L46–L51` (`set_global_seed`):** Seeds Python, NumPy, and TensorFlow RNGs (`seed + fold` per fold so each fold gets distinct augmentation streams while remaining reproducible).
- **`L54–L72` (`configure_precision`):**
  - Enables `set_memory_growth(gpu, True)` so TensorFlow doesn't hoard 100% of VRAM unnecessarily.
  - Activates `mixed_float16` ONLY when `--mixed-precision` is passed **and** a physical GPU is detected; safely falls back to `float32` on CPU (because CPUs emulate `float16` slowly).

#### 2. Optimizer, LR Schedule & Loss (`L75–L143`)
- **`L101–L143` (`build_optimizer_and_loss`):**
  - Computes `total_steps = steps_per_epoch * epochs` and `warmup_steps = steps_per_epoch * warmup_epochs`.
  - **Schedule:** Uses `CosineDecay` with linear warmup from `0.01 × lr` up to peak `lr`, then cosine-decays smoothly down to `min_lr_ratio × lr` (`0.01 × lr`).
    - *(Note: `L75–L98` `_WarmupCosine` and `L132–L138` `experimental.AdamW` were added by Member 2 strictly for backward compatibility with older native Windows TF 2.10 GPUs; on modern TF/Keras 3 it uses native `CosineDecay(warmup_steps=...)` and `AdamW`.)*
  - **Optimizer (`L132–L138`):** `AdamW(learning_rate=schedule, weight_decay=weight_decay)` — decoupled weight decay.
  - **Loss (`L139–L142`):** `CategoricalCrossentropy(from_logits=False, label_smoothing=label_smoothing)` (`0.1` default) because all models output `float32` Softmax probabilities (`from_logits=False`).

#### 3. Strict Probability Contract Validator (`L146–L165`)
- **`validate_probs_array(arr, expected_shape, name)`:** Runs before saving any `.npy` file and crashes immediately if:
  - Shape doesn't match `(N, 11)`
  - Dtype isn't `np.float32`
  - Any `NaN` or `Inf` exists
  - Any probability is outside `[0, 1]`
  - Any row doesn't sum to `~1.0` (within `1e-2`)
  - *Why:* Guarantees Member 6's `analysis.py` and `ensemble.py` never receive corrupted or misshaped arrays from any teammate!

#### 4. Dihedral TTA Helpers (`L168–L209`)
- **`predict_val_tta` & `predict_test_tta`:** Loops `v` over `4` or `8` views via `build_val_dataset(..., tta_view=v)` / `build_test_dataset(..., tta_view=v)`, accumulates probabilities in `float64` (prevents rounding drift), divides by `num_views`, and returns `float32`.

#### 5. Safe Partial-Run & 5-Fold Merging (`L212–L285`)
- **`merge_and_save_predictions`:**
  - After every completed fold `f`, per-fold validation predictions (`outputs/.fold_cache/<model>_fold<f>_oof.npy`) and test predictions (`outputs/.fold_cache/<model>_fold<f>_test.npy`) are saved atomically (`temp .partial.npy` → `os.replace`, `L666–L669`, so a sudden power loss/Kaggle timeout never corrupts a saved file!).
  - **`L235–L244` (How OOF is assembled in exact `folds.csv` row order):**
    ```python
    val_mask = (folds_df["fold"].to_numpy() == f)
    oof_array[val_mask] = val_preds
    ```
    Because `val_df = folds_df[folds_df["fold"] == f]` kept the exact order of rows where `fold == f`, assigning `oof_array[val_mask] = val_preds` drops every fold's predictions back into the **exact original row indices** of `folds.csv`!
  - **`L253` (How Test predictions are ensembled across folds):** `np.mean(np.stack(test_fold_arrays, axis=0), axis=0)` averages the 5 fold models' predicted probabilities for each of the `1,100` test images.
  - Prints per-fold validation accuracies, 5-fold `Mean ± Std`, and overall OOF accuracy.

#### 6. Fast End-to-End Verification (`L288–L412`)
- **`run_smoke_test` (`--smoke-test`):**
  - Runs 1 epoch (2 small batches of real images if present, or synthetic `[0, 1]` tensors if raw data isn't mounted locally) into a separate scratch folder `outputs/_smoke_test` so it **never overwrites real weights or predictions**.
  - Verifies data shapes, `[0, 1]` pixel bounds, forward pass, backward pass, `ModelCheckpoint`, `CSVLogger`, weight reloading, and `validate_probs_array` in seconds on CPU.

#### 7. CLI Arguments & Main 5-Fold Loop (`L415–L714`)
- **`L415–L507` (`parse_args`):** Exposes every knob via CLI (`--model`, `--data-dir`, `--folds-csv`, `--epochs`, `--warmup-epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--label-smoothing`, `--dropout`, `--patience`, `--folds`, `--mixed-precision`, `--mixup`, `--cutmix`, `--no-cache`, `--seed`, `--save-tta`, `--resume`, `--smoke-test`, plus Member 2's `--resume-epochs` and Member 5's `--verbose`/`--final-only`).
- **`L545–L714` (Per-fold training loop inside `main()`):**
  1. Checks `--resume` (`L557–L569`): skips any fold whose weights & cached predictions already exist.
  2. Calls `tf.keras.backend.clear_session()` (`L572`) between folds to **free GPU VRAM** so Fold 1 doesn't OOM from Fold 0's leftover graph!
  3. Splits `folds_df` into `train_df` (`fold != f`, 80%) and `val_df` (`fold == f`, 20%), builds `train_ds` & `val_ds`.
  4. Instantiates a **brand-new randomly initialized model** (`get_model(...)`, `L598`) so zero knowledge leaks from Fold `f-1` into Fold `f`!
  5. Compiles with `AdamW + Warmup + CosineDecay + Label-Smoothed CrossEntropy` and fits with 3 callbacks (`L619–L637`):
     - `ModelCheckpoint` (saves best `val_accuracy` weights only)
     - `EarlyStopping` (stops after `patience` epochs with no `val_accuracy` gain and restores best weights)
     - `CSVLogger` (records every epoch's `accuracy`, `loss`, `val_accuracy`, `val_loss` to `outputs/logs/<model>_fold<f>.csv`)
  6. Reloads exact best checkpoint weights (`L663–L664`), predicts `val_preds` & `test_preds`, validates both arrays, caches them atomically, runs optional TTA, and calls `merge_and_save_predictions`.

---

## 5 Rapid-Fire Code Questions Examiners Love to Ask Member 1

1. **Q: Why did you call `tf.keras.backend.clear_session()` at the start of every fold (`train.py` L572)?**
   **A:** To wipe the previous fold's computation graph and weights out of GPU VRAM—otherwise training 5 folds in one script leaks memory and can trigger CUDA Out-of-Memory errors by Fold 3 or 4.
2. **Q: Why is `shuffle=False` passed to `model.fit()` (`train.py` L658) when we *want* training shuffled?**
   **A:** Because our `tf.data.Dataset` already calls `.shuffle(buffer_size=len(paths), reshuffle_each_iteration=True)` in `dataset.py` (L273); Keras 3 ignores `fit(shuffle=True)` on `tf.data.Dataset` and emits a warning, so `shuffle=False` keeps logs clean while `tf.data` handles true full-dataset shuffling.
3. **Q: Why didn't you put `.cache()` *after* `augment_top_view` in `dataset.py`?**
   **A:** If `.cache()` came after augmentation, Epoch 1's random flips/rotations would get frozen in RAM and repeated identically for all 50 epochs—defeating data augmentation! Caching raw decoded `uint8` images *before* augmentation gives both fast RAM loading and fresh random augmentations every epoch.
4. **Q: Why do you instantiate a fresh `get_model()` inside the fold loop instead of reusing the same model object?**
   **A:** Reusing the model across folds would carry weights trained on Fold 0's training set (which contains Fold 1's validation images!) into Fold 1—causing massive **cross-fold data leakage**. Every fold must start from fresh random weights.
5. **Q: How do you guarantee `oof_preds/<model>.npy` rows align 1-to-1 with `outputs/folds.csv` across all 5 models?**
   **A:** Validation datasets never shuffle (`build_val_dataset`) and `merge_and_save_predictions` writes each fold's predictions back via `oof_array[folds_df["fold"] == f] = val_preds` (`train.py` L238–L243), then validates shape `(11476, 11)`, `float32`, finiteness, and row sums `~1.0`.
