# Executive Plan: Top-View Scene Classification (Kaggle)

## 1. Project Overview & Competition Rules
- **Goal:** Classify overhead/top-view JPEG images (`256×256` RGB) into **11 scene classes**, evaluated on **Accuracy**.
- **Strict Requirement:** Submit at least **4 models built from scratch** (all layers defined manually using `tf.keras.layers`—no `tf.keras.applications.*`, `torchvision.models.*`, or `timm` ready-made backbones).
- **Generalization Focus:** Final ranking is determined on a hidden private test split, so **Stratified 5-Fold Cross-Validation (CV)** and **Out-of-Fold (OOF) ensembling** take priority over chasing the public leaderboard.

---

## 2. Data Audit & Key Findings
- **Dataset Size:**
  - **Train:** `11,475` labeled images (`256×256` JPEG).
    > [!NOTE]
    > Your spreadsheet count showed `11,476` rows and `12` classes because the CSV header row (`label: 1`) was counted as a class. There are **11 true classes**, and the dataset is **well-balanced** (`919` to `1,110` images per class):
  - **Test:** `1,100` unlabeled images (`256×256` JPEG).

| Class | Count | Visual Challenge |
| :--- | :---: | :--- |
| `river` | 1,110 | Water + winding banks (shares water with `beach`, `harbor`) |
| `dense_residential` | 1,109 | Tightly packed houses (requires preserving `256×256` spatial detail) |
| `beach` | 1,099 | Sand + open water/waves |
| `parking_lot` | 1,090 | Rows of cars / painted lines |
| `harbor` | 1,079 | Water + docks, piers, boats |
| `farmland` | 1,070 | Cultivated parcels (varies heavily by season/color) |
| `storage_tanks` | 1,059 | Groups of round tanks |
| `sparse_residential` | 1,000 | Scattered houses + open land/trees |
| `medium_residential` | 990 | Regularly spaced houses + yards |
| `forest` | 950 | Continuous tree cover |
| `baseball_field` | 919 | Diamond-shaped infields |

---

## 3. Compute & Environment Strategy
> [!WARNING]
> **Local Hardware Constraint:** Your local PC has an **AMD built-in GPU with 512 MB VRAM**, and modern TensorFlow (`>=2.11`) does not support native GPU acceleration on Windows. `512 MB` VRAM is also too small for `256×256` CNN training batches, and training 4 models × 5 folds on CPU would take many hours/days.

- **Recommended Workflow:**
  - **Training & Inference:** Run on **Kaggle Notebooks** (free **NVIDIA T4 / P100 GPU with 16 GB VRAM**, up to 30 hrs/week, with the competition dataset already mounted—no uploading needed). Enable `mixed_float16` precision for ~2× speedup.
  - **Local PC:** Use for writing/organizing code, checking CSVs, and running 1-batch CPU smoke tests if desired (install via `pip install tensorflow` if you want local testing).

---

## 4. All-in-One Unified Project Structure
One shared pipeline where every model uses the exact same folds, `tf.data` loader, training loop, and OOF/test probability outputs:

```text
top-view-classification/
├── data/                   # Train images (11,475 .jpg)
├── test/                   # Test images (1,100 .jpg)
├── labels.csv
├── test.csv
├── sample_submission.csv
├── src/
│   ├── eda_and_folds.py    # Milestone 0: Data audit + Stratified 5-Fold CSV
│   ├── dataset.py          # Milestone 1: Shared tf.data pipeline + top-view augmentations
│   ├── models.py           # Milestone 1-2: 4+ custom from-scratch tf.keras models
│   ├── train.py            # Milestone 1-2: Unified training + OOF & test .npy saving
│   └── ensemble.py         # Milestone 4: Dihedral TTA + OOF blend + submission.csv
└── outputs/
    ├── folds.csv
    ├── weights/
    ├── oof_preds/          # (11475, 11) probability arrays per model
    ├── test_preds/         # (1100, 11) probability arrays per model
    └── submission.csv
```

---

## 5. Phased Execution Roadmap

### Milestone 0: Environment & Data Lock
1. Set up a Kaggle Notebook (GPU T4/P100 enabled) and verify `tf.config.list_physical_devices('GPU')`.
2. Run `eda_and_folds.py`:
   - Confirm all `11,475` train images and `1,100` test images open cleanly as RGB `256×256`.
   - Check for exact/near-duplicate images.
   - Generate and freeze `outputs/folds.csv` using **Stratified 5-Fold** (`seed=42`).
- **Exit Criterion:** `folds.csv` locked; GPU confirmed.

### Milestone 1: Shared `tf.data` Pipeline & Baseline (`Model 1`)
1. Build `dataset.py`:
   - **Native resolution:** Keep `256×256` (avoid shrinking to `64×64`/`128×128` so residential house spacing stays sharp).
   - **Top-View Geometric Augmentations:** Random horizontal/vertical flips + random `90°` rotations (`tf.image.rot90`) — valid because overhead scenes are rotation-invariant.
   - **Lighting/Season Augmentations:** Mild random brightness, contrast, saturation, hue jitter, plus low-probability grayscale (`~10%`) so models learn structure over seasonal color.
   - **Performance:** `.cache()` (11.5k `256×256` images fit comfortably in Kaggle RAM) + `.prefetch(tf.data.AUTOTUNE)`.
2. Build **Model 1: `CustomVGG`**
   - 5 blocks of `[Conv2D -> BatchNorm -> ReLU -> MaxPool2D]` → `GlobalAveragePooling2D` → `Dropout` → `Dense(11)`.
3. Train Fold 0 first as a sanity check, then all 5 folds. Generate your first valid `submission.csv`.
- **Exit Criterion:** Baseline 5-fold CV accuracy recorded; valid `submission.csv` verified.

### Milestone 2: Build & Train 3 More Diverse Custom Models
Implement 3 genuinely distinct architectures in `models.py`, all plugging into `train.py`:

2. **Model 2: `CustomResNet`**
   - Manually built residual blocks (`Conv2D -> BatchNorm -> ReLU -> Conv2D -> BatchNorm + Add([x, shortcut])`) with `1×1` projection shortcuts when dimensions/channels change.
   - *Why:* Allows deeper feature extraction without vanishing gradients.

3. **Model 3: `CustomMultiScaleSE`**
   - Parallel multi-scale conv branches (`1×1`, `3×3`, dilated `3×3` / `5×5` concatenated) + custom **Squeeze-and-Excitation (SE)** channel attention (`GlobalAveragePooling2D -> Dense -> ReLU -> Dense -> Sigmoid -> Multiply`).
   - *Why:* Captures both fine local detail (packed houses, boats) and broader context (shorelines, yards).

4. **Model 4: `CustomConvNeXt` or `CustomHybridViT`**
   - *Option A (`CustomConvNeXt`):* `DepthwiseConv2D(7×7)` → `LayerNormalization` → `1×1` expand → `GELU` → `1×1` project + residual skip.
   - *Option B (`CustomHybridViT`):* 3-stage CNN stem → reshape to spatial tokens + learnable positional embedding → 2–3 `MultiHeadAttention` + MLP Transformer blocks.
   - *Why:* Different inductive bias (large spatial receptive field / global self-attention) that pairs strongly with CNNs in an ensemble.

- **Shared Training Recipe:** `AdamW` + `CosineDecay` LR schedule + `CategoricalCrossentropy(label_smoothing=0.1)` + `ModelCheckpoint` (best val accuracy) + `EarlyStopping`.
- **Exit Criterion:** All 4 models trained across 5 folds with OOF and test `.npy` probability arrays saved.

### Milestone 3: Error Analysis & Targeted Iteration
1. Plot the **OOF Confusion Matrix** for your best single model and the 4-model average.
2. Inspect top misclassifications (expected: `dense` vs `medium` vs `sparse_residential`, and `river` vs `harbor` vs `beach`).
3. Apply targeted improvements if needed (e.g., **Mixup / CutMix** to curb overfitting, tuning color jitter, or adjusting dropout/regularization).
- **Exit Criterion:** Measurable CV accuracy improvement over Milestone 2.

### Milestone 4: Dihedral TTA, Ensembling & Final Submission
1. **Test-Time Augmentation (TTA):** Average predicted probabilities across 4× or 8× dihedral views (original, flips, `90°/180°/270°` rotations) for each model.
2. **OOF Ensemble Optimization:** Optimize blend weights across the 4 models' OOF probability matrices using `scipy.optimize.minimize` (or grid search) to maximize 5-fold CV accuracy.
3. **Final Submission Verification:**
   - Exact row count (`1,100` predictions + 1 header = `1,101` lines).
   - `image_id` order matches `test.csv`.
   - Zero `NaN`/null values; all predicted labels strictly match the 11 lowercase class names.
- **Exit Criterion:** Final ensembled `submission.csv` uploaded to Kaggle.
