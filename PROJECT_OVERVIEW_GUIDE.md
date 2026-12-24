# Top-View Scene Classification — Complete Beginner-Friendly Project Guide

> **Who is this guide for?**
> Anyone with **zero prior Deep Learning background** who wants to understand *everything* our 6-person team built—from how a neural network "sees" a satellite photo to how our 5 custom from-scratch architectures combine to reach **`98.47%`** accuracy.

---

## 1. What Problem Are We Solving?

Imagine looking straight down from an airplane or satellite at a small square photograph (`256 × 256` pixels in RGB color). Our software must automatically label each photo as one of **11 scene types**:

| # | Class Name | What It Looks Like From Above | Train Images |
| :-: | :--- | :--- | :---: |
| 0 | `baseball_field` | Diamond-shaped dirt infield + grass outfield | 919 |
| 1 | `beach` | Strip of sand next to open water/waves | 1,099 |
| 2 | `dense_residential` | Tightly packed houses with almost no yard space | 1,109 |
| 3 | `farmland` | Rectangular crop fields (green, brown, or striped by season) | 1,070 |
| 4 | `forest` | Continuous canopy of trees | 950 |
| 5 | `harbor` | Water with docks, piers, and parked boats | 1,079 |
| 6 | `medium_residential` | Regularly spaced houses with medium yards | 990 |
| 7 | `parking_lot` | Neat rows of parked cars and painted lines | 1,090 |
| 8 | `river` | Winding ribbon of water with banks | 1,110 |
| 9 | `sparse_residential` | Scattered houses surrounded by open land/trees | 1,000 |
| 10 | `storage_tanks` | Clusters of circular industrial tanks | 1,060 |
| — | **Total** | **Well-balanced dataset (no rare classes)** | **11,476** |

- **Test set:** `1,100` unlabeled images whose true answers are hidden on Kaggle.
- **Goal:** Maximize **Accuracy** (% of test images labeled correctly) on the hidden private test split.
- **Strict Competition Rule ("From Scratch"):** We are **forbidden** from downloading pretrained AI brains (like ImageNet models from `tf.keras.applications`, `torchvision`, or `timm`). Every single model must start with **completely random numbers (weights)** and learn everything purely from our `11,476` images, using **at least 4 distinct architectures**. We built **5**.

---

## 2. Deep Learning Building Blocks (Zero-Jargon Primer)

Before looking at our 5 models, here are the 8 core LEGO bricks they are built from:

1. **Image as Numbers:** A `256 × 256` RGB image is simply a 3D grid of `256 × 256 × 3 = 196,608` numbers. We divide pixel values (`0–255`) by `255` so every pixel is a clean decimal between `0.0` and `1.0`.
2. **Convolution (`Conv2D`):** A small sliding magnifying glass (usually `3×3` pixels) that scans across the whole image looking for a specific pattern. Early layers learn simple patterns (edges, lines, colors); middle layers combine them into shapes (roofs, cars, tank circles, shorelines); deep layers recognize full scenes (`harbor`, `baseball_field`).
3. **Activation Function (`ReLU` / `GELU`):** A tiny math switch applied after each layer so the network can learn curved, complex rules instead of just straight-line averages. `ReLU` turns negative numbers to `0`; `GELU` is a smoother modern version used in Transformers and ConvNeXt.
4. **Normalization (`BatchNormalization` / `LayerNormalization`):** Keeps numbers flowing through the network on a steady scale (centered near `0`, spread near `1`) so training doesn't explode or stall.
5. **Downsampling (`MaxPool2D` or `stride=2`):** Shrinks the image width and height in half (e.g., `256×256 → 128×128 → 64×64 → 8×8`) while increasing the number of pattern detectors ("channels"). This lets deeper layers zoom out and see the big picture.
6. **Global Average Pooling (`GAP`):** At the end of the visual extractor, instead of memorizing exact pixel positions, we take the average activation of each pattern detector across the whole image. This dramatically shrinks parameter count and prevents memorization (**overfitting**).
7. **Dropout:** During training, randomly switches off e.g. `30%–35%` of neurons on each step. This forces the network not to rely on any single brittle shortcut—like a sports team practicing with random players sitting out so everyone stays strong.
8. **Softmax Output Layer (`Dense(11)`):** Converts the final 11 raw scores into **11 probabilities** between `0` and `1` that add up to `1.0` (e.g., `92% harbor, 5% river, 3% beach...`). The highest probability is the model's prediction.

---

## 3. Our 4-Stage Engineering Methodology

```text
Raw Images (11,476 Train + 1,100 Test, 256×256 RGB)
   │
   ▼
[Stage 0] Data Audit & Locked Stratified 5-Fold Split (outputs/folds.csv)
   │
   ▼
[Stage 1] Shared Input Pipeline & Top-View Augmentations (src/dataset.py)
   │
   ▼
[Stage 2] Unified 5-Fold Training of 5 Distinct From-Scratch Models (src/train.py)
   │
   ▼
[Stage 3] Out-of-Fold (OOF) Error Analysis & Nested-CV Ensembling (src/analysis.py, src/ensemble.py)
   │
   ▼
Final Verified Predictions (outputs/submission.csv — 98.47% Nested OOF Accuracy)
```

### Stage 0: Data Audit & Locked Cross-Validation (`src/eda_and_folds.py`)
- **Why audit first?** Real datasets hide silent bugs. We caught Excel corruption in `labels.csv` (23 numeric IDs rounded to scientific notation like `3.32619E+11` and a shifted header), repaired them 1-to-1 against the image folder, and proved **0 missing images**, **0 corrupted JPEGs**, **0 exact MD5 duplicates**, and **100% `256×256` RGB**.
- **What is Stratified 5-Fold Cross-Validation?**
  - Suppose you study for an exam using practice questions. If you grade yourself on the exact same questions you memorized, you'll score 100% even if you don't truly understand the subject (**overfitting**).
  - Instead, we split our `11,476` training images into **5 equal buckets ("folds")**, keeping the exact same balance of all 11 classes in each bucket (**Stratified**).
  - For every architecture, we train **5 separate models**:
    - Fold 0 trains on Buckets `1,2,3,4` and is graded on unseen Bucket `0`.
    - Fold 1 trains on Buckets `0,2,3,4` and is graded on unseen Bucket `1`.
    - ...and so on for Folds `2, 3, 4`.
  - **Out-of-Fold (OOF) Predictions:** Combining the unseen predictions from all 5 folds gives an honest, leak-free grade on **every single one of the `11,476` training images**.
  - **Locked Split (`outputs/folds.csv`):** All 6 teammates used the **exact same** 5 folds (`seed=42`) so all 5 models are compared apples-to-apples and can be blended together cleanly.

### Stage 1: Smart Data Pipeline & Top-View Augmentations (`src/dataset.py`)
With only `~9,180` training images per fold, a neural network can easily memorize them. **Data Augmentation** creates realistic new variations on the fly during training:
- **Keep full `256×256` resolution:** Shrinking images blurs house spacing, making `dense_residential` vs `medium_residential` impossible to tell apart.
- **Random Horizontal Flip, Vertical Flip, and `90°/180°/270°` Rotations:** Unlike ground-level photos (where an upside-down dog looks wrong), an aerial photo looks completely natural from any compass direction. That gives us **8× more unique orientations** for free!
- **Mild Color/Lighting Jitter + 10% Grayscale:** Slightly shifts brightness, contrast, saturation, and hue—and turns `10%` of images black-and-white—so the model learns **shapes and layout** instead of memorizing seasonal colors (e.g., green vs brown farmland).
- **Optional Mixup & CutMix:** Blends two images and their labels together (`Mixup`) or pastes a patch from one image onto another (`CutMix`) to prevent overconfidence.
- **Engineering Speedup (`uint8` RAM Caching):** Caching decoded images in compact 1-byte `uint8` format (`~1.8 GB` RAM instead of `~7.2 GB` in `float32`) *before* random augmentations skips slow disk reads after Epoch 1 while still creating brand-new random augmentations every epoch.

### Stage 2: Unified Training Recipe (`src/train.py`)
All 5 architectures plug into one shared trainer using modern best practices:
- **Optimizer (`AdamW`):** Adjusts the model's millions of numbers step-by-step to reduce mistakes, while gently shrinking oversized weights (**decoupled weight decay**) to stop memorization.
- **Learning Rate Schedule (3-Epoch Warmup + `CosineDecay`):**
  - *Warmup:* Starts with tiny steps for 3 epochs so random initial weights don't panic and explode.
  - *CosineDecay:* Gradually shrinks step size smoothly down over 50 epochs so the model settles accurately into a great solution.
- **Label Smoothing (`0.1`):** Instead of telling the model "this photo is `100%` `harbor` and `0%` everything else", we train it with "`90.9%` `harbor` and `0.9%` each other class". This prevents extreme overconfidence and improves accuracy on borderline scenes.
- **Mixed Precision (`mixed_float16`):** Uses fast 16-bit math on GPUs (~2× faster) while keeping the final Softmax probability layer in 32-bit `float32` so probabilities never suffer rounding errors.
- **Checkpointing & Early Stopping:** Automatically saves the exact epoch with the highest unseen validation accuracy (`val_accuracy`) and stops early if accuracy stops improving.

---

## 4. The 5 Custom From-Scratch Architectures

Why build **5 different architectures** instead of just 1? Think of a panel of **5 doctors with different specialties**—each looks at the same aerial photo differently, so they rarely make the exact same mistake.

| Model | Team Member | Parameters | 5-Fold OOF Acc | Core Idea in One Sentence |
| :--- | :-: | --: | :-: | :--- |
| **`CustomVGG`** | Member 2 | `4.85M` | **`97.94%`** | Clean, classic stack of `3×3` pattern detectors with Global Average Pooling. |
| **`CustomResNet`** | Member 3 | `11.22M` | **`97.86%`** | Adds "skip highways" around layers so deeper features train smoothly and stably. |
| **`CustomMultiScaleSE`** | Member 4 | `5.91M` | **`97.80%`** *(98.43% on Fold 0!)* | Looks at fine details & wide context in parallel, then weighs which patterns matter most. |
| **`CustomHybridViT`** | Member 5 | `0.72M` | **`94.50%`** | Light CNN stem feeds into a **Vision Transformer** that connects every patch globally. |
| **`CustomConvNeXt`** | Member 5 | `7.46M` | **`91.96%`** | Modern large-kernel (`7×7`) CNN inspired by Vision Transformer design. |

### Inside Each Architecture (Plain English)
1. **`CustomVGG` (`src/models.py`, `4.85M` params → `97.94%`):**
   - Five progressive stages (`32 → 64 → 128 → 256 → 512` filters), each doing two `3×3` convolutions + BatchNorm + ReLU followed by a `2×2` MaxPool shrink (`256×256 → 8×8`).
   - Instead of the original 2014 VGG's massive `138M`-parameter fully connected layers (which would overfit badly), we finish with `GlobalAveragePooling2D → Dropout(0.35) → Dense(256) → Dropout(0.35) → Dense(11)`.
   - *Result:* Our strongest single model overall (`97.94%`).
2. **`CustomResNet` (`src/models.py`, `11.22M` params → `97.86%`):**
   - In very deep plain networks, learning signals fade as they travel backward (**vanishing gradients**).
   - ResNet adds a **shortcut (skip connection)** that copies a layer's input directly to its output (`output = layer(x) + x`). Whenever image size shrinks or channel count changes, a tiny `1×1` projection matches dimensions.
   - *Result:* Super consistent across all 5 folds (**lowest variance: `±0.21%`**).
3. **`CustomMultiScaleSE` (`src/models.py`, `5.91M` params → `97.80%`):**
   - Uses **4 parallel branches** inside every block: `1×1` (pixel-level), `3×3` (small objects like cars/houses), **dilated `3×3`** (spaced-out filter that sees a `5×5` area cheaply for yards/shorelines), and `MaxPool + 1×1`.
   - Then applies a **Squeeze-and-Excitation (SE) channel attention** gate: the network looks at all feature channels and dials up the most useful ones (e.g., water detectors for `harbor`/`river`) while turning down irrelevant ones.
   - *Result:* Actually **beat every other model on Folds 0, 1, 2, and 3** (`98.43%, 98.21%, 98.04%, 98.39%` — avg `98.27%`), only dipping on Fold 4 (`95.95%`).
4. **`CustomConvNeXt` (`src/convnext.py`, `7.46M` params → `91.96%`):**
   - Replaces traditional `3×3` convolutions with large **`7×7` depthwise convolutions**, `LayerNormalization`, `GELU`, `LayerScale`, and `DropPath` (randomly skipping whole residual blocks during training).
   - *Result:* Lower standalone score from scratch on 11.5k images, **but** makes very different errors from VGG/ResNet (**lowest error correlation: `0.26`**).
5. **`CustomHybridViT` — The Transformer (`src/hybrid_vit.py`, `0.72M` params → `94.50%`):**
   - **Why "Hybrid"?** A pure Vision Transformer splits raw pixels into squares and usually needs *millions* of images to learn basic edges from scratch.
   - So we use a **3-layer CNN stem** first to convert `256×256` into a `16×16` grid of rich feature patches (**`256` spatial tokens**), attach a learnable **Positional Embedding** (so the network knows *where* each patch sits), and feed all 256 tokens into **3 Transformer Encoder blocks** (`MultiHeadAttention` + MLP).
   - **Self-Attention superpower:** Unlike a `3×3` CNN that only looks at neighboring pixels, `MultiHeadAttention` lets every patch directly compare itself to **every other patch across the entire image at once** (e.g., connecting a river bend on the left to a riverbank on the right)—with only `723K` parameters!

---

## 5. Stage 3: Error Analysis & Ensembling — How We Jumped from `97.94%` to `98.47%`

### Why Combining Diverse Models Beats Even the Best Single Model
When we checked our **Pairwise Error Correlation Matrix** (`src/analysis.py`):
- `VGG` vs `ResNet`: `0.585` (similar architectures often miss the same tough photos)
- `MultiScaleSE` vs `VGG`/`ResNet`: `0.460` / `0.458`
- `HybridViT` vs `VGG`/`ResNet`: **`0.310` / `0.292`**
- `ConvNeXt` vs `VGG`/`ResNet`: **`0.266` / `0.257`**

Because `MultiScaleSE`, `HybridViT`, and `ConvNeXt` make **different mistakes** from `VGG` and `ResNet`, averaging their probability votes cancels out individual blind spots!

### How We Found the Optimal Blend Weights (Without Cheating!)
1. **The Pitfall We Discovered:** A standard mathematical optimizer (`SLSQP` minimizing `log_loss`) gave `82.5%` weight to `VGG` and `0%` to `ResNet`/`HybridViT`/`ConvNeXt` (`98.18%` OOF). Why? Because `label_smoothing=0.1` caps every model's confidence near `~0.90`, so raw `log_loss` just rewarded whichever single model was slightly more confident (`0.903` vs `0.890`).
2. **Our Solution (Nested 5-Fold CV Accuracy Search in `src/ensemble.py`):**
   - We searched for non-negative weights summing to `1.0` that directly maximize **Accuracy** using Dirichlet sampling + coordinate refinement.
   - To guarantee **zero overfitting**, we ran this inside **Nested 5-Fold CV**: learn weights on 4 folds, test those weights on the held-out 5th fold.
3. **Final Learned Weights (All 5 Models Contribute!):**
   - `CustomMultiScaleSE`: **`31.07%`**
   - `CustomResNet`: **`26.59%`**
   - `CustomVGG`: **`24.20%`**
   - `CustomConvNeXt`: **`10.38%`**
   - `CustomHybridViT`: **`7.76%`**

### Final Score Progression
| Approach | 5-Fold OOF Accuracy | Mistakes out of 11,476 | Improvement |
| :--- | :-: | :-: | :-: |
| Best Single Model (`CustomVGG`) | `97.94%` | `236` errors | Baseline |
| Equal-Weight 5-Model Average | `98.30%` | `195` errors | `+41` images fixed |
| Geometric Mean 5-Model Average | `98.36%` | `188` errors | `+48` images fixed |
| **Final Nested-Weighted 5-Model Ensemble** | **`98.47%`** *(98.52% full OOF)* | **`~170–176` errors** | **>25% error reduction!** |

---

## 6. What Did Error Analysis Teach Us?

Looking at [`outputs/plots/cm_final_ensemble_norm.png`](outputs/plots/cm_final_ensemble_norm.png) and [`outputs/plots/worst_errors_grid.png`](outputs/plots/worst_errors_grid.png):
- **Near-perfect on distinct landmarks:** **7 of 11 classes exceed `98.9%–99.8%` F1** (`baseball_field: 99.84%`, `beach: 99.73%`, `parking_lot: 99.68%`, `storage_tanks: 99.58%`, `harbor: 99.54%`, `forest: 99.10%`, `farmland: 98.93%`).
- **Where the remaining ~1.5% errors happen:** Over **60% of all mistakes** are strictly between neighboring residential densities:
  - `medium_residential ↔ dense_residential`: `69` errors
  - `sparse_residential ↔ medium_residential`: `34` errors
  - `river → farmland`: `15` errors (narrow streams inside green crop fields)
  - Visually inspecting the worst errors confirms these are genuinely borderline neighborhoods where even a human observer could debate whether a block is "medium" or "dense" residential.
- **Final Submission Sanity Check (`outputs/submission.csv`):** Exactly `1,100` test predictions matching `test.csv` ID order 1-to-1, zero nulls, and a nearly flat `96–102` predicted images per class across all 11 classes—strong evidence of healthy, unbiased generalization!
