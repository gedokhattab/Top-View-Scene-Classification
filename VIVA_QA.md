# Top-View Scene Classification — 30 Viva & Discussion Q&As

> Study guide tailored specifically to our 6-person project's actual codebase, architectures, training pipeline, and verified 5-fold CV results (**`98.47%`** nested OOF accuracy across **5 from-scratch models**).

---

## Section 1: Problem Framing, Data Audit & Cross-Validation

### Q1. What is the problem statement, dataset size, and strict competition constraint?
**A:** We classify `256×256` RGB overhead/top-view JPEG images into **11 scene classes** (`11,476` train images, `1,100` test images), evaluated on **Accuracy** (with final ranking on a hidden private test split). The strict rule is that **at least 4 models must be built completely from scratch** using manual `tf.keras.layers`—no pretrained weights or ready-made backbones (`tf.keras.applications`, `timm`, `torchvision`). We built and trained **5 genuinely distinct architectures** from scratch.

### Q2. Why is Accuracy an appropriate metric here—didn't you need F1-score for class imbalance?
**A:** Our Milestone 0 audit (`src/eda_and_folds.py`) confirmed the dataset is **well-balanced**: every class has between `919` (`baseball_field`, 8.0%) and `1,110` (`river`, 9.7%) training images. Because there is no severe class imbalance, **Accuracy** is a fair metric—though we still computed per-class Precision, Recall, and F1 in `src/analysis.py` to diagnose weaker classes like `medium_residential` (`94.58%` F1).

### Q3. What real-world data issues did you catch during Milestone 0 EDA?
**A:** Three concrete issues:
1. `labels.csv` had been corrupted by Excel (the `image_id,label` header was sorted down to row 6226, extra summary columns were appended, and **23 all-numeric 12-digit IDs** were rounded to scientific notation like `3.32619E+11`). We matched those 23 uniquely against unmatched `.jpg` files in `Data/` and enforced `dtype={"image_id": str}` across all scripts.
2. Verified all `11,476` train and `1,100` test images decode cleanly with **0 missing**, **0 corrupted**, **0 nulls**, **100% `(256, 256)` RGB**, and **0 exact MD5 duplicates**.
3. Handled Windows vs Linux case-sensitivity (`Data/` vs `data/`) dynamically in `src/dataset.py`.

### Q4. Why did you lock a single `outputs/folds.csv` with Stratified 5-Fold CV (`seed=42`) instead of a simple 80/20 train-val split?
**A:** Two reasons:
1. **Fairness & lower variance:** A single 20% split can be lucky or unlucky; Stratified 5-Fold preserves exact class proportions in every fold and evaluates every single one of the `11,476` images out-of-fold.
2. **Ensembling alignment:** Because all 5 models used the exact same `outputs/folds.csv`, their OOF probability matrices `(11476, 11)` align row-for-row, enabling exact diversity measurement and leakage-free ensemble weight optimization.

### Q5. Why did you check for exact MD5 duplicate images before splitting into folds?
**A:** If identical images existed across training and validation folds, a model would memorize them during training and artificially inflate validation accuracy (**data leakage**). Confirming `0` exact MD5 duplicates guaranteed clean fold separation.

---

## Section 2: Input Pipeline & Top-View Augmentations (`src/dataset.py`)

### Q6. Why did you keep the native `256×256` resolution instead of resizing down to `128×128` or `64×64` for faster training?
**A:** Overhead classification relies heavily on **fine spatial density and small objects**—for example, distinguishing `dense_residential` vs `medium_residential` vs `sparse_residential` depends on house spacing and yard size, and `parking_lot`/`harbor` depend on small cars/boats. Downscaling destroys those cues. Keeping `256×256` preserved detail and helped our CNNs reach `~98%` from scratch.

### Q7. Why are horizontal flips, vertical flips, and `90°` rotations (`tf.image.rot90`) valid here when vertical flips usually hurt natural-image datasets like ImageNet?
**A:** On ground-level photos (ImageNet), flipping a dog or car upside-down is unnatural. On **top-view / overhead satellite imagery**, there is no canonical "up" direction—a `baseball_field`, `river`, or `parking_lot` rotated by `90°/180°/270°` or mirrored is still 100% the same class. That gives us exact **8× Dihedral ($D_4$) symmetry** for free.

### Q8. Why did you include mild color jitter AND a 10% probability of converting images to grayscale?
**A:** Satellite/aerial photos vary heavily by season, sunlight, and sensor color balance (e.g., green spring `farmland` vs brown winter `farmland`). Mild brightness/contrast/saturation/hue jitter plus `10%` random 3-channel grayscale forces models to rely on **spatial geometry and texture** rather than memorizing colors.

### Q9. Why does `src/dataset.py` cache decoded `uint8` images *before* float32 scaling and random augmentations?
**A:** Two engineering benefits:
1. **4× less RAM:** Caching ~9,180 training images per fold as `uint8` `(256, 256, 3)` uses **~1.8 GB** instead of **~7.2 GB** in `float32`, fitting comfortably in cloud GPU RAM alongside TensorFlow.
2. **Fresh augmentations every epoch:** Placing `.cache()` *before* `.shuffle()` and `augment_top_view()` skips repeated disk reads and JPEG decoding after Epoch 1 while still generating brand-new random flips/rotations/jitter on every epoch.

### Q10. How do Mixup and CutMix work, and why did `HybridViT` use Mixup?
**A:**
- **Mixup** blends two random training images pixel-wise (`λ·x₁ + (1−λ)·x₂`) and blends their one-hot labels (`λ·y₁ + (1−λ)·y₂`) with `λ ~ Beta(α, α)`.
- **CutMix** pastes a random rectangular patch from `x₂` onto `x₁` and mixes labels proportionally to the exact patch area.
- **Why `HybridViT` used Mixup:** Transformer blocks have weaker local inductive bias than CNNs and overfit faster on 11.5k images; Mixup acts as strong regularization, producing smoother decision boundaries.

---

## Section 3: Training Recipe, Optimization & Regularization (`src/train.py`)

### Q11. Why did you use `AdamW` instead of standard `Adam`?
**A:** In standard `Adam` with L2 regularization, weight decay gets coupled with the adaptive per-parameter gradient scaling, weakening regularization on weights with large historical gradients. **`AdamW` decouples weight decay** directly from the gradient update (`w ← w − η·wd·w`), giving much better generalization—especially for ResNet, ConvNeXt, and Transformers.

### Q12. Why did you combine a 3-epoch linear warmup with `CosineDecay` instead of a constant learning rate?
**A:**
- **Linear warmup (first 3 epochs):** Early gradients from randomly initialized weights are noisy and large; ramping LR up from `0.01×lr → lr` prevents early divergence (critical for `ConvNeXt` and `HybridViT`).
- **CosineDecay:** Smoothly lowers the learning rate down to `0.01×lr` toward Epoch 50, allowing models to settle cleanly into wide, flat minima without the sharp drops of step decay.

### Q13. What does `label_smoothing=0.1` do mathematically, and why did we use it?
**A:** Instead of hard one-hot targets (`1.0` for the true class, `0.0` for the other 10), label smoothing softens targets to `(1 − ε) + ε/K ≈ 0.909` for the true class and `ε/K ≈ 0.009` for each other class. This prevents the network from pushing logits toward `±∞`, reduces overconfidence, and improves generalization on borderline classes (like `medium_residential` vs `dense_residential`).

### Q14. Why did we enable `mixed_float16` on GPUs, and why MUST the final `Dense(11)` output layer stay `dtype="float32"`?
**A:** `mixed_float16` runs convolutions and matrix multiplications in 16-bit floats (using NVIDIA Tensor Cores for ~2× speedup and lower VRAM). However, `softmax` and cross-entropy involve `exp()` and `log()`, which easily overflow/underflow in `float16`. Keeping the final `Dense(11, activation="softmax", dtype="float32")` layer in `float32` preserves full numerical stability.

### Q15. Why did you monitor `val_accuracy` with `ModelCheckpoint(save_best_only=True)` and `EarlyStopping(restore_best_weights=True)`?
**A:** Because our competition metric is **Accuracy**, checkpointing the exact epoch with highest `val_accuracy` ensures we evaluate and export predictions from each fold's best generalizing weights—not the final epoch if late-epoch overfitting occurred.

---

## Section 4: The 5 From-Scratch Architectures

### Q16. How does `CustomVGG` (`4.85M` params, `97.94%` OOF) differ from the original 2014 VGG-16, and why?
**A:** Original VGG-16 has `138M` parameters—mostly inside `Flatten → FC(4096) → FC(4096)`—and no BatchNorm, which would massively overfit on 11,476 images. Our `CustomVGG` uses **5 stages (`32→64→128→256→512`)** of `2× [Conv3×3 → BatchNorm → ReLU] + MaxPool2×2`, replacing `Flatten + 4096` with **`GlobalAveragePooling2D → Dropout(0.35) → Dense(256)-BN-ReLU → Dropout(0.35) → Dense(11)`**. That cuts parameters by ~28× while achieving our highest single-model OOF (`97.94%`).

### Q17. Why do we set `use_bias=False` on `Conv2D` layers immediately followed by `BatchNormalization`?
**A:** `BatchNormalization` subtracts the batch mean from the convolution output and adds its own learnable shift parameter `β`. Any bias term `b` in the preceding `Conv2D` is completely canceled out by mean subtraction, so `use_bias=False` removes redundant parameters and computation with zero loss in expressiveness.

### Q18. Explain `CustomResNet` (`11.22M` params, `97.86%` OOF): why do residual skip connections and `1×1` projection shortcuts matter?
**A:** Residual blocks learn a residual mapping $F(x) = H(x) - x$ and output $F(x) + x$. The identity shortcut creates a direct gradient highway during backpropagation, preventing vanishing/degrading gradients in deeper networks. When spatial size is halved (`stride=2`) or channel count doubles (`64→128→256→512`), a **`1×1` Conv + BN projection shortcut** matches tensor dimensions so `Add([x, shortcut])` is valid. Result: the **lowest fold-to-fold variance (`±0.21%`)** of all 5 models.

### Q19. Explain `CustomMultiScaleSE` (`5.91M` params, `97.80%` OOF, up to `98.43%` on Fold 0): what do dilated convolutions and Squeeze-and-Excitation (SE) add?
**A:**
- **Parallel multi-scale branches (`1×1`, `3×3`, dilated `3×3` with `dilation_rate=2`, `MaxPool + 1×1`):** A dilated `3×3` conv (`dilation=2`) achieves a **`5×5` receptive field** with only `3×3` parameters, allowing each block to see both fine local textures (houses/cars) and wider scene context (shorelines/yards) simultaneously.
- **Squeeze-and-Excitation (SE) block (`GAP → Dense(C/16, ReLU) → Dense(C, Sigmoid) → Multiply`):** Learns dynamic per-image channel attention weights, amplifying informative feature maps (e.g., water or tank-ring detectors) and suppressing irrelevant ones.
- **Note on Fold 4:** `MultiScaleSE` actually **beat every other model on Folds 0–3** (`98.43%, 98.21%, 98.04%, 98.39%` — avg `98.27%`), and only dipped on Fold 4 (`95.95%`), which is why our ensemble still gave it the **highest weight (`0.3107`)**.

### Q20. Explain `CustomConvNeXt` (`7.46M` params, `91.96%` OOF): what makes it different from ResNet?
**A:** ConvNeXt modernizes a CNN using Vision Transformer design principles:
1. A **`4×4` stride-4 patchify stem** instead of `3×3` + `MaxPool`.
2. **`7×7` `DepthwiseConv2D`** (large spatial receptive field at low FLOPs) instead of `3×3` standard convolutions.
3. **`LayerNormalization`** and **`GELU`** instead of `BatchNorm` and `ReLU`.
4. An **inverted bottleneck** (`Dense(4×dim) → GELU → Dense(dim)`) plus custom **`LayerScale`** (`γ` initialized at `1e-6` for stable deep training) and **`DropPath`** (stochastic depth).

### Q21. Where is the Transformer in this project, and why did you build a *Hybrid* ViT (`0.72M` params, `94.50%` OOF) instead of a Pure ViT?
**A:** The Transformer is **`CustomHybridViT`** (`src/hybrid_vit.py`):
- **CNN Stem:** 3 strided `Conv2D + BN + GELU` stages (`stride 4 → 2 → 2`) shrink `256×256×3` to `16×16×128`.
- **Tokenization + Position:** Reshapes `16×16×128` into **`256` spatial tokens** of dimension `128` and adds a learnable **`SpatialPositionEmbedding`**.
- **Transformer Encoder:** **3 stacked Encoder blocks**, each with `LayerNorm → 4-head MultiHeadAttention → Residual Add → LayerNorm → GELU MLP (128→512→128) → Residual Add`.
- **Why Hybrid instead of Pure ViT:** A pure ViT patches raw pixels with zero spatial inductive bias and typically requires millions of pretraining images (ImageNet-21k/JFT) to learn edges and locality. With only `11,476` images trained **from scratch**, a lightweight CNN stem supplies local inductive bias while the Transformer layers capture **global long-range context** across the entire scene—achieving `94.50%` with just `723K` parameters!

### Q22. Why did `CustomVGG`, `CustomResNet`, and `CustomMultiScaleSE` (`~97.8–97.9%`) beat `CustomConvNeXt` (`91.96%`) and `CustomHybridViT` (`94.50%`) solo?
**A:** **Inductive bias vs. dataset scale.** Classic CNNs hard-code locality and translation equivariance via stacked `3×3` convolutions, making them extremely data-efficient when trained from scratch on `~9,180` training images per fold for 50 epochs. `ConvNeXt` (`7×7` depthwise + `4×4` aggressive stem) and `ViT` (global self-attention) have weaker built-in spatial priors and typically shine with much larger datasets, longer schedules (200–300 epochs), or pretraining.

---

## Section 5: Ensembling, Diversity & Calibration (`src/analysis.py`, `src/ensemble.py`)

### Q23. What are Out-of-Fold (OOF) predictions, and how are test predictions computed per model?
**A:**
- **OOF predictions `(11476, 11)`:** Fold `k`'s model predicts probabilities ONLY on the ~2,295 validation images held out in Fold `k`. Concatenating all 5 folds gives one honest, unseen prediction for every training image.
- **Test predictions `(1100, 11)`:** Each of the 5 fold models predicts probabilities on all `1,100` test images, and we **average the 5 probability matrices** (already a 5-fold mini-ensemble per architecture!).

### Q24. Why did including `ConvNeXt` (`91.96%`) and `HybridViT` (`94.50%`) *improve* our ensemble when they are 3–6% weaker than `VGG`/`ResNet` solo?
**A:** Because of **error diversity**! Our pairwise error correlation matrix (`src/analysis.py`) shows:
- `VGG` vs `ResNet`: `0.585` (similar architectures often err on the same images)
- `MultiScaleSE` vs `VGG`/`ResNet`: `0.460` / `0.458`
- `HybridViT` vs `VGG`/`ResNet`: **`0.310` / `0.292`**
- `ConvNeXt` vs `VGG`/`ResNet`: **`0.266` / `0.257`**

When our top CNNs are split 50/50 on a borderline scene, a low-correlation vote from `HybridViT` (`0.078` weight) and `ConvNeXt` (`0.104` weight) breaks ties correctly—lifting accuracy above any CNN-only subset!

### Q25. Why did standard `SLSQP` log-loss weight optimization underperform (`98.18%`) compared to accuracy-optimized weights (`98.47%`)?
**A:** A classic **label-smoothing calibration effect**: all 5 models were trained with `label_smoothing=0.1`, which caps predicted max probabilities near `~0.90` (`vgg: 0.903`, `resnet: 0.890`, `hybrid_vit: 0.804`). When raw `log_loss` is evaluated against hard `0/1` ground-truth labels, it heavily penalizes lower-confidence models even on easy correct samples, causing `SLSQP` to collapse `82.5%` weight onto `vgg` and `0%` onto `resnet`, `convnext`, and `hybrid_vit`. Optimizing **Accuracy directly** on the simplex gave balanced non-zero weights to all 5 models (`0.311 / 0.266 / 0.242 / 0.104 / 0.078`) and beat `SLSQP` by `+0.29%`.

### Q26. If you optimize ensemble weights on OOF predictions, isn't that overfitting to OOF? How did you prevent that?
**A:** We used **Nested 5-Fold Cross-Validation** (`evaluate_nested_accuracy_oof` in `src/ensemble.py`):
- In each outer fold `k`, the simplex weights are fitted **only on the other 4 folds (80% of OOF)** using Dirichlet sampling + coordinate refinement, and then evaluated on the **held-out 5th fold (20%)**.
- That guarantees the reported **`98.466%`** OOF accuracy has **zero weight-selection leakage**, and the final test weights are the average of the 5 stable inner-fold weight vectors.

### Q27. What is the difference between arithmetic mean (`equal_mean`), geometric mean (`geometric_mean`), and weighted probability blending?
**A:**
- **Arithmetic mean** ($\sum w_i p_i$): Averages probabilities linearly; forgiving when one model is overly confident and wrong. Our nested weighted arithmetic mean scored **`98.466%`**.
- **Geometric mean** ($\propto \prod p_i^{w_i}$, equivalent to averaging log-probabilities): Strongly vetoes classes where any model assigns near-zero probability. Equal geometric mean (`98.362%`) beat equal arithmetic mean (`98.301%`), and weighted geometric mean achieved **`98.458%`**—confirming consistent ensemble gains across blending methods.

---

## Section 6: Error Analysis, Generalization & Future Work

### Q28. What are the hardest classes in your error analysis, and why?
**A:** In the final `98.47%` 5-model ensemble (`MEMBER_6_ENSEMBLE.md`), **7 of 11 classes exceed 98.9%–99.8% F1** (`baseball_field: 99.84%`, `beach: 99.73%`, `parking_lot: 99.68%`, `storage_tanks: 99.58%`, `harbor: 99.54%`).
Over **60% of all remaining errors** occur on **residential density boundaries**:
- `medium_residential ↔ dense_residential`: `69` errors (`35 + 34`)
- `sparse_residential ↔ medium_residential`: `34` errors (`23 + 11`)
- `river → farmland`: `15` errors (narrow streams cutting through green fields)

Residential density is an inherent continuous spectrum rather than sharp discrete categories, which we visualized directly in `outputs/plots/worst_errors_grid.png`.

### Q29. How do you know your final `outputs/submission.csv` is valid and likely to generalize to the hidden private test split?
**A:**
1. **Programmatic contract verification (`src/ensemble.py`):** Confirmed `1,101` lines (`image_id,label` + `1,100` predictions), exact 1-to-1 `image_id` order matching `test.csv`, `0` NaNs/nulls, and all labels strictly within the 11 valid lowercase class names.
2. **Balanced test distribution sanity check:** Predicted test counts span **`96` (`river`) to `102` (`farmland`, `sparse_residential`)** across all 11 classes—tightly centered around `100/class` with zero class collapse.
3. **Generalization discipline:** Every decision (architecture, hyperparameters, blend weights) was validated on **nested 5-fold OOF CV (`98.47%`)**, reducing error rate by **>25%** over our best single model (`236 → ~170` errors).

### Q30. If you had more time and GPU budget, what concrete improvements would you pursue next?
**A:** Four targeted, evidence-driven upgrades:
1. **Re-run Fold 4 of `CustomMultiScaleSE`:** Folds 0–3 averaged `98.27%` while Fold 4 dipped to `95.95%`; fixing Fold 4 alone could lift `MultiScaleSE` past `98.2%` solo and push the ensemble past `98.55%`.
2. **8× Dihedral Test-Time Augmentation (TTA):** Our `src/dataset.py` (`apply_dihedral_tta_view`) and `src/train.py --save-tta 8` already support averaging predictions over all 8 rotations/flips per fold model at inference time.
3. **Longer schedules + CutMix/Mixup for `ConvNeXt` & `HybridViT`:** Training them for `100–150` epochs with stronger augmentation/warmup would close their standalone gap from `92–94.5%` toward `97%+`.
4. **Hard-class / ordinal regularization:** Using class-weighted or ordinal-aware loss on the `sparse < medium < dense_residential` spectrum (where >60% of remaining errors live).
