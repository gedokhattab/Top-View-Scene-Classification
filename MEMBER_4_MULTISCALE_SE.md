# Member 4 — Custom Multi-Scale SE-ResNet

## 1. Model Architecture

A custom multi-scale residual CNN with Squeeze-and-Excitation (SE) channel attention, implemented from scratch using `tf.keras.layers` without pretrained models.

- **Model name:** `CustomMultiScaleSE` (`multiscale_se` in `MODEL_REGISTRY`)
- **Input shape:** 256 × 256 × 3
- **Number of classes:** 11
- **Total parameters:** 5,907,567
- **Stem:** `Conv2D(64, 3×3, stride=2)` → BN → ReLU, followed by `Conv2D(64, 3×3, stride=1)` → BN → ReLU
- **Stages:** `(96, 2), (192, 2), (384, 3), (640, 3)` — each stage begins with `MaxPooling2D(2×2, stride=2)`
- **Multi-Scale Block:** 4 parallel branches concatenated along channels (`filters // 4` each):
  - Branch 1: `1×1 Conv`
  - Branch 2: `1×1 Conv` → `3×3 Conv`
  - Branch 3: `1×1 Conv` → `3×3 Dilated Conv (dilation_rate=2)`
  - Branch 4: `3×3 MaxPool (stride=1)` → `1×1 Conv`
- **Channel Attention:** Squeeze-and-Excitation (`SE`) block (`reduction=16`)
- **Residual Shortcut:** Identity or `1×1 Conv + BN` projection when channel dimensions change
- **Head:** Global Average Pooling → Dropout (`0.35`) → Dense (`11`, `softmax`, `float32`)

## 2. Training Configuration

| Parameter | Value |
|---|---|
| Max epochs per fold | 80 |
| Number of folds | 5 |
| Batch size | 32 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.01 |
| Dropout | 0.35 |
| Mixed precision | Enabled (`mixed_float16`) |
| Mixup | Disabled |
| CutMix | Disabled |
| Early stopping patience | 12 |

Training was performed on Kaggle with GPU acceleration using the team's shared `src/train.py` pipeline and locked `folds.csv`.

## 3. Training Results

| Fold | Best Epoch | Epochs Run | Validation Accuracy |
|---|---:|---:|---:|
| Fold 0 | 73 | 80 | 98.43% |
| Fold 1 | 60 | 72 (Early Stopping) | 98.21% |
| Fold 2 | 66 | 78 (Early Stopping) | 98.04% |
| Fold 3 | 74 | 80 | 98.39% |
| Fold 4 | 24 | 36 (Early Stopping) | 95.95% |

- **5-Fold Mean ± Std:** 97.80% ± 0.94%
- **Overall OOF Accuracy:** 97.80%
- **Completed Folds:** 5/5
- **Total Training Epochs:** 346 (80 + 72 + 78 + 80 + 36)

## 4. Deliverables

| File | Description |
|---|---|
| `src/models.py` | `CustomMultiScaleSE` architecture and `multiscale_se` registry entry |
| `outputs/oof_preds/multiscale_se.npy` | OOF probabilities, shape `(11476, 11)` (`float32`) |
| `outputs/test_preds/multiscale_se.npy` | Test probabilities, shape `(1100, 11)` (`float32`) |
| `outputs/weights/multiscale_se_fold0..4.weights.h5` | Best model weights for all 5 folds |

All five trained weight files are backed up separately on Google Drive due to file size.

## 5. Verification

- Model registry entry (`"multiscale_se": build_multiscale_se`): Verified
- Training completed cleanly (`returncode=0`): Passed
- OOF output shape `(11476, 11)` (`float32`): Passed
- Test output shape `(1100, 11)` (`float32`): Passed
- 5/5 folds completed and saved: Passed

## 6. Status

Model implementation, five-fold training, OOF/test prediction generation, and documentation are complete. The predictions are ready for Member 6's ensemble stage.
