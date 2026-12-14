# Member 3 — Custom ResNet

## 1. Model Architecture

A custom ResNet-inspired CNN implemented from scratch using TensorFlow/Keras layers, without pretrained models.

- Input shape: 256 × 256 × 3
- Number of classes: 11
- Total parameters: 11,221,195
- Stem: Two 3×3 convolutional layers followed by max pooling
- Residual stages: 64, 128, 256, 512 filters
- Two residual blocks per stage
- Skip connections with projection shortcuts
- He Normal initialization
- Batch Normalization and ReLU activation
- Global Average Pooling
- Dropout
- Float32 Softmax classification layer

## 2. Training Configuration

| Parameter | Value |
|---|---|
| Epochs per fold | 50 |
| Number of folds | 5 |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Warmup epochs | 3 |
| Label smoothing | 0.1 |
| Dropout | 0.3 |
| Early stopping patience | 12 |
| Mixed precision | Enabled |
| Mixup | Disabled |
| CutMix | Disabled |

Training was performed on Kaggle with GPU acceleration using the team's shared training pipeline and locked folds.csv.

## 3. Training Results

| Fold | Best Epoch | Validation Accuracy |
|---|---:|---:|
| Fold 0 | 43 | 98.08% |
| Fold 1 | 43 | 97.95% |
| Fold 2 | 50 | 97.65% |
| Fold 3 | 47 | 98.04% |
| Fold 4 | 45 | 97.56% |

- **Mean Validation Accuracy:** 97.86%
- **Standard Deviation:** 0.21 percentage points
- **Overall OOF Accuracy:** 97.8564%
- **Completed Folds:** 5/5
- **Total Training Epochs:** 250

## 4. Deliverables

| File | Description |
|---|---|
| src/models.py | Custom ResNet architecture and model registration |
| ResNet_Kaggle.ipynb | Kaggle training notebook |
| outputs/oof_preds/resnet.npy | OOF probabilities, shape (11476, 11) |
| outputs/test_preds/resnet.npy | Test probabilities, shape (1100, 11) |

All five trained weight files, training logs, and fold caches are available in a separate local backup.

## 5. Verification

- CPU forward pass: Passed
- Mixed precision test: Passed
- Training smoke test: Passed
- OOF shape verification: Passed
- Test shape verification: Passed
- Probability normalization: Passed
- Missing prediction rows: 0
- NaN and infinite values: None
- OOF accuracy independently recalculated: 97.8564%
- Test dataset ordering reviewed: Passed

## 6. Status

Model implementation, five-fold training, prediction generation, and numerical verification are complete. Predictions are prepared for the team's ensemble stage.

The downloaded notebook contains the training commands but does not include the final training summary in its saved outputs.