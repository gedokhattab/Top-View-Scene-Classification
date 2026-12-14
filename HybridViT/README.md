# Hybrid Vision Transformer

The model uses a three-stage CNN stem and three Transformer encoder blocks.
It trains on the project's locked five-fold split from `outputs/folds.csv`.

## Training results

The completed Kaggle run achieved **94.50% OOF accuracy** across 11,476
training images. The test array contains mean probabilities from all five
folds for the 1,100 images in the original test order.

| Fold | Validation accuracy | Best epoch |
| --- | ---: | ---: |
| 0 | 94.86% | 50 |
| 1 | 94.51% | 45 |
| 2 | 94.47% | 46 |
| 3 | 94.77% | 48 |
| 4 | 93.90% | 49 |

## Project files

| File | Purpose |
| --- | --- |
| `src/hybrid_vit.py` | Model architecture |
| `HybridViT/run.py` | Runs the shared trainer with Hybrid ViT defaults |
| `HybridViT/package_results.py` | Checks all five folds, computes metrics, and creates a ZIP |
| `HybridViT/build_notebook.mjs` | Bundles the project files into the Kaggle notebook |
| `hybrid_vit_Kaggle.ipynb` | Kaggle notebook ready for import |

## Training

Run these commands from the repository root with TensorFlow and Keras installed.
Use the directory that contains `test.csv` and the training and test image folders.

```powershell
python HybridViT/run.py --smoke-test
python HybridViT/run.py --data-dir ./Data --mixed-precision --resume
python HybridViT/package_results.py --data-dir ./Data --archive HybridViT_5_Fold_Results.zip
```

The full run defaults to 50 epochs per fold with early stopping. With `--resume`,
the trainer skips completed folds whose checkpoints and predictions are present.
Use a fresh `--out-dir` if you change the training settings and want a fresh run.
Pass that same `--out-dir` to the packager.

On Kaggle, import `hybrid_vit_Kaggle.ipynb`, attach the dataset, and enable a GPU.
The notebook calls the same runner and packager as the local commands. Use
**Save Version → Save & Run All** to keep the finished ZIP in the version's Output.
Regenerate the notebook after editing the training files with
`node HybridViT/build_notebook.mjs`.

## Outputs

| Output | Contents |
| --- | --- |
| `outputs/weights/hybrid_vit_fold*.weights.h5` | The best checkpoint from each fold |
| `outputs/logs/hybrid_vit_fold*.csv` | Per-epoch training and validation metrics |
| `outputs/.fold_cache/hybrid_vit_fold*.npy` | Per-fold OOF and test predictions for resuming |
| `outputs/oof_preds/hybrid_vit.npy` | Merged validation probabilities in the order of `folds.csv` |
| `outputs/test_preds/hybrid_vit.npy` | Mean test probabilities in the order of `test.csv` |
| `metrics.txt` inside the ZIP | Per-fold and overall OOF accuracy |
