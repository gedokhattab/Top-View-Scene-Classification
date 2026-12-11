# Milestone 0: Environment & Data Lock — Findings

## 1. Environment Check
- **Python / TensorFlow (Local PC):** TensorFlow `2.22.0` installed in `.venv`.
- **Detected Devices:** `[PhysicalDevice(name='/physical_device:CPU:0', device_type='CPU')]` (CPU only locally, as expected; GPU training planned on Kaggle).

---

## 2. Data Issues Found & Repaired
1. **Excel-corrupted `labels.csv`:**
   - The `image_id,label` header row had been sorted down to row `6226` (0-indexed), and 5 extra empty/summary columns were present alongside the data.
   - `23` all-numeric `image_id` values had been converted to scientific notation by Excel (e.g., `3.32619E+11`). Each was matched 1-to-1 against the `23` unmatched `.jpg` filenames in `Data/` and restored to its exact 12-digit ID.
   - `labels.csv` was cleaned back to a 2-column CSV (`image_id,label`) with `11,476` data rows.
2. **`src/eda_and_folds.py` Updates:**
   - Added `dtype={"image_id": str}` when reading `labels.csv`, `test.csv`, and `sample_submission.csv` so numeric-looking IDs are not parsed as numbers.
   - Added `Data/` vs `data/` path resolution and full image decoding checks across all train and test images.

---

## 3. Dataset Audit Results (`src/eda_and_folds.py`)
- **Row Counts & Nulls:**
  - Train (`labels.csv`): `11,476` rows, `0` nulls
  - Test (`test.csv`): `1,100` rows
  - Sample submission (`sample_submission.csv`): `1,100` rows
- **Image Integrity:**
  - Missing train files: `0` | Missing test files: `0`
  - Corrupted train files: `0` | Corrupted test files: `0`
  - Train resolutions & color mode: `{(256, 256)}`, `{'RGB'}`
  - Test resolutions & color mode: `{(256, 256)}`, `{'RGB'}`
  - Exact MD5 duplicate train images: `0`

### Class Distribution (11 Classes)
| Class | Count |
| :--- | :---: |
| `river` | 1,110 |
| `dense_residential` | 1,109 |
| `beach` | 1,099 |
| `parking_lot` | 1,090 |
| `harbor` | 1,079 |
| `farmland` | 1,070 |
| `storage_tanks` | 1,060 |
| `sparse_residential` | 1,000 |
| `medium_residential` | 990 |
| `forest` | 950 |
| `baseball_field` | 919 |
| **Total** | **11,476** |

---

## 4. Locked Cross-Validation Split
- **Method:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Output:** `outputs/folds.csv` (includes `image_id`, `label`, `label_idx` `0..10` sorted alphabetically, and `fold` `0..4`).

---

## 5. Status & Next Step
- **Local Data Lock:** Complete (`outputs/folds.csv` generated and verified).
- **Remaining before training:** Verify GPU availability (`tf.config.list_physical_devices('GPU')`) in the Kaggle Notebook environment, then proceed to **Milestone 1**.
