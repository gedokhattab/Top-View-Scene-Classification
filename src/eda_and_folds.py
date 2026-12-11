import os
import hashlib
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold

DATA_DIR = "."
TRAIN_DIR = f"{DATA_DIR}/Data" if os.path.exists(f"{DATA_DIR}/Data") else f"{DATA_DIR}/data"
TEST_DIR = f"{DATA_DIR}/test"
OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

labels_df = pd.read_csv(f"{DATA_DIR}/labels.csv", dtype={"image_id": str})
test_df = pd.read_csv(f"{DATA_DIR}/test.csv", dtype={"image_id": str})
sub_df = pd.read_csv(f"{DATA_DIR}/sample_submission.csv", dtype={"image_id": str})

print(f"Train rows: {len(labels_df)} | Test rows: {len(test_df)} | Sample sub rows: {len(sub_df)}")
print("Nulls in labels.csv:", labels_df.isna().sum().to_dict())
print("\nClass distribution:")
print(labels_df["label"].value_counts())

# Verify image files exist
missing_train = [
    img_id for img_id in labels_df["image_id"]
    if not os.path.exists(f"{TRAIN_DIR}/{img_id}.jpg")
]
missing_test = [
    img_id for img_id in test_df["image_id"]
    if not os.path.exists(f"{TEST_DIR}/{img_id}.jpg")
]
print(f"\nMissing train files: {len(missing_train)} | Missing test files: {len(missing_test)}")

# Check all train & test image sizes, modes, and exact MD5 duplicates
train_sizes, train_modes, train_corrupted = set(), set(), []
hashes = {}
dup_count = 0
for img_id in labels_df["image_id"]:
    path = f"{TRAIN_DIR}/{img_id}.jpg"
    try:
        with Image.open(path) as im:
            im.load()
            train_sizes.add(im.size)
            train_modes.add(im.mode)
    except Exception as e:
        train_corrupted.append((img_id, str(e)))
    with open(path, "rb") as f:
        h = hashlib.md5(f.read()).hexdigest()
    if h in hashes:
        dup_count += 1
    else:
        hashes[h] = img_id

test_sizes, test_modes, test_corrupted = set(), set(), []
for img_id in test_df["image_id"]:
    path = f"{TEST_DIR}/{img_id}.jpg"
    try:
        with Image.open(path) as im:
            im.load()
            test_sizes.add(im.size)
            test_modes.add(im.mode)
    except Exception as e:
        test_corrupted.append((img_id, str(e)))

print(f"Train sizes: {train_sizes} | Modes: {train_modes} | Corrupted: {len(train_corrupted)}")
print(f"Test sizes:  {test_sizes} | Modes: {test_modes} | Corrupted: {len(test_corrupted)}")
print(f"Exact duplicate train images: {dup_count}")

# Lock class mapping & Stratified 5-Fold split
CLASSES = sorted(labels_df["label"].unique().tolist())
assert len(CLASSES) == 11, f"Expected 11 classes, got {len(CLASSES)}: {CLASSES}"
label_to_idx = {c: i for i, c in enumerate(CLASSES)}
labels_df["label_idx"] = labels_df["label"].map(label_to_idx)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
labels_df["fold"] = -1
for fold, (_, val_idx) in enumerate(skf.split(labels_df, labels_df["label_idx"])):
    labels_df.loc[val_idx, "fold"] = fold

folds_path = f"{OUT_DIR}/folds.csv"
labels_df.to_csv(folds_path, index=False)
print(f"\nSaved locked folds to {folds_path}")