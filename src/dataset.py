"""Shared tf.data pipeline, top-view augmentations, Mixup/CutMix, and Dihedral TTA.

Follows all contracts in Section 2 & Section 4 of PROJECT_PLAYBOOK.md:
- Native 256x256 RGB resolution normalized to float32 in [0.0, 1.0].
- Dynamic `Data/` vs `data/` directory resolution for Windows & Linux.
- Strict `dtype={"image_id": str}` CSV loading.
- Locked alphabetical 11-class mapping (`label_idx` 0..10).
- Memory-efficient uint8 caching (~1.8 GB per 4/5 train split) before float32 scaling & augmentations.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import pandas as pd
import tensorflow as tf

# Locked alphabetical class order (must match outputs/folds.csv label_idx 0..10)
CLASSES: Tuple[str, ...] = (
    "baseball_field",      # 0
    "beach",               # 1
    "dense_residential",   # 2
    "farmland",            # 3
    "forest",              # 4
    "harbor",              # 5
    "medium_residential",  # 6
    "parking_lot",         # 7
    "river",               # 8
    "sparse_residential",  # 9
    "storage_tanks",       # 10
)
NUM_CLASSES: int = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}
DEFAULT_IMG_SIZE: Tuple[int, int] = (256, 256)


def resolve_train_dir(data_dir: str) -> str:
    """Return `<data_dir>/Data` if it exists, otherwise `<data_dir>/data`."""
    upper_path = os.path.join(data_dir, "Data")
    if os.path.isdir(upper_path):
        return upper_path
    lower_path = os.path.join(data_dir, "data")
    if os.path.isdir(lower_path):
        return lower_path
    raise FileNotFoundError(
        f"Could not find train image folder 'Data/' or 'data/' inside '{data_dir}'."
    )


def resolve_test_dir(data_dir: str) -> str:
    """Return `<data_dir>/test` if it exists, otherwise `<data_dir>/Test`."""
    lower_path = os.path.join(data_dir, "test")
    if os.path.isdir(lower_path):
        return lower_path
    upper_path = os.path.join(data_dir, "Test")
    if os.path.isdir(upper_path):
        return upper_path
    raise FileNotFoundError(
        f"Could not find test image folder 'test/' or 'Test/' inside '{data_dir}'."
    )


def load_folds_df(folds_csv: str) -> pd.DataFrame:
    """Load locked `outputs/folds.csv` with `image_id` preserved as string."""
    if not os.path.isfile(folds_csv):
        raise FileNotFoundError(f"Folds CSV not found at '{folds_csv}'.")
    df = pd.read_csv(folds_csv, dtype={"image_id": str, "label": str})
    required = {"image_id", "label", "label_idx", "fold"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"folds.csv is missing required columns: {missing}")
    df["label_idx"] = df["label_idx"].astype(int)
    df["fold"] = df["fold"].astype(int)

    # Verify locked alphabetical mapping
    expected_idx = df["label"].map(CLASS_TO_IDX)
    if not (df["label_idx"] == expected_idx).all():
        raise ValueError("folds.csv label_idx does not match locked alphabetical CLASSES!")
    return df


def load_test_df(data_dir: str) -> pd.DataFrame:
    """Load `test.csv` from `data_dir` with `image_id` preserved as string."""
    test_csv = os.path.join(data_dir, "test.csv")
    if not os.path.isfile(test_csv):
        raise FileNotFoundError(f"test.csv not found at '{test_csv}'.")
    df = pd.read_csv(test_csv, dtype={"image_id": str})
    if "image_id" not in df.columns:
        raise ValueError("test.csv must contain an 'image_id' column.")
    return df


def _decode_image_uint8(
    path: tf.Tensor,
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
) -> tf.Tensor:
    """Read and decode a RGB JPEG as uint8 `(H, W, 3)` for compact RAM caching."""
    raw = tf.io.read_file(path)
    img = tf.io.decode_jpeg(raw, channels=3)
    target_h, target_w = img_size
    shape = tf.shape(img)
    img = tf.cond(
        tf.logical_and(tf.equal(shape[0], target_h), tf.equal(shape[1], target_w)),
        lambda: img,
        lambda: tf.cast(tf.image.resize(img, [target_h, target_w]), tf.uint8),
    )
    img = tf.ensure_shape(img, (target_h, target_w, 3))
    return img


def _to_float32(img_uint8: tf.Tensor) -> tf.Tensor:
    """Convert uint8 `[0, 255]` image to float32 `[0.0, 1.0]`."""
    return tf.cast(img_uint8, tf.float32) / 255.0


def apply_dihedral_tta_view(image: tf.Tensor, view_idx: int) -> tf.Tensor:
    """Apply one of the 8 Dihedral group D4 views (`view_idx` in `0..7`).

    Works on a single image `(H, W, C)` or a batch `(B, H, W, C)`.
    - `view_idx == 0`: identity (original image)
    - `view_idx` `0..3`: 0°, 90°, 180°, 270° rotations
    - `view_idx` `4..7`: horizontal flip followed by 0°, 90°, 180°, 270° rotations
    """
    if not (0 <= view_idx < 8):
        raise ValueError(f"view_idx must be in 0..7, got {view_idx}")
    out = image
    if view_idx >= 4:
        out = tf.image.flip_left_right(out)
    rot_k = view_idx % 4
    if rot_k > 0:
        out = tf.image.rot90(out, k=rot_k)
    return out


def augment_top_view(
    image: tf.Tensor,
    color_jitter: bool = True,
    grayscale_prob: float = 0.10,
) -> tf.Tensor:
    """Apply top-view geometric and seasonal/lighting augmentations on `[0, 1]` float32 image."""
    orig_shape = image.shape

    # 1. Dihedral geometric augmentations (overhead scenes have no canonical orientation)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k=k)

    # 2. Mild lighting & seasonal color jitter
    if color_jitter:
        image = tf.image.random_brightness(image, max_delta=0.10)
        image = tf.image.random_contrast(image, lower=0.85, upper=1.15)
        image = tf.image.random_saturation(image, lower=0.85, upper=1.15)
        image = tf.image.random_hue(image, max_delta=0.04)
        image = tf.clip_by_value(image, 0.0, 1.0)

    # 3. Low-probability grayscale (~10%) so models learn spatial layout over seasonal color
    if grayscale_prob > 0.0:
        do_gray = tf.random.uniform(shape=[], minval=0.0, maxval=1.0) < grayscale_prob
        image = tf.cond(
            do_gray,
            lambda: tf.tile(tf.image.rgb_to_grayscale(image), [1, 1, 3]),
            lambda: image,
        )

    image = tf.clip_by_value(image, 0.0, 1.0)
    image = tf.ensure_shape(image, orig_shape)
    return image


def _sample_beta(alpha: float, shape=()) -> tf.Tensor:
    """Sample from Beta(alpha, alpha) using pure TensorFlow Gamma draws."""
    a = tf.cast(alpha, tf.float32)
    g1 = tf.random.gamma(shape=shape, alpha=a, beta=1.0, dtype=tf.float32)
    g2 = tf.random.gamma(shape=shape, alpha=a, beta=1.0, dtype=tf.float32)
    return g1 / tf.maximum(g1 + g2, 1e-8)


def apply_mixup_batch(
    images: tf.Tensor,
    labels: tf.Tensor,
    alpha: float = 0.4,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Batch-level Mixup on `(B, H, W, 3)` images and `(B, num_classes)` one-hot labels."""
    batch_size = tf.shape(images)[0]
    lam = _sample_beta(alpha, shape=[batch_size])
    perm = tf.random.shuffle(tf.range(batch_size))

    lam_x = tf.reshape(lam, [batch_size, 1, 1, 1])
    lam_y = tf.reshape(lam, [batch_size, 1])

    mixed_images = lam_x * images + (1.0 - lam_x) * tf.gather(images, perm)
    mixed_labels = lam_y * labels + (1.0 - lam_y) * tf.gather(labels, perm)
    return tf.clip_by_value(mixed_images, 0.0, 1.0), mixed_labels


def apply_cutmix_batch(
    images: tf.Tensor,
    labels: tf.Tensor,
    alpha: float = 1.0,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Batch-level CutMix on `(B, H, W, 3)` images and `(B, num_classes)` one-hot labels."""
    shape = tf.shape(images)
    batch_size, img_h, img_w = shape[0], shape[1], shape[2]
    perm = tf.random.shuffle(tf.range(batch_size))

    lam = _sample_beta(alpha, shape=[])
    cut_ratio = tf.sqrt(1.0 - lam)
    cut_h = tf.cast(tf.cast(img_h, tf.float32) * cut_ratio, tf.int32)
    cut_w = tf.cast(tf.cast(img_w, tf.float32) * cut_ratio, tf.int32)

    cy = tf.random.uniform([], minval=0, maxval=img_h, dtype=tf.int32)
    cx = tf.random.uniform([], minval=0, maxval=img_w, dtype=tf.int32)

    y1 = tf.clip_by_value(cy - cut_h // 2, 0, img_h)
    y2 = tf.clip_by_value(cy + cut_h // 2, 0, img_h)
    x1 = tf.clip_by_value(cx - cut_w // 2, 0, img_w)
    x2 = tf.clip_by_value(cx + cut_w // 2, 0, img_w)

    ys = tf.range(img_h)[:, None]
    xs = tf.range(img_w)[None, :]
    in_box = tf.logical_and(
        tf.logical_and(ys >= y1, ys < y2),
        tf.logical_and(xs >= x1, xs < x2),
    )
    # mask == 1 inside cut box, 0 outside -> shape (1, H, W, 1)
    mask = tf.cast(in_box, tf.float32)[None, :, :, None]

    mixed_images = (1.0 - mask) * images + mask * tf.gather(images, perm)
    box_area = tf.cast((y2 - y1) * (x2 - x1), tf.float32)
    total_area = tf.cast(img_h * img_w, tf.float32)
    lam_exact = 1.0 - (box_area / tf.maximum(total_area, 1.0))

    mixed_labels = lam_exact * labels + (1.0 - lam_exact) * tf.gather(labels, perm)
    return tf.clip_by_value(mixed_images, 0.0, 1.0), mixed_labels


def build_train_dataset(
    df: pd.DataFrame,
    data_dir: str,
    batch_size: int = 32,
    cache: bool = True,
    augment: bool = True,
    color_jitter: bool = True,
    grayscale_prob: float = 0.10,
    mixup: bool = False,
    cutmix: bool = False,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 1.0,
    seed: int = 42,
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
    drop_remainder: bool = False,
) -> tf.data.Dataset:
    """Build training `tf.data.Dataset` yielding `(images, one_hot_labels)`."""
    train_dir = resolve_train_dir(data_dir)
    paths = [os.path.join(train_dir, f"{img_id}.jpg") for img_id in df["image_id"].astype(str)]
    label_indices = df["label_idx"].astype("int32").to_numpy()

    ds = tf.data.Dataset.from_tensor_slices((paths, label_indices))
    ds = ds.map(
        lambda p, y: (
            _decode_image_uint8(p, img_size=img_size),
            tf.one_hot(y, depth=NUM_CLASSES, dtype=tf.float32),
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    if cache:
        ds = ds.cache()

    ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)

    def _prep(img_u8: tf.Tensor, y: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        img = _to_float32(img_u8)
        if augment:
            img = augment_top_view(
                img,
                color_jitter=color_jitter,
                grayscale_prob=grayscale_prob,
            )
        return img, y

    ds = ds.map(_prep, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=drop_remainder)

    if mixup and cutmix:
        ds = ds.map(
            lambda x, y: tf.cond(
                tf.random.uniform([], 0.0, 1.0) < 0.5,
                lambda: apply_mixup_batch(x, y, alpha=mixup_alpha),
                lambda: apply_cutmix_batch(x, y, alpha=cutmix_alpha),
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    elif mixup:
        ds = ds.map(
            lambda x, y: apply_mixup_batch(x, y, alpha=mixup_alpha),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    elif cutmix:
        ds = ds.map(
            lambda x, y: apply_cutmix_batch(x, y, alpha=cutmix_alpha),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return ds.prefetch(tf.data.AUTOTUNE)


def build_val_dataset(
    df: pd.DataFrame,
    data_dir: str,
    batch_size: int = 32,
    cache: bool = True,
    tta_view: Optional[int] = None,
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
) -> tf.data.Dataset:
    """Build deterministic validation `tf.data.Dataset` yielding `(images, one_hot_labels)`."""
    train_dir = resolve_train_dir(data_dir)
    paths = [os.path.join(train_dir, f"{img_id}.jpg") for img_id in df["image_id"].astype(str)]
    label_indices = df["label_idx"].astype("int32").to_numpy()

    ds = tf.data.Dataset.from_tensor_slices((paths, label_indices))
    ds = ds.map(
        lambda p, y: (
            _decode_image_uint8(p, img_size=img_size),
            tf.one_hot(y, depth=NUM_CLASSES, dtype=tf.float32),
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    if cache:
        ds = ds.cache()

    def _prep(img_u8: tf.Tensor, y: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        img = _to_float32(img_u8)
        if tta_view is not None:
            img = apply_dihedral_tta_view(img, tta_view)
        return img, y

    ds = ds.map(_prep, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=False)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_test_dataset(
    df: pd.DataFrame,
    data_dir: str,
    batch_size: int = 32,
    cache: bool = False,
    tta_view: Optional[int] = None,
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
) -> tf.data.Dataset:
    """Build deterministic test `tf.data.Dataset` yielding `images` in exact `df` order."""
    test_dir = resolve_test_dir(data_dir)
    paths = [os.path.join(test_dir, f"{img_id}.jpg") for img_id in df["image_id"].astype(str)]

    ds = tf.data.Dataset.from_tensor_slices(paths)
    ds = ds.map(
        lambda p: _decode_image_uint8(p, img_size=img_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    if cache:
        ds = ds.cache()

    def _prep(img_u8: tf.Tensor) -> tf.Tensor:
        img = _to_float32(img_u8)
        if tta_view is not None:
            img = apply_dihedral_tta_view(img, tta_view)
        return img

    ds = ds.map(_prep, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=False)
    return ds.prefetch(tf.data.AUTOTUNE)
