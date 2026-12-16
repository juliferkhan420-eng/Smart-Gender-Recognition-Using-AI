"""Smoke-test: imports, dataset, and a tiny training step."""
from __future__ import annotations

import os
import random
import sys
import zipfile
from pathlib import Path

import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parent
ZIP_PATH = ROOT / "dataset_download.zip"
DATA_DIR = ROOT / "dataset"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def label_from_path(path: Path):
    parts = [p.lower() for p in path.parts[:-1]]
    for p in reversed(parts):
        if "female" in p or "woman" in p or "women" in p or p in ("f",):
            return 1
        if "male" in p or "man" in p or "men" in p or p in ("m",):
            return 0
    return None


def main() -> int:
    print("1) Importing TensorFlow...")
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    from sklearn.model_selection import train_test_split

    tf.random.set_seed(SEED)
    print("   TF", tf.__version__)

    if not DATA_DIR.exists() or not any(DATA_DIR.rglob("*")):
        if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < 1_000_000:
            print("FAIL: dataset zip missing or incomplete:", ZIP_PATH)
            return 1
        if not zipfile.is_zipfile(ZIP_PATH):
            print("FAIL: not a valid zip:", ZIP_PATH)
            return 1
        print("2) Extracting dataset...")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH) as z:
            z.extractall(DATA_DIR)
    else:
        print("2) Using existing dataset at", DATA_DIR)

    paths, labels = [], []
    for img_path in DATA_DIR.rglob("*"):
        if img_path.suffix.lower() not in IMG_EXT:
            continue
        lab = label_from_path(img_path)
        if lab is not None:
            paths.append(str(img_path.resolve()))
            labels.append(lab)

    paths, labels = np.array(paths), np.array(labels)
    print(f"3) Images: {len(paths)} | Male={(labels==0).sum()} Female={(labels==1).sum()}")
    if len(paths) < 20:
        print("FAIL: too few labeled images")
        return 1

    # Tiny subset for a fast readiness check
    keep = []
    for c in (0, 1):
        idx = np.where(labels == c)[0]
        np.random.shuffle(idx)
        keep.extend(idx[:40])
    keep = np.array(keep)
    paths, labels = paths[keep], labels[keep]

    X_train, X_val, y_train, y_val = train_test_split(
        paths, labels, test_size=0.25, stratify=labels, random_state=SEED
    )

    IMG_SIZE, BATCH = 160, 8

    def load_image(path, label):
        img = tf.io.read_file(path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
        img.set_shape((IMG_SIZE, IMG_SIZE, 3))
        return img, label

    def make_ds(X, y):
        ds = tf.data.Dataset.from_tensor_slices((X, y.astype("float32")))
        return ds.map(load_image).batch(BATCH)

    train_ds, val_ds = make_ds(X_train, y_train), make_ds(X_val, y_val)

    print("4) Building model + 1 training epoch...")
    base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Lambda(preprocess_input)(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    history = model.fit(train_ds, validation_data=val_ds, epochs=1, verbose=1)
    acc = history.history["accuracy"][-1]
    print(f"5) Smoke train accuracy: {acc:.3f}")
    print("READY: project pipeline works.")
    return 0


if __name__ == "__main__":
    # Keep TF quieter on Windows CPU
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    sys.exit(main())
