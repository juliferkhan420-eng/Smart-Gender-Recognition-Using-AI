"""Train a clean inference model and export TensorFlow.js weights for Vercel."""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
OUT_KERAS = ROOT / "gender_classifier.keras"
OUT_SAVED = ROOT / "exports" / "saved_model"
OUT_TFJS = ROOT / "web" / "public" / "model"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMG_SIZE = 160
MAX_PER_CLASS = 1500
EPOCHS = 4
BATCH = 32


def label_from_path(path: Path):
    parts = [p.lower() for p in path.parts[:-1]]
    for p in reversed(parts):
        if "female" in p or "woman" in p or "women" in p or p in ("f",):
            return 1
        if "male" in p or "man" in p or "men" in p or p in ("m",):
            return 0
    return None


def collect():
    paths, labels = [], []
    for img_path in DATA_DIR.rglob("*"):
        if img_path.suffix.lower() not in IMG_EXT:
            continue
        lab = label_from_path(img_path)
        if lab is not None:
            paths.append(str(img_path.resolve()))
            labels.append(lab)
    paths, labels = np.array(paths), np.array(labels)
    if len(paths) < 50:
        raise SystemExit(f"Need labeled images under {DATA_DIR}")
    keep = []
    for c in (0, 1):
        idx = np.where(labels == c)[0]
        np.random.shuffle(idx)
        keep.extend(idx[:MAX_PER_CLASS])
    keep = np.array(keep)
    return paths[keep], labels[keep]


def load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = tf.cast(img, tf.float32)
    # MobileNetV2 preprocess: [-1, 1] — baked in so TF.js stays simple
    img = (img / 127.5) - 1.0
    img.set_shape((IMG_SIZE, IMG_SIZE, 3))
    return img, label


def make_ds(X, y, training=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y.astype("float32")))
    if training:
        ds = ds.shuffle(min(2000, len(X)), seed=SEED)
    return ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)


def build_model():
    # No augmentation / Lambda — converter-friendly graph
    base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="gender")(x)
    model = models.Model(inputs, outputs, name="gender_mobilenetv2")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model, base


def main():
    print("Collecting images...")
    paths, labels = collect()
    print(f"Using {len(paths)} images | Male={(labels==0).sum()} Female={(labels==1).sum()}")

    X_train, X_val, y_train, y_val = train_test_split(
        paths, labels, test_size=0.2, stratify=labels, random_state=SEED
    )
    train_ds, val_ds = make_ds(X_train, y_train, True), make_ds(X_val, y_val)

    print("Training...")
    model, base = build_model()
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
    )

    # Light fine-tune of top MobileNet blocks
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=2)

    OUT_KERAS.parent.mkdir(parents=True, exist_ok=True)
    model.save(OUT_KERAS)
    print("Saved", OUT_KERAS)

    OUT_SAVED.parent.mkdir(parents=True, exist_ok=True)
    if OUT_SAVED.exists():
        import shutil
        shutil.rmtree(OUT_SAVED)
    model.export(OUT_SAVED)
    print("Exported SavedModel", OUT_SAVED)

    # Prefer npm converter on Windows (pip tensorflowjs pulls uvloop)
    OUT_TFJS.mkdir(parents=True, exist_ok=True)
    for p in OUT_TFJS.iterdir():
        if p.is_file():
            p.unlink()

    converted = False
    try:
        import tensorflowjs as tfjs  # type: ignore
        tfjs.converters.convert_tf_saved_model(str(OUT_SAVED), str(OUT_TFJS))
        converted = True
        print("TF.js model written via python tensorflowjs")
    except Exception as exc:
        print("Python tensorflowjs unavailable:", exc)
        import subprocess
        cmd = [
            "npx",
            "--yes",
            "@tensorflow/tfjs-converter",
            "--input_format=tf_saved_model",
            "--output_format=tfjs_graph_model",
            "--signature_name=serving_default",
            str(OUT_SAVED),
            str(OUT_TFJS),
        ]
        print("Trying:", " ".join(cmd))
        subprocess.check_call(cmd, shell=(os.name == "nt"))
        converted = True
        print("TF.js model written via npx @tensorflow/tfjs-converter")

    if not converted:
        raise SystemExit("Could not convert model to TF.js")
    print("TF.js model at", OUT_TFJS)
    print("DONE")


if __name__ == "__main__":
    main()
