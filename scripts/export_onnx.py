"""Convert gender_classifier.keras → web/public/model/gender.onnx"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
import tf2onnx

ROOT = Path(__file__).resolve().parents[1]
KERAS = ROOT / "gender_classifier.keras"
OUT = ROOT / "web" / "public" / "model" / "gender.onnx"


def main():
    if not KERAS.exists():
        raise SystemExit(f"Missing {KERAS}. Train with scripts/export_tfjs.py first.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(KERAS)
    spec = (tf.TensorSpec((1, 160, 160, 3), tf.float32, name="image"),)
    tf2onnx.convert.from_keras(model, input_signature=spec, opset=13, output_path=str(OUT))
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
