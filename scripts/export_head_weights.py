"""Export Dense head weights for TF.js + @tensorflow-models/mobilenet fallback."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
KERAS = ROOT / "gender_classifier.keras"
OUT = ROOT / "web" / "public" / "model"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    if not KERAS.exists():
        raise SystemExit(f"Missing {KERAS}. Run export_tfjs.py first.")

    model = tf.keras.models.load_model(KERAS)
    dense = model.get_layer("gender")
    kernel, bias = dense.get_weights()
    # kernel: (1280, 1)
    payload = {
        "inputSize": 160,
        "embeddingSize": int(kernel.shape[0]),
        "kernel": kernel.reshape(-1).astype(float).tolist(),
        "bias": float(bias.reshape(-1)[0]),
        "note": "sigmoid(embedding @ kernel + bias); Female if >= 0.5",
    }
    path = OUT / "head.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    print("Wrote", path, "embedding", payload["embeddingSize"])


if __name__ == "__main__":
    main()
