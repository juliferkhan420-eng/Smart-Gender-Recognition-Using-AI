"""ONNX gender classifier — shared singleton for Fluid concurrency."""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from app.config import CLASS_NAMES, IMG_SIZE, MODEL_PATH


@lru_cache(maxsize=1)
def get_session() -> ort.InferenceSession:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model missing at {MODEL_PATH}")
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def preprocess(image_bytes: bytes) -> np.ndarray:
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    arr = arr / 127.5 - 1.0  # MobileNetV2-style [-1, 1]
    return np.expand_dims(arr, axis=0)


def predict(image_bytes: bytes) -> dict[str, Any]:
    session = get_session()
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    batch = preprocess(image_bytes)
    female_prob = float(session.run([output_name], {input_name: batch})[0].reshape(-1)[0])
    male_score = 1.0 - female_prob
    female_score = female_prob
    is_female = female_prob >= 0.5
    label = CLASS_NAMES[1] if is_female else CLASS_NAMES[0]
    confidence = female_score if is_female else male_score
    return {
        "label": label,
        "confidence": round(confidence, 6),
        "maleScore": round(male_score, 6),
        "femaleScore": round(female_score, 6),
    }


def model_info() -> dict[str, Any]:
    session = get_session()
    inp = session.get_inputs()[0]
    return {
        "framework": "onnxruntime",
        "path": MODEL_PATH.name,
        "inputName": inp.name,
        "inputShape": [int(d) if isinstance(d, int) else d for d in inp.shape],
        "classes": list(CLASS_NAMES),
        "imageSize": IMG_SIZE,
        "bytes": MODEL_PATH.stat().st_size if MODEL_PATH.exists() else 0,
    }
