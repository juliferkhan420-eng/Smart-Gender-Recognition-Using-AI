from pathlib import Path

API_VERSION = "1.0.0"
MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "gender.onnx"
IMG_SIZE = 160
CLASS_NAMES = ("Male", "Female")
