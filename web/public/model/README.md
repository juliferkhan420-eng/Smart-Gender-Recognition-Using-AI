# Model assets

- `gender.onnx` — MobileNetV2 gender classifier (required for production)
- `head.json` — optional Dense-head fallback

Regenerate from project root:

```powershell
.\.venv\Scripts\python.exe scripts\export_tfjs.py
# then convert:
.\.venv\Scripts\python.exe -c "..."  # see README
```
