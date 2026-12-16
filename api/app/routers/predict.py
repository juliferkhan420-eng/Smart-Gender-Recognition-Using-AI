from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services import inference

router = APIRouter(tags=["predict"])

MAX_BYTES = 8 * 1024 * 1024  # 8 MB
ALLOWED = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/jpg"}


@router.post("/api/v1/predict")
@router.post("/v1/predict")
async def predict_gender(file: UploadFile = File(...)):
    content_type = (file.content_type or "").lower()
    if content_type and content_type not in ALLOWED and not content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload a face image (JPG, PNG, WebP).")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image must be under 8 MB.")

    try:
        result = inference.predict(data)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — surface clean API errors
        raise HTTPException(status_code=422, detail=f"Could not classify image: {exc}") from exc

    return {"filename": file.filename, **result}
