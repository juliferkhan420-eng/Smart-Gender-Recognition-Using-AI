from fastapi import APIRouter, HTTPException

from app.config import API_VERSION
from app.services import inference

router = APIRouter(tags=["model"])


@router.get("/api/v1/model")
@router.get("/v1/model")
def get_model_info():
    try:
        info = inference.model_info()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"version": API_VERSION, **info}
