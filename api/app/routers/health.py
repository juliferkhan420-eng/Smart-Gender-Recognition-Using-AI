from fastapi import APIRouter

from app.config import API_VERSION, MODEL_PATH

router = APIRouter(tags=["health"])


@router.get("/api/health")
@router.get("/health")
def health():
    return {
        "status": "ok",
        "service": "api",
        "version": API_VERSION,
        "modelPresent": MODEL_PATH.exists(),
    }
