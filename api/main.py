"""
Gender Vision API — FastAPI service for Vercel Services.

Public paths (via rewrite /api/*):  /api/health, /api/v1/model, /api/v1/predict
Internal binding paths:             /health, /v1/model, /v1/predict
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import API_VERSION
from app.routers import health, model, predict

app = FastAPI(
    title="Gender Vision API",
    version=API_VERSION,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(model.router)
app.include_router(predict.router)
