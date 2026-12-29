"""
DataMind AI backend.

Run:   uvicorn backend.main:app --reload
Docs:  http://127.0.0.1:8000/docs
"""

from fastapi import FastAPI

from backend.routers import datasets, ml
from backend.schemas import HealthResponse

API_VERSION = "2.0.0"

app = FastAPI(
    title="DataMind AI API",
    version=API_VERSION,
    description=(
        "REST backend for DataMind AI: upload a dataset, train and compare "
        "models, then get predictions."
    ),
)

app.include_router(datasets.router)
app.include_router(ml.router)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    """Is the server running?"""

    return {"status": "ok", "version": API_VERSION}
