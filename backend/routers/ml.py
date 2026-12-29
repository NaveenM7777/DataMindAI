from fastapi import APIRouter, HTTPException

from backend import services
from backend.schemas import (
    ModelSchema,
    PredictRequest,
    PredictResponse,
    TrainRequest,
    TrainResponse,
)

router = APIRouter(tags=["Machine Learning"])


def _raise(error):

    raise HTTPException(error.status_code, error.message)


def _train_response(stored):

    return {
        "model_id": stored.model_id,
        "dataset_id": stored.dataset_id,
        "target": stored.target,
        "problem_type": stored.problem_type,
        "best_model": stored.best_model_name,
        "metrics": stored.metrics,
        "leaderboard": stored.leaderboard,
        "features": stored.meta["features"],
        "rows_used": stored.rows_used,
    }


@router.post("/datasets/{dataset_id}/train", response_model=TrainResponse, status_code=201)
def train(dataset_id: str, request: TrainRequest):
    """Train and compare several models, keep the best one."""

    try:

        dataset = services.get_dataset_or_404(dataset_id)

        return _train_response(services.train_model(dataset, request))

    except services.ServiceError as error:

        _raise(error)


@router.get("/models/{model_id}", response_model=ModelSchema)
def get_model(model_id: str):
    """Model details and the description of its input fields."""

    try:

        stored = services.get_model_or_404(model_id)

    except services.ServiceError as error:

        _raise(error)

    return {
        "model_id": stored.model_id,
        "target": stored.target,
        "problem_type": stored.problem_type,
        "best_model": stored.best_model_name,
        "metrics": stored.metrics,
        "features": services.model_schema(stored),
    }


@router.post("/models/{model_id}/predict", response_model=PredictResponse)
def predict(model_id: str, request: PredictRequest):
    """Predict the target for one row of feature values."""

    try:

        stored = services.get_model_or_404(model_id)

        return services.predict(stored, request.values)

    except services.ServiceError as error:

        _raise(error)
