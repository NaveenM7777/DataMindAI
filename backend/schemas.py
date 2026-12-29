"""
Request and response shapes of the API (Pydantic models).

FastAPI uses these to validate incoming JSON, to format responses and to
generate the Swagger docs at /docs.
"""

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field


# ----------------------------- datasets ---------------------------------

class ColumnInfo(BaseModel):

    name: str
    dtype: str
    missing: int
    unique: int


class DatasetInfo(BaseModel):

    dataset_id: str
    filename: str
    rows: int
    columns: int
    column_info: List[ColumnInfo]


class DatasetSummary(BaseModel):

    dataset_id: str
    rows: int
    columns: int
    missing_total: int
    duplicate_rows: int
    numeric_summary: Dict[str, Dict[str, Optional[float]]]


# ------------------------------ training --------------------------------

class TrainRequest(BaseModel):

    target: str = Field(..., description="Column to predict")
    features: Optional[List[str]] = Field(
        None, description="Feature columns. Default: every column except the target"
    )
    problem_type: Optional[Literal["Classification", "Regression"]] = Field(
        None, description="Default: detected automatically from the target"
    )
    training_mode: Literal["Quick Train", "Full AutoML"] = "Quick Train"
    test_size: float = Field(0.2, ge=0.1, le=0.5)
    random_state: int = 42


class TrainResponse(BaseModel):

    model_id: str
    dataset_id: str
    target: str
    problem_type: str
    best_model: str
    metrics: Dict[str, float]
    leaderboard: List[Dict[str, Any]]
    features: List[str]
    rows_used: int


# ------------------------------ prediction ------------------------------

class FeatureField(BaseModel):
    """One input field of the prediction form."""

    name: str
    type: Literal["number", "category"]
    min: Optional[float] = None
    max: Optional[float] = None
    median: Optional[float] = None
    is_int: Optional[bool] = None
    options: Optional[List[str]] = None
    default: Optional[str] = None


class ModelSchema(BaseModel):

    model_id: str
    target: str
    problem_type: str
    best_model: str
    metrics: Dict[str, float]
    features: List[FeatureField]


class PredictRequest(BaseModel):

    values: Dict[str, Any] = Field(
        ..., description="Feature name -> value. Missing features use typical values"
    )


class PredictResponse(BaseModel):

    model_id: str
    target: str
    prediction: Union[float, str]
    probabilities: Optional[Dict[str, float]] = None
    warnings: List[str] = []


# ------------------------------- health ---------------------------------

class HealthResponse(BaseModel):

    status: str
    version: str
