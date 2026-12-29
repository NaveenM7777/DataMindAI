"""
Business logic of the API. Routes call these functions; the functions never
touch HTTP, so they are easy to read and test.
"""

import io
import json
import warnings

import pandas as pd
from sklearn.model_selection import train_test_split

from app.ml_pipeline import detect_problem_type, prepare_features, prepare_target
from app.model_trainer import train_all_models
from app.prediction_utils import (
    build_prediction_meta,
    compute_metrics,
    predict_single,
    validate_values,
)
from backend.store import store

ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
MIN_TRAIN_ROWS = 10


class ServiceError(Exception):
    """An error with an HTTP status code, turned into a JSON response by the routes."""

    def __init__(self, status_code, message):

        super().__init__(message)

        self.status_code = status_code
        self.message = message


# ----------------------------- datasets ---------------------------------

def read_dataframe(content, extension):
    """Read an uploaded CSV / Excel file into a DataFrame."""

    if extension == "csv":

        try:

            df = pd.read_csv(io.BytesIO(content))

        except UnicodeDecodeError:

            df = pd.read_csv(io.BytesIO(content), encoding="latin1")

    else:

        df = pd.read_excel(io.BytesIO(content))

    # Same rule as the Streamlit upload page: text columns that are really
    # dates become datetime columns (the ML step later drops those).
    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        for col in df.columns:

            if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):

                try:

                    df[col] = pd.to_datetime(df[col])

                except Exception:

                    pass

    return df


def describe_dataset(dataset):

    df = dataset.df

    column_info = [
        {
            "name": str(col),
            "dtype": str(df[col].dtype),
            "missing": int(df[col].isnull().sum()),
            "unique": int(df[col].nunique()),
        }
        for col in df.columns
    ]

    return {
        "dataset_id": dataset.dataset_id,
        "filename": dataset.filename,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_info": column_info,
    }


def summarize_dataset(dataset):

    df = dataset.df

    numeric = df.select_dtypes(include="number")

    numeric_summary = json.loads(
        numeric.describe().to_json()
    ) if not numeric.empty else {}

    return {
        "dataset_id": dataset.dataset_id,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_total": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": numeric_summary,
    }


def get_dataset_or_404(dataset_id):

    try:

        return store.get_dataset(dataset_id)

    except KeyError:

        raise ServiceError(404, f"Dataset '{dataset_id}' not found. Upload it first.")


def get_model_or_404(model_id):

    try:

        return store.get_model(model_id)

    except KeyError:

        raise ServiceError(404, f"Model '{model_id}' not found. Train it first.")


# ----------------------------- training ---------------------------------

def train_model(dataset, request):

    df = dataset.df

    if request.target not in df.columns:

        raise ServiceError(422, f"Target column '{request.target}' not found.")

    features = request.features or [c for c in df.columns if c != request.target]

    unknown = [c for c in features if c not in df.columns]

    if unknown:

        raise ServiceError(422, f"Unknown feature columns: {unknown}")

    if request.target in features:

        raise ServiceError(422, "The target column cannot also be a feature.")

    if not features:

        raise ServiceError(422, "Select at least one feature column.")

    work_df = df.dropna(subset=[request.target])

    prepared = prepare_features(work_df, features)

    if prepared["X"].shape[1] == 0:

        raise ServiceError(422, "No usable feature columns (datetime columns are not supported).")

    y = work_df[request.target]

    problem_type = request.problem_type or detect_problem_type(y)

    X, y, _ = prepare_target(prepared["X"], y, problem_type)

    if len(X) < MIN_TRAIN_ROWS:

        raise ServiceError(
            422, f"Not enough valid rows to train (need at least {MIN_TRAIN_ROWS}, got {len(X)})."
        )

    if problem_type == "Classification" and y.nunique() < 2:

        raise ServiceError(422, "The target needs at least two different classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=request.test_size, random_state=request.random_state
    )

    try:

        result_df, best_name, best_model, prediction = train_all_models(
            X_train, X_test, y_train, y_test, problem_type, request.training_mode
        )

    except Exception as error:

        raise ServiceError(422, f"Training failed: {error}")

    meta = build_prediction_meta(
        feature_df=prepared["feature_df"],
        categorical_cols=prepared["categorical_cols"],
        x_columns=list(X.columns),
        target=request.target,
        problem_type=problem_type,
    )

    metrics = compute_metrics(problem_type, y_test, prediction)

    model_id = store.add_model(
        dataset_id=dataset.dataset_id,
        model=best_model,
        meta=meta,
        problem_type=problem_type,
        target=request.target,
        best_model_name=best_name,
        leaderboard=json.loads(result_df.to_json(orient="records")),
        metrics=metrics,
        rows_used=int(len(X)),
    )

    return store.get_model(model_id)


def model_schema(stored):
    """The input form description a client needs to call /predict."""

    meta = stored.meta

    fields = []

    for name in meta["features"]:

        if name in meta["numeric"]:

            spec = meta["numeric"][name]

            fields.append({
                "name": name, "type": "number",
                "min": spec["min"], "max": spec["max"],
                "median": spec["median"], "is_int": spec["is_int"],
            })

        else:

            spec = meta["categorical"][name]

            fields.append({
                "name": name, "type": "category",
                "options": spec["options"], "default": spec["default"],
            })

    return fields


# ---------------------------- prediction --------------------------------

def predict(stored, values):

    meta = stored.meta

    try:

        clean, warnings_list = validate_values(meta, values)

    except ValueError as error:

        raise ServiceError(422, str(error))

    result = predict_single(stored.model, meta, clean)

    return {
        "model_id": stored.model_id,
        "target": stored.target,
        "prediction": result["prediction"],
        "probabilities": result["probabilities"],
        "warnings": warnings_list,
    }
