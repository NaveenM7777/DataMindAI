"""
Save and reload trained models (no Streamlit code).

A saved file contains the model, the metadata the Prediction page needs and the
test data used for the score cards, so a loaded model behaves like a freshly
trained one.

SECURITY: model files are Python pickles, and loading a pickle can run code.
So models are only loaded from the local folder this app writes to, never from
an upload. Only keep files there that you saved yourself.
"""

import re
import time
from pathlib import Path

import joblib
import sklearn

NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,60}$")

# everything the Prediction page reads from session_state
SESSION_FIELDS = {
    "ml_trained_model": "model",
    "ml_meta": "meta",
    "ml_best_model_name": "best_model_name",
    "ml_problem_type": "problem_type",
    "ml_X_test": "X_test",
    "ml_y_test": "y_test",
    "ml_y_train": "y_train",
    "ml_prediction": "prediction",
}


def safe_name(name):
    """Letters, digits, - and _ only (no paths), or ValueError."""

    name = str(name).strip().replace(" ", "_")

    if not NAME_PATTERN.match(name):

        raise ValueError("Use 1-60 letters, digits, '-' or '_' for the model name.")

    return name


def _path(directory, name):

    return Path(directory) / f"{safe_name(name)}.joblib"


def payload_from_session(session):
    """Collect what must be saved from the ML page's session_state."""

    missing = [key for key in SESSION_FIELDS if key not in session]

    if missing:

        raise ValueError("Train a model first; nothing to save.")

    payload = {field: session[key] for key, field in SESSION_FIELDS.items()}

    payload["sklearn_version"] = sklearn.__version__
    payload["saved_at"] = time.strftime("%Y-%m-%d %H:%M")

    return payload


def save_model(payload, name, directory):
    """Write the model file and return its path."""

    path = _path(directory, name)

    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(payload, path)

    return path


def list_models(directory):
    """Saved models, newest first: [{"name", "saved_at", "target", ...}]."""

    folder = Path(directory)

    if not folder.is_dir():

        return []

    models = []

    for file in sorted(folder.glob("*.joblib"), key=lambda f: -f.stat().st_mtime):

        try:

            data = joblib.load(file)

            models.append({
                "name": file.stem,
                "saved_at": data.get("saved_at", ""),
                "target": data["meta"]["target"],
                "problem_type": data["problem_type"],
                "best_model": data["best_model_name"],
            })

        except Exception:

            continue          # not a model saved by this app

    return models


def load_model(name, directory):
    """Load a saved model by name. Returns (payload, warning_or_None)."""

    path = _path(directory, name)

    if not path.is_file():

        raise FileNotFoundError(f"No saved model called '{name}'.")

    payload = joblib.load(path)

    warning = None

    if payload.get("sklearn_version") != sklearn.__version__:

        warning = (
            f"This model was saved with scikit-learn {payload.get('sklearn_version')} "
            f"but you are running {sklearn.__version__}; predictions may differ."
        )

    return payload, warning


def apply_to_session(payload, session):
    """Put a loaded model where the Prediction page expects it."""

    for key, field in SESSION_FIELDS.items():

        session[key] = payload[field]

    session.pop("pred_result", None)
    session.pop("ml_importance", None)
    session.pop("ml_leakage", None)


def model_file_bytes(payload):
    """The model as bytes, for a download button."""

    import io

    buffer = io.BytesIO()

    joblib.dump(payload, buffer)

    return buffer.getvalue()
