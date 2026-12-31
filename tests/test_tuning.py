import pytest
from sklearn.datasets import make_classification, make_regression

from app.hyperparameter_tuning import PARAM_GRIDS, tune_hyperparameters
from app.model_trainer import get_models


@pytest.mark.parametrize("problem_type", ["Classification", "Regression"])
@pytest.mark.parametrize("name", ["AdaBoost", "Random Forest", "Extra Trees", "XGBoost"])
def test_ensemble_models_can_be_tuned(problem_type, name, monkeypatch):
    model = get_models(problem_type, "Full AutoML").get(name)
    if model is None or name not in PARAM_GRIDS:
        pytest.skip(f"{name} is not available")
    small = {k: v[:2] for k, v in PARAM_GRIDS[name].items()}
    monkeypatch.setitem(PARAM_GRIDS, name, small)
    maker = make_classification if problem_type == "Classification" else make_regression
    X, y = maker(n_samples=90, random_state=0)
    model.fit(X[:70], y[:70])
    result = tune_hyperparameters(model, name, X[:70], y[:70], X[70:], y[70:], problem_type)
    assert set(result["best_params"]) == set(small)
