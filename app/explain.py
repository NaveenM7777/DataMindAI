"""
Explain a trained model (no Streamlit code).

Permutation importance: shuffle one original feature at a time (all its
one-hot columns together) and measure how much the test score drops.
A big drop means the model relies on that feature.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, r2_score

MAX_ROWS = 500


def _feature_groups(meta):
    """original feature -> list of columns in the encoded training table."""

    columns = meta["x_columns"]

    groups = {}

    for feature in meta["features"]:

        if feature in meta["numeric"]:

            members = [feature] if feature in columns else []

        else:

            prefix = f"{feature}_"

            members = [c for c in columns if c == feature or c.startswith(prefix)]

        if members:

            groups[feature] = members

    return groups


def feature_importance(model, X_test, y_test, meta, n_repeats=5, random_state=0):
    """
    Returns a DataFrame with columns: Feature, Importance (score drop),
    Share (% of the total), sorted from most to least important.
    """

    problem_type = meta["problem_type"]

    X = X_test.reset_index(drop=True)
    y = pd.Series(np.asarray(y_test)).reset_index(drop=True)

    if len(X) > MAX_ROWS:

        sample = X.sample(MAX_ROWS, random_state=random_state).index

        X = X.loc[sample].reset_index(drop=True)
        y = y.loc[sample].reset_index(drop=True)

    score_fn = accuracy_score if problem_type == "Classification" else r2_score

    base_score = score_fn(y, model.predict(X))

    rng = np.random.default_rng(random_state)

    rows = []

    for feature, members in _feature_groups(meta).items():

        drops = []

        for _ in range(n_repeats):

            shuffled = X.copy()

            order = rng.permutation(len(X))

            shuffled[members] = X[members].to_numpy()[order]

            drops.append(base_score - score_fn(y, model.predict(shuffled)))

        rows.append({"Feature": feature, "Importance": float(np.mean(drops))})

    result = pd.DataFrame(rows)

    if result.empty:

        return pd.DataFrame(columns=["Feature", "Importance", "Share"])

    positive = result["Importance"].clip(lower=0)

    total = positive.sum()

    result["Share"] = positive / total * 100 if total > 0 else 0.0

    return result.sort_values("Importance", ascending=False).reset_index(drop=True)
