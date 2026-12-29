"""
Data-leakage checks (no Streamlit code, so it is easy to test).

Data leakage = a feature that gives away the answer (for example a row ID when
the file is sorted by the target). The model then scores ~100% on test data
but is useless on real new data.

Three checks:
  1. find_id_like_columns   - columns that look like row identifiers
  2. single_feature_scan    - does ONE feature alone predict the target almost perfectly?
  3. perfect_score_warning  - is the final score suspiciously perfect?
"""

import re

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ID_WORDS = {"id", "uuid", "guid", "index", "idx", "serial"}

PERFECT_SCORE = 0.999
SINGLE_FEATURE_LEAK_SCORE = 0.98
MAX_SCAN_ROWS = 5000


# ------------------------------------------------------------------
# 1. ID-like columns
# ------------------------------------------------------------------

def _name_tokens(name):

    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))

    return [t for t in re.split(r"[^a-zA-Z0-9]+", spaced.lower()) if t]


def find_id_like_columns(df, target=None):
    """Returns [(column, reason), ...] for columns that look like row IDs."""

    found = []

    for col in df.columns:

        if col == target:

            continue

        series = df[col]

        if _name_tokens(col) and ID_WORDS & set(_name_tokens(col)):

            found.append((col, "its name looks like an ID"))

            continue

        is_id_type = (
            pd.api.types.is_integer_dtype(series)
            or series.dtype == "object"
            or str(series.dtype) in ("str", "string")
        )

        if (
            is_id_type
            and len(series) >= 20
            and series.nunique() >= 0.98 * len(series)
        ):

            found.append((col, "almost every row has a different value"))

    return found


# ------------------------------------------------------------------
# 2. One feature alone predicts the target
# ------------------------------------------------------------------

def _encode_column(series):

    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):

        return pd.to_numeric(series, errors="coerce").fillna(series.median()).to_numpy()

    return series.astype(str).astype("category").cat.codes.to_numpy()


def single_feature_scan(df, features, target, problem_type):
    """
    Fit a small decision tree on each feature ALONE and score it on held-out
    rows. Returns a list of {"feature", "score", "baseline"} for features that
    predict the target suspiciously well.
    """

    work = df.dropna(subset=[target])

    if len(work) > MAX_SCAN_ROWS:

        work = work.sample(MAX_SCAN_ROWS, random_state=0)

    if len(work) < 20:

        return []

    if problem_type == "Classification":

        y = work[target].astype(str).to_numpy()

        baseline = float(pd.Series(y).value_counts(normalize=True).iloc[0])

    else:

        y = pd.to_numeric(work[target], errors="coerce")

        keep = y.notna().to_numpy()

        work = work[keep]

        y = y[keep].to_numpy()

        baseline = 0.0

    leaks = []

    for feature in features:

        try:

            x = _encode_column(work[feature]).reshape(-1, 1)

            x_train, x_test, y_train, y_test = train_test_split(
                x, y, test_size=0.3, random_state=0
            )

            if problem_type == "Classification":

                model = DecisionTreeClassifier(max_depth=6, random_state=0)
                model.fit(x_train, y_train)
                score = accuracy_score(y_test, model.predict(x_test))

                suspicious = (
                    score >= SINGLE_FEATURE_LEAK_SCORE and score - baseline >= 0.05
                )

            else:

                model = DecisionTreeRegressor(max_depth=6, random_state=0)
                model.fit(x_train, y_train)
                score = r2_score(y_test, model.predict(x_test))

                suspicious = score >= SINGLE_FEATURE_LEAK_SCORE

            if suspicious:

                leaks.append({
                    "feature": feature,
                    "score": float(score),
                    "baseline": float(baseline),
                })

        except Exception:

            continue

    return sorted(leaks, key=lambda item: -item["score"])


# ------------------------------------------------------------------
# 3. Suspiciously perfect score
# ------------------------------------------------------------------

def perfect_score_warning(problem_type, best_score):
    """A message if the best score is suspiciously perfect, otherwise None."""

    if best_score is None or best_score < PERFECT_SCORE:

        return None

    name = "accuracy" if problem_type == "Classification" else "R² score"

    return (
        f"The best {name} is {best_score:.1%}. A perfect score on real data is "
        f"almost always a sign of data leakage (for example an ID column, or "
        f"a column made from the target)."
    )
