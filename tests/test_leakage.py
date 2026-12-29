"""Tests for app/leakage.py"""

import numpy as np
import pandas as pd

from app.leakage import (
    find_id_like_columns,
    perfect_score_warning,
    single_feature_scan,
)


def _shop_data(n=300, sorted_by_target=True):
    """A file sorted by gender, so 'Customer ID' secretly reveals the gender."""

    rng = np.random.default_rng(0)

    gender = np.array(["Female"] * (n // 3) + ["Male"] * (n - n // 3))

    if not sorted_by_target:

        rng.shuffle(gender)

    return pd.DataFrame({
        "Customer ID": np.arange(1, n + 1),
        "Age": rng.integers(18, 70, n),
        "City": rng.choice(["A", "B", "C"], n),
        "Gender": gender,
    })


def test_find_id_like_by_name_and_by_uniqueness():

    df = _shop_data()
    df["OrderId"] = np.arange(len(df))[::-1]
    df["Name"] = [f"person{i}" for i in range(len(df))]

    found = dict(find_id_like_columns(df, target="Gender"))

    assert "Customer ID" in found
    assert "OrderId" in found
    assert "Name" in found            # unique text values
    assert "Age" not in found and "City" not in found


def test_target_is_never_reported_as_id():

    df = pd.DataFrame({"id": range(30), "y": range(30)})

    assert "y" not in dict(find_id_like_columns(df, target="y"))


def test_single_feature_scan_finds_the_leaking_id():

    df = _shop_data()

    leaks = single_feature_scan(
        df, ["Customer ID", "Age", "City"], "Gender", "Classification"
    )

    assert [leak["feature"] for leak in leaks] == ["Customer ID"]
    assert leaks[0]["score"] > 0.98


def test_single_feature_scan_clean_data_has_no_leak():

    df = _shop_data(sorted_by_target=False)

    assert single_feature_scan(
        df, ["Customer ID", "Age", "City"], "Gender", "Classification"
    ) == []


def test_single_feature_scan_regression_leak():

    rng = np.random.default_rng(1)

    x = rng.normal(size=300)

    df = pd.DataFrame({
        "leaky": x,
        "noise": rng.normal(size=300),
        "target": x * 3,
    })

    leaks = single_feature_scan(df, ["leaky", "noise"], "target", "Regression")

    assert [leak["feature"] for leak in leaks] == ["leaky"]


def test_perfect_score_warning():

    assert perfect_score_warning("Classification", 1.0) is not None
    assert perfect_score_warning("Regression", 0.9995) is not None
    assert perfect_score_warning("Classification", 0.91) is None
    assert perfect_score_warning("Classification", None) is None
