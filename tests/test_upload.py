"""Tests for the cached file reader in app/upload.py"""

import warnings

import pandas as pd

from app.upload import _read_file


def test_read_csv_converts_date_columns_without_warning_spam():

    csv = (
        b"name,joined,score\n"
        b"A,2024-01-02,1\nB,2024-03-15,2\nC,2024-04-05,3\n"
    )

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        df = _read_file(csv, "people.csv")

    assert pd.api.types.is_datetime64_any_dtype(df["joined"])
    assert df["name"].dtype == "object" or str(df["name"].dtype) == "str"
    assert not [w for w in caught if "Could not infer format" in str(w.message)]


def test_read_csv_falls_back_to_latin1():

    df = _read_file("city\nZürich\n".encode("latin1"), "latin.csv")

    assert df.loc[0, "city"] == "Zürich"
