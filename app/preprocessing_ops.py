"""
Column-wise preprocessing operations (no Streamlit code, so they are easy to test).

Every function returns (new_df, done, skipped):
    done     list of column names that were changed
    skipped  list of (column, reason) for columns that were left untouched
The input DataFrame is never modified.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, RobustScaler, StandardScaler

IMPUTE_STRATEGIES = ("Mean", "Median", "Mode", "Constant")
ENCODING_METHODS = ("One-Hot Encoding", "Label Encoding", "Binary Encoding (0/1)")
SCALERS = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler,
           "RobustScaler": RobustScaler}


def is_number(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def numeric_columns(df):
    return [c for c in df.columns if is_number(df[c])]


def categorical_columns(df):
    """Text, category and True/False columns (works on pandas 2 and 3)."""
    return [c for c in df.columns
            if not is_number(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c])]


def impute(df, columns, strategy, constant=None):
    out, done, skipped = df.copy(), [], []
    for col in columns:
        series = out[col]
        if not series.isnull().any():
            skipped.append((col, "has no missing values"))
            continue
        if strategy in ("Mean", "Median"):
            if not is_number(series):
                skipped.append((col, f"{strategy} needs a numeric column"))
                continue
            value = series.mean() if strategy == "Mean" else series.median()
        elif strategy == "Mode":
            mode = series.mode()
            value = mode.iloc[0] if len(mode) else None
        elif strategy == "Constant":
            text = "" if constant is None else str(constant).strip()
            if not text:
                skipped.append((col, "enter a constant value first"))
                continue
            if is_number(series):
                try:
                    value = float(text)
                except ValueError:
                    skipped.append((col, f"'{text}' is not a number"))
                    continue
            elif pd.api.types.is_datetime64_any_dtype(series):
                value = pd.to_datetime(text, errors="coerce")
                value = None if pd.isna(value) else value
            else:
                value = text
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        if value is None or pd.isna(value):
            skipped.append((col, "no valid fill value"))
            continue
        # a decimal mean/median/constant does not fit an integer column
        if is_number(series) and pd.api.types.is_integer_dtype(series) and value != int(value):
            series = series.astype(float)
        if isinstance(series.dtype, pd.CategoricalDtype) and value not in series.cat.categories:
            series = series.cat.add_categories([value])
        out[col] = series.fillna(value)
        done.append(col)
    return out, done, skipped


def encode(df, columns, method):
    """Missing values become their own "Missing" category before encoding."""
    out, done, skipped = df.copy(), [], []
    if method not in ENCODING_METHODS:
        raise ValueError(f"Unknown encoding: {method}")
    allowed = set(categorical_columns(df))
    positive = {"yes", "true", "y", "1"}
    for col in columns:
        if col not in out.columns or col not in allowed:
            skipped.append((col, "is not a categorical column (it may already be encoded)"))
            continue
        text = out[col].astype(object).where(out[col].notna(), "Missing").astype(str)
        categories = sorted(text.unique())
        if method.startswith("Binary"):
            if len(categories) != 2:
                skipped.append((col, f"has {len(categories)} categories ({', '.join(categories[:5])}); "
                                     "Binary Encoding needs exactly 2. Use One-Hot or Label Encoding"))
                continue
            categories.sort(key=lambda v: v.strip().lower() in positive)   # "Yes" becomes 1
            out[col] = text.map({categories[0]: 0, categories[1]: 1}).astype(int)
        elif method == "Label Encoding":
            out[col] = LabelEncoder().fit_transform(text)
        else:
            # keep the only category of a constant column, so no information vanishes
            # "Missing" goes last, so the dropped baseline is a real category
            ordered = sorted(categories, key=lambda v: v == "Missing")
            frame = pd.DataFrame({col: pd.Categorical(text, categories=ordered)}, index=out.index)
            encoded = pd.get_dummies(frame, columns=[col],
                                     drop_first=len(categories) > 1, dtype=int)
            clash = [c for c in encoded.columns if c in out.columns]
            if clash:
                skipped.append((col, f"new column names already exist: {clash}"))
                continue
            position = out.columns.get_loc(col)
            out = pd.concat([out.iloc[:, :position], encoded, out.iloc[:, position + 1:]], axis=1)
        done.append(col)
    return out, done, skipped


def scale(df, columns, method):
    out, done, skipped = df.copy(), [], []
    for col in columns:
        if col not in out.columns or not is_number(out[col]):
            skipped.append((col, "is not numeric"))
        else:
            done.append(col)
    if done:
        out[done] = SCALERS[method]().fit_transform(out[done])
    return out, done, skipped


def convert_types(df, columns, new_type):
    out, done, skipped = df.copy(), [], []
    for col in columns:
        series = out[col]
        try:
            if new_type == "string":
                out[col] = series.astype(str).where(series.notna(), np.nan)
            else:
                number = pd.to_numeric(series, errors="raise")
                if new_type == "int":
                    if number.isnull().any():
                        raise ValueError("it has missing values, impute it first")
                    if (number % 1 != 0).any():
                        raise ValueError("it has decimals that int would cut off")
                    out[col] = number.astype("int64")
                else:
                    out[col] = number.astype(float)
            done.append(col)
        except (ValueError, TypeError) as error:
            skipped.append((col, str(error)[:120]))
    return out, done, skipped


def duplicate_columns(df):
    """Columns whose values repeat an earlier column exactly."""
    seen, repeats = [], []
    for col in df.columns:
        if any(df[col].equals(df[other]) for other in seen):
            repeats.append(col)
        else:
            seen.append(col)
    return repeats


def outlier_bounds(series, method):
    if method == "IQR":
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return series.mean() - 3 * series.std(), series.mean() + 3 * series.std()


def treat_outliers(df, columns, method, action):
    """Bounds are computed from the data as it was before this call."""
    out, done, skipped = df.copy(), [], []
    drop = pd.Series(False, index=df.index)
    for col in columns:
        if not is_number(df[col]):
            skipped.append((col, "is not numeric"))
            continue
        low, high = outlier_bounds(df[col], method)
        mask = (df[col] < low) | (df[col] > high)
        if not mask.any():
            skipped.append((col, "no outliers found"))
            continue
        if action == "Cap":
            out[col] = df[col].astype(float).clip(low, high)
        else:
            drop |= mask
        done.append(col)
    if action == "Remove":
        out = out.loc[~drop].reset_index(drop=True)
    return out, done, skipped
