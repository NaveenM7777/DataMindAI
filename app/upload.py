import warnings

import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def _read_file(file_bytes, filename):
    """
    Read the uploaded file. Cached, so the file is parsed once instead of on
    every click (the app re-runs the whole script on each interaction).
    """

    import io

    buffer = io.BytesIO(file_bytes)

    # ==========================================
    # Read CSV / Excel
    # ==========================================

    if filename.lower().endswith(".csv"):

        try:
            df = pd.read_csv(buffer)

        except UnicodeDecodeError:
            buffer.seek(0)
            df = pd.read_csv(buffer, encoding="latin1")

    else:

        df = pd.read_excel(buffer)

    # ==========================================
    # Convert Date Columns Automatically
    # ==========================================

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        for col in df.columns:

            if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):

                try:
                    df[col] = pd.to_datetime(df[col])

                except Exception:
                    pass

    return df


def upload_dataset():

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel File",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:

        df = _read_file(uploaded_file.getvalue(), uploaded_file.name)

        st.success("Dataset Uploaded Successfully!")

        return df

    return None
