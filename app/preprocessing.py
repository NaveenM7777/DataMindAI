import streamlit as st
import pandas as pd

from app import preprocessing_ops as ops
from app.leakage import find_id_like_columns

from app.data_flow import (
    start_preprocessing,
    commit_preprocessing,
    reset_preprocessing,
)


MAX_UNDO = 5


def _apply(current, result, section="top"):
    """Save an operation's result, remember the previous data, and refresh the page."""

    new_df, done, skipped = result

    if done:

        history = st.session_state.setdefault("pp_undo", [])
        history.append(current.copy())
        del history[:-MAX_UNDO]
        commit_preprocessing(st.session_state, new_df)

    added = list(new_df.columns.difference(current.columns))
    st.session_state["pp_message"] = (section, done, skipped, added)

    st.rerun()


def _show_message(section="top"):

    if st.session_state.get("pp_message", (None,))[0] != section:

        return

    _, done, skipped, added = st.session_state.pop("pp_message")

    if done:

        st.success("Processed: " + ", ".join(map(str, done)))

    if added:

        st.info("New columns: " + ", ".join(map(str, added)))

    for column, reason in skipped:

        st.warning(f"Skipped {column}: {reason}")


# ==========================================================
# Data Preprocessing
# ==========================================================

def show_preprocessing(df):

    # ======================================================
    # Working Copy
    # ======================================================

    # Working copy is kept in session_state, so every operation builds on
    # the previous one (before, each click started again from the raw data).
    processed_df = start_preprocessing(st.session_state, df)

    st.title("🧹 Data Preprocessing")

    reset_col, undo_col = st.columns(2)

    if reset_col.button("Reset all preprocessing", key="pp_reset"):

        reset_preprocessing(st.session_state)
        st.session_state.pop("pp_undo", None)

        st.rerun()

    if undo_col.button("Undo last step", key="pp_undo_button",
                       disabled=not st.session_state.get("pp_undo")):

        commit_preprocessing(st.session_state, st.session_state["pp_undo"].pop())

        st.rerun()

    _show_message()

    st.markdown("---")

    # ======================================================
    # Dataset Health
    # ======================================================

    st.subheader("Dataset Health")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Missing Values",
        int(processed_df.isnull().sum().sum())
    )

    col2.metric(
        "Duplicate Rows",
        int(processed_df.duplicated().sum())
    )

    col3.metric(
        "Total Features",
        processed_df.shape[1]
    )

    st.markdown("---")

    # ======================================================
    # Missing Value Handling
    # ======================================================

    st.subheader("Missing Value Handling")

    missing = processed_df.isnull().sum()

    missing = missing[missing > 0]

    if missing.empty:

        st.success("No Missing Values Found!")

    else:

        missing_df = pd.DataFrame({

            "Column": missing.index,

            "Missing Values": missing.values

        })

        st.dataframe(
            missing_df,
            width="stretch"
        )

        strategy = st.selectbox(

            "Missing Value Strategy",

            [

                "Do Nothing",

                "Drop Missing Rows",

                "Fill Numeric with Mean",

                "Fill Numeric with Median",

                "Fill Categorical with Mode"

            ]

        )

        if st.button("Apply Missing Value Handling"):

            processed_df = processed_df.copy()

            if strategy == "Drop Missing Rows":

                processed_df = processed_df.dropna()

            elif strategy == "Fill Numeric with Mean":

                numeric_cols = processed_df.select_dtypes(
                    include="number"
                ).columns

                processed_df[numeric_cols] = processed_df[
                    numeric_cols
                ].fillna(

                    processed_df[numeric_cols].mean()

                )

            elif strategy == "Fill Numeric with Median":

                numeric_cols = processed_df.select_dtypes(
                    include="number"
                ).columns

                processed_df[numeric_cols] = processed_df[
                    numeric_cols
                ].fillna(

                    processed_df[numeric_cols].median()

                )

            elif strategy == "Fill Categorical with Mode":

                categorical_cols = processed_df.select_dtypes(
                    exclude="number"
                ).columns

                for col in categorical_cols:

                    processed_df[col] = processed_df[col].fillna(

                        processed_df[col].mode().iloc[0]

                    )

            if not processed_df.equals(st.session_state["pp_df"]):

                st.session_state.setdefault("pp_undo", []).append(st.session_state["pp_df"].copy())

            commit_preprocessing(st.session_state, processed_df)

            st.success("Missing Value Handling Completed")

            st.dataframe(
                processed_df.head(),
                width="stretch"
            )

        st.markdown("**Or choose columns and a strategy**")

        columns = st.multiselect(
            "Columns to impute", processed_df.columns[processed_df.isnull().any()].tolist(),
            key="pp_impute_cols")
        how = st.selectbox("Imputation strategy", ops.IMPUTE_STRATEGIES, key="pp_impute_how")
        constant = st.text_input("Constant value", key="pp_constant") if how == "Constant" else None

        if st.button("Impute selected columns", key="pp_impute"):

            if columns:
                _apply(processed_df, ops.impute(processed_df, columns, how, constant))
            else:
                st.warning("Select at least one column.")

    # ======================================================
    # Duplicate rows and columns
    # ======================================================

    st.markdown("---")
    st.subheader("Duplicate Removal")

    st.write(f"Duplicate Rows Found : {processed_df.duplicated().sum()}")

    if st.button("Remove Duplicate Rows"):

        _apply(processed_df, (processed_df.drop_duplicates(), ["duplicate rows removed"], []))

    repeated = ops.duplicate_columns(processed_df)

    if repeated:

        columns = st.multiselect("Duplicate columns to drop", repeated, default=repeated,
                                 key="pp_dup_cols")

        if st.button("Drop selected columns", key="pp_drop_dups") and columns:

            _apply(processed_df, (processed_df.drop(columns=columns), columns, []))

    # ======================================================
    # Data Type Conversion
    # ======================================================

    st.markdown("---")
    st.subheader("Data Type Conversion")

    columns = st.multiselect("Columns to convert", processed_df.columns.tolist(), key="pp_type_cols")
    new_type = st.selectbox("Convert To", ["int", "float", "string"], key="datatype_type")

    if st.button("Convert Data Type"):

        if columns:
            _apply(processed_df, ops.convert_types(processed_df, columns, new_type))
        else:
            st.warning("Select at least one column.")

    # ======================================================
    # Encoding
    # ======================================================

    st.markdown("---")
    st.subheader("Encoding")

    categorical = ops.categorical_columns(processed_df)

    if categorical:

        columns = st.multiselect("Categorical columns", categorical, key="pp_encode_cols")
        method = st.radio("Encoding Method", ops.ENCODING_METHODS, key="pp_encode_method")
        st.caption("Encoded columns leave this list, so they cannot be encoded twice. "
                   "Do not encode your target column unless you want numeric labels.")

        if st.button("Apply Encoding"):

            if columns:
                _apply(processed_df, ops.encode(processed_df, columns, method), "encoding")
            else:
                st.warning("Select at least one column.")

        st.caption('Missing values are encoded as a "Missing" category.')

    else:

        st.info("No Categorical Columns Available.")

    _show_message("encoding")

    # ======================================================
    # Feature Scaling
    # ======================================================

    st.markdown("---")
    st.subheader("Feature Scaling")

    target = st.selectbox(
        "Target column (kept out of scaling)", ["(none)"] + processed_df.columns.tolist(),
        key="pp_target")

    ids = {name for name, _ in find_id_like_columns(processed_df)}
    scalable = [c for c in ops.numeric_columns(processed_df) if c != target and c not in ids]

    if scalable:

        columns = st.multiselect("Numeric columns to scale", scalable, key="pp_scale_cols")
        method = st.selectbox("Scaling Method", list(ops.SCALERS), key="scaling_method")
        st.caption("This scales using all rows. For a fair test score, leave it off and use "
                   "'Scale numeric features' on the Machine Learning page, which fits on "
                   "training rows only.")

        if st.button("Apply Scaling"):

            if columns:
                _apply(processed_df, ops.scale(processed_df, columns, method))
            else:
                st.warning("Select at least one column.")

    else:

        st.info("No Numeric Columns Available.")

    # ======================================================
    # Preview Processed Dataset
    # ======================================================

    st.markdown("---")

    st.subheader("Processed Dataset Preview")

    st.dataframe(

        processed_df.head(),

        width="stretch"

    )

    st.write(

        "Shape :",

        processed_df.shape

    )

    # ======================================================
    # Download Clean Dataset
    # ======================================================

    st.markdown("---")

    st.subheader("Download Processed Dataset")

    csv = processed_df.to_csv(

        index=False

    ).encode("utf-8")

    st.download_button(

        label="Download Clean Dataset",

        data=csv,

        file_name="processed_dataset.csv",

        mime="text/csv"

    )

    # ======================================================
    # Return Processed DataFrame
    # ======================================================

    commit_preprocessing(st.session_state, processed_df)

    return processed_df