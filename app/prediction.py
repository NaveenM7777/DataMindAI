"""
Prediction page.

Flow:  Machine Learning page trains models  ->  this page lets the user
type feature values and see the predicted target together with the model's
test scores.
"""

import html
import re

import pandas as pd
import streamlit as st

from app.explain import feature_importance
from app.model_store import (
    apply_to_session,
    list_models,
    load_model,
    model_file_bytes,
    payload_from_session,
    safe_name,
    save_model,
)
from app.leakage import perfect_score_warning
from config.settings import MODEL_DIR
from app.prediction_utils import (
    compute_baseline,
    compute_metrics,
    numeric_step,
    predict_single,
    weak_model_warning,
)


def _card(label, value, sub="", accent="#00f5d4"):
    """Small themed card (same colours as the rest of the app)."""

    size = 28 if len(str(value)) <= 9 else (20 if len(str(value)) <= 16 else 15)

    return f"""
    <div style="background:rgba(255,255,255,0.04);
                border:1px solid {accent}66;
                border-radius:16px;
                padding:16px 14px;
                text-align:center;
                box-shadow:0 0 18px {accent}22;">
        <div style="font-size:12px;letter-spacing:1px;
                    text-transform:uppercase;opacity:0.7;">
            {html.escape(str(label))}
        </div>
        <div style="font-size:{size}px;font-weight:700;word-break:break-word;
                    color:{accent};margin-top:4px;">
            {html.escape(str(value))}
        </div>
        <div style="font-size:12px;opacity:0.6;margin-top:2px;">
            {html.escape(str(sub))}
        </div>
    </div>
    """


def _format_number(value):

    return f"{value:,.4g}" if abs(value) < 1000 else f"{value:,.2f}"


def _show_performance(meta, best_model_name, y_test, y_pred):

    metrics = compute_metrics(meta["problem_type"], y_test, y_pred)

    st.subheader("Model Performance (on unseen test data)")

    columns = st.columns(len(metrics) + 2)

    columns[0].markdown(
        _card("Best Model", best_model_name, meta["problem_type"], "#7b2ff7"),
        unsafe_allow_html=True,
    )

    columns[1].markdown(
        _card("Target", meta["target"], "column being predicted", "#00c2ff"),
        unsafe_allow_html=True,
    )

    for column, (name, value) in zip(columns[2:], metrics.items()):

        if name in ("Accuracy", "Precision", "Recall", "F1 Score"):

            shown = f"{value * 100:.1f}%"

        else:

            shown = _format_number(value)

        column.markdown(_card(name, shown, "test data"), unsafe_allow_html=True)

    return metrics


def _show_trust_checks(meta, metrics):
    """Is the score really good, or only good-looking?"""

    y_train = st.session_state.get("ml_y_train")
    y_test = st.session_state.get("ml_y_test")

    main_name = "Accuracy" if meta["problem_type"] == "Classification" else "R2 Score"

    main_score = metrics.get(main_name)

    if y_train is not None and y_test is not None:

        baseline = compute_baseline(meta["problem_type"], y_train, y_test)

        if meta["problem_type"] == "Classification":

            gain = (main_score - baseline["value"]) * 100

            st.caption(
                f"Baseline: always guessing '{baseline['majority']}' would be right "
                f"{baseline['value'] * 100:.1f}% of the time. This model is "
                f"{gain:+.1f} percentage points better than guessing."
            )

            warning = weak_model_warning(meta["problem_type"], main_score, baseline["value"])

            if warning:

                st.warning(warning)

        else:

            st.caption(
                "Baseline: always predicting the average value gives an R2 of "
                f"{baseline['value']:.2f}. This model scores {main_score:.2f}."
            )

            warning = weak_model_warning(meta["problem_type"], main_score, baseline["value"])

            if warning:

                st.warning(warning)

    message = perfect_score_warning(meta["problem_type"], main_score)

    if message:

        st.error("⚠️ " + message)

    leaks = st.session_state.get("ml_leakage") or []

    for leak in leaks:

        st.error(
            f"🚨 **{leak['feature']}** alone predicts the target with "
            f"{leak['score'] * 100:.1f}% score. It probably leaks the answer. "
            f"Remove it on the Machine Learning page and train again."
        )


def _show_feature_importance(meta, model, best_model_name):

    st.subheader("What Drives the Model?")

    cache_key = (best_model_name, meta["target"], tuple(meta["features"]))

    cached = st.session_state.get("ml_importance")

    if st.button("Calculate feature importance"):

        with st.spinner("Shuffling each feature and re-scoring the model..."):

            table = feature_importance(
                model, st.session_state["ml_X_test"], st.session_state["ml_y_test"], meta
            )

        st.session_state["ml_importance"] = {"key": cache_key, "table": table}

        cached = st.session_state["ml_importance"]

    if cached and cached["key"] == cache_key:

        table = cached["table"]

        st.bar_chart(table.set_index("Feature")["Share"], color="#7b2ff7")

        st.caption(
            "Share of importance (%). Each feature is shuffled and we measure how "
            "much the test score drops: a bigger drop means the model relies on "
            "that feature more."
        )

        with st.expander("See the numbers"):

            st.dataframe(table, use_container_width=True)


def _build_form(meta):
    """Create one input widget per feature. Returns {column: value}."""

    values = {}

    columns = st.columns(3)

    for index, col in enumerate(meta["features"]):

        with columns[index % 3]:

            key = f"pred_input_{col}"

            if col in meta["numeric"]:

                spec = meta["numeric"][col]

                if spec["is_int"]:

                    values[col] = st.number_input(
                        col,
                        min_value=int(spec["min"]),
                        max_value=int(spec["max"]),
                        value=int(round(spec["median"])),
                        step=1,
                        key=key,
                        help=f"Range in training data: "
                             f"{int(spec['min'])} to {int(spec['max'])}",
                    )

                else:

                    values[col] = st.number_input(
                        col,
                        min_value=float(spec["min"]),
                        max_value=float(spec["max"]),
                        value=float(spec["median"]),
                        step=numeric_step(spec["min"], spec["max"]),
                        format="%g",
                        key=key,
                        help=f"Range in training data: "
                             f"{spec['min']:g} to {spec['max']:g}",
                    )

            else:

                spec = meta["categorical"][col]

                values[col] = st.selectbox(
                    col,
                    spec["options"],
                    index=spec["options"].index(spec["default"]),
                    key=key,
                )

    return values


def _show_result(meta, metrics, saved):

    result = saved["result"]

    st.subheader("Prediction Result")

    if meta["problem_type"] == "Classification":

        probabilities = result["probabilities"]

        confidence = None

        if probabilities:

            confidence = probabilities.get(result["prediction"])

        left, right = st.columns(2)

        left.markdown(
            _card(
                f"Predicted {meta['target']}",
                result["prediction"],
                "predicted class",
                "#00f5d4",
            ),
            unsafe_allow_html=True,
        )

        right.markdown(
            _card(
                "Confidence",
                f"{confidence * 100:.1f}%" if confidence is not None else "N/A",
                "model's probability for this class",
                "#7b2ff7",
            ),
            unsafe_allow_html=True,
        )

        st.caption(
            "Confidence is the model's own probability estimate. Some models, "
            "such as Naive Bayes and Decision Tree, are often overconfident, "
            "so do not read 100% as certainty."
        )

        if probabilities:

            st.markdown("**Class probabilities (top 5)**")

            top = (
                pd.Series(probabilities)
                .sort_values(ascending=False)
                .head(5)
            )

            st.bar_chart(top, color="#00f5d4")

        else:

            st.caption("This model does not provide class probabilities.")

    else:

        prediction = result["prediction"]

        rmse = metrics.get("RMSE")

        left, right = st.columns(2)

        left.markdown(
            _card(
                f"Predicted {meta['target']}",
                _format_number(prediction),
                "predicted value",
                "#00f5d4",
            ),
            unsafe_allow_html=True,
        )

        if rmse is not None:

            right.markdown(
                _card(
                    "Typical Error",
                    f"± {_format_number(rmse)}",
                    f"likely range {_format_number(prediction - rmse)} "
                    f"to {_format_number(prediction + rmse)}",
                    "#7b2ff7",
                ),
                unsafe_allow_html=True,
            )

    with st.expander("See the input values used"):

        st.dataframe(
            pd.DataFrame([saved["values"]]),
            use_container_width=True,
        )


def _saved_models_panel(can_save):
    """Save the trained model, download it, or load one saved earlier."""

    with st.expander("Save and reuse models"):

        if can_save:

            meta = st.session_state["ml_meta"]

            default = re.sub(
                r"[^A-Za-z0-9_-]+", "_",
                f"{meta['target']}_{st.session_state.get('ml_best_model_name', 'model')}",
            )[:60]

            name = st.text_input("Model name", value=default, key="save_model_name")

            save_col, prepare_col = st.columns(2)

            if save_col.button("Save model on the server"):

                try:

                    path = save_model(payload_from_session(st.session_state), name, MODEL_DIR)

                    st.success(f"Saved as {path.name}")

                except ValueError as error:

                    st.error(str(error))

            if prepare_col.button("Prepare download file"):

                st.session_state["model_download"] = model_file_bytes(
                    payload_from_session(st.session_state)
                )

            if st.session_state.get("model_download"):

                try:

                    file_name = f"{safe_name(name)}.joblib"

                except ValueError:

                    file_name = "model.joblib"

                st.download_button(
                    "Download model file", st.session_state["model_download"], file_name=file_name
                )

        saved = list_models(MODEL_DIR)

        if saved:

            labels = {
                f"{m['name']}  ({m['best_model']}, target {m['target']}, {m['saved_at']})": m["name"]
                for m in saved
            }

            choice = st.selectbox("Saved models", list(labels), key="saved_model_choice")

            if st.button("Load selected model"):

                payload, warning = load_model(labels[choice], MODEL_DIR)

                apply_to_session(payload, st.session_state)

                st.session_state["model_loaded_warning"] = warning

                st.rerun()

        else:

            st.caption("No saved models yet.")

        st.caption(
            "Models are only loaded from this server's own folder, never from uploads, "
            "because model files can run code when opened."
        )


_INPUT_CSS = """
<style>
/* Number boxes: bright text on the dark theme so values are always readable */
div[data-testid="stNumberInput"] input {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
    font-weight: 600 !important;
    background-color: rgba(255, 255, 255, 0.06) !important;
}
</style>
"""


def show_prediction():

    st.markdown(_INPUT_CSS, unsafe_allow_html=True)

    st.title("Prediction")

    st.markdown("---")

    required = ("ml_trained_model", "ml_meta", "ml_y_test", "ml_prediction", "ml_X_test")

    if not all(key in st.session_state for key in required):

        st.info(
            "Train a model first. Go to the **Machine Learning** page, "
            "choose a target column and click **Train Models**. "
            "Then come back here to try predictions."
        )

        _saved_models_panel(can_save=False)

        return

    model = st.session_state["ml_trained_model"]
    meta = st.session_state["ml_meta"]
    best_model_name = st.session_state.get("ml_best_model_name", "Best model")

    if st.session_state.get("model_loaded_warning"):

        st.warning(st.session_state["model_loaded_warning"])

    metrics = _show_performance(
        meta,
        best_model_name,
        st.session_state["ml_y_test"],
        st.session_state["ml_prediction"],
    )

    _show_trust_checks(meta, metrics)

    st.markdown("---")

    st.subheader("Try the Model")

    st.caption(
        "Choose the feature values below. Input ranges match the data the "
        "model was trained on, because predictions outside that range are "
        "not reliable."
    )

    with st.form("prediction_form"):

        values = _build_form(meta)

        submitted = st.form_submit_button("Predict")

    if submitted:

        try:

            result = predict_single(model, meta, values)

            st.session_state["pred_result"] = {
                "values": values,
                "result": result,
            }

        except Exception as error:

            st.error(f"Prediction failed: {error}")

    if "pred_result" in st.session_state:

        st.markdown("---")

        _show_result(meta, metrics, st.session_state["pred_result"])

        st.caption(
            "The prediction comes from the trained model's learned patterns. "
            "How reliable it is depends on the test scores shown above."
        )

    st.markdown("---")

    _show_feature_importance(meta, model, best_model_name)

    st.markdown("---")

    _saved_models_panel(can_save=True)
