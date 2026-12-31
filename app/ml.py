from app.preprocessing_ops import SCALERS
from app.prediction_utils import compute_baseline
import streamlit as st
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split

from app.model_trainer import train_all_models, get_models
from app.prediction_utils import build_prediction_meta
from app.ml_pipeline import detect_problem_type, prepare_features, prepare_target
from app.leakage import find_id_like_columns, single_feature_scan, perfect_score_warning

from app.model_visualization import (
    show_confusion_matrix,
    show_roc_curve,
    show_feature_importance,
    show_actual_vs_predicted,
    show_residual_plot,
    show_best_model_summary,
    show_model_dashboard,
    show_regression_metrics_cards,
    show_classification_report_cards
)

from app.hyperparameter_tuning import (
    tune_hyperparameters,
    has_tunable_params,
    is_slow_model,
    PARAM_GRIDS
)


def show_ml(df):

    st.title("Machine Learning")

    st.markdown("---")

    # =====================================================
    # Target Selection
    # =====================================================

    st.subheader("Target Column")

    target = st.selectbox(
        "Select Target Column",
        df.columns
    )

    # =====================================================
    # Feature Selection
    # =====================================================

    st.markdown("---")

    st.subheader("Feature Selection")

    # ID-like columns (Customer ID, Order ID ...) leak the answer when the
    # file is sorted by the target, so they are left out by default.
    id_like = find_id_like_columns(df, target)
    id_names = [name for name, _ in id_like]

    features = st.multiselect(
        "Select Feature Columns",
        [col for col in df.columns if col != target],
        default=[col for col in df.columns if col != target and col not in id_names]
    )

    if id_like:

        st.info(
            "Left out by default because they look like row identifiers: "
            + ", ".join(f"**{name}** ({reason})" for name, reason in id_like)
            + ". ID columns carry no real meaning for prediction and can make "
            "the score look perfect when it is not."
        )

    if len(features) == 0:

        st.warning("Please select at least one feature.")

        return

    # =====================================================
    # Drop rows where target is missing
    # =====================================================

    if df[target].isnull().sum() > 0:

        st.warning(
            f"⚠️ Target column has {df[target].isnull().sum()} missing "
            f"values. These rows will be dropped."
        )

        df = df.dropna(subset=[target])

    # =====================================================
    # 🛡️ Automatic Safety-Net Preprocessing
    # =====================================================

    st.markdown("---")

    st.subheader("Automatic Data Safety Check")

    prepared = prepare_features(df, features)

    feature_df       = prepared["feature_df"]
    X                = prepared["X"]
    categorical_cols = prepared["categorical_cols"]

    datetime_cols = prepared["dropped_datetime_cols"]

    if len(datetime_cols) > 0:

        st.warning(
            f"⚠️ Dropping {len(datetime_cols)} DateTime column(s) — "
            f"not supported for ML: {', '.join(datetime_cols)}"
        )

    if prepared["missing_filled"] > 0:

        st.warning(
            f"⚠️ Found {prepared['missing_filled']} missing values across feature columns. "
            f"Auto-filling: numeric columns with median, categorical columns with mode."
        )

        st.success("Missing values handled automatically.")

    else:

        st.success("No missing values found in selected features.")

    if len(categorical_cols) > 0:

        st.info(
            f"Encoding {len(categorical_cols)} categorical column(s) "
            f"using One-Hot Encoding: {', '.join(categorical_cols)}"
        )

    # =====================================================
    # Processed feature info
    # =====================================================

    with st.expander("View Processed Feature Data Info"):

        st.write("X Shape:", X.shape)
        st.write("NaN Values Remaining:", X.isnull().sum().sum())
        st.write("Infinite Values:", (X == float("inf")).sum().sum())
        st.write(X.dtypes.astype(str).value_counts())

    y = df[target]

    # =====================================================
    # Problem Detection
    # =====================================================

    st.markdown("---")

    st.subheader("Problem Detection")

    auto_detected = detect_problem_type(y)

    st.info(f"Auto-Detected : {auto_detected}")

    problem_type = st.radio(
        "Confirm Problem Type",
        ["Classification", "Regression"],
        index=0 if auto_detected == "Classification" else 1
    )

    X, y, dropped_target_rows = prepare_target(X, y, problem_type)

    if dropped_target_rows > 0:

        st.warning(
            f"⚠️ {dropped_target_rows} target values could not be "
            f"converted to numbers and will be dropped."
        )

    # =====================================================
    # Training Mode
    # =====================================================

    st.markdown("---")

    st.subheader("Training Mode")

    training_mode = st.radio(
        "Choose Training Mode",
        ["Quick Train", "Full AutoML"]
    )

    # =====================================================
    # Train Test Split
    # =====================================================

    st.markdown("---")

    st.subheader("✂ Train Test Split")

    test_size = st.slider("Test Size", 0.1, 0.5, 0.2, 0.05)

    random_state = st.number_input("Random State", value=42)

    # =====================================================
    # Train Models
    # =====================================================

    st.markdown("---")

    scaling = st.selectbox(
        "Scale numeric features (fitted on training rows only)",
        ["None", "StandardScaler", "MinMaxScaler", "RobustScaler"],
        key="ml_scaling"
    )

    if st.button("Train Models"):

        if len(X) < 5:

            st.error(
                "Not enough valid rows remain after cleaning to train "
                "a model. Please check your target column."
            )

            return

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=int(random_state)
        )

        scaler_info = None

        # true numbers only: one-hot columns are left as they are
        scale_cols = [c for c in prepared["numeric_cols"] if c in X_train.columns]

        if scaling != "None" and scale_cols:

            scaler = SCALERS[scaling]().fit(X_train[scale_cols])

            X_train, X_test = X_train.copy(), X_test.copy()
            X_train[scale_cols] = scaler.transform(X_train[scale_cols])
            X_test[scale_cols] = scaler.transform(X_test[scale_cols])

            scaler_info = {"columns": scale_cols, "scaler": scaler}

        with st.spinner("Training Models..."):

            try:

                (
                    result_df,
                    best_model,
                    trained_model,
                    prediction
                ) = train_all_models(
                    X_train, X_test, y_train, y_test,
                    problem_type, training_mode
                )

            except Exception as e:

                st.error(f"❌ Training failed: {e}")
                return

        st.success("Training Completed")

        failed_models = result_df.attrs.get("failed_models", [])

        if failed_models:

            st.warning(
                "These models could not be trained and were skipped: "
                + "; ".join(f"{name} ({reason[:80]})" for name, reason in failed_models)
            )

        st.session_state["ml_result_df"]      = result_df
        st.session_state["ml_best_model_name"] = best_model
        st.session_state["ml_trained_model"]   = trained_model
        st.session_state["ml_prediction"]      = prediction
        st.session_state["ml_X_test"]          = X_test
        st.session_state["ml_X_train"]         = X_train
        st.session_state["ml_y_test"]          = y_test
        st.session_state["ml_y_train"]         = y_train
        st.session_state["ml_problem_type"]    = problem_type

        # Needed by the Prediction page (input form + same encoding as training)
        st.session_state["ml_meta"] = build_prediction_meta(
            feature_df=feature_df,
            categorical_cols=categorical_cols,
            x_columns=list(X.columns),
            target=target,
            problem_type=problem_type
        )

        # the Prediction page and API must scale new rows the same way
        if scaler_info:

            st.session_state["ml_meta"]["scaler"] = scaler_info

        st.session_state.pop("pred_result", None)

        st.session_state.pop("tuning_results", None)

        st.session_state.pop("ml_importance", None)

        # Leakage check: does one single feature already predict the target?
        st.session_state["ml_leakage"] = single_feature_scan(
            df, features, target, problem_type
        )

    # =====================================================
    # Render results
    # =====================================================

    if "ml_result_df" in st.session_state:

        result_df    = st.session_state["ml_result_df"]
        best_model   = st.session_state["ml_best_model_name"]
        trained_model = st.session_state["ml_trained_model"]
        prediction   = st.session_state["ml_prediction"]
        X_test       = st.session_state["ml_X_test"]
        X_train      = st.session_state["ml_X_train"]
        y_test       = st.session_state["ml_y_test"]
        y_train      = st.session_state["ml_y_train"]
        problem_type = st.session_state["ml_problem_type"]

        st.markdown("---")

        _score_column = "Accuracy" if problem_type == "Classification" else "R2 Score"

        _warning = perfect_score_warning(problem_type, float(result_df[_score_column].max()))

        if _warning:

            st.error("⚠️ " + _warning)

        for leak in st.session_state.get("ml_leakage", []):

            st.error(
                f"🚨 **{leak['feature']}** alone predicts the target with "
                f"{leak['score'] * 100:.1f}% score, so it probably leaks the answer. "
                f"Remove it from the feature list and train again."
            )

        show_best_model_summary(best_model, result_df, problem_type)

        st.markdown("---")

        st.subheader("Model Comparison")

        st.dataframe(result_df, width="stretch")

        show_model_dashboard(result_df, problem_type)

        st.markdown("---")

        st.subheader("⬇ Download Best Model")

        model_bytes = pickle.dumps(trained_model)

        st.download_button(
            label="⬇ Download Best Model (.pkl)",
            data=model_bytes,
            file_name=f"{best_model.replace(' ', '_')}.pkl",
            mime="application/octet-stream"
        )

        pred_df = pd.DataFrame({
            "Actual":    y_test.values if hasattr(y_test, "values") else y_test,
            "Predicted": prediction
        })

        csv_bytes = pred_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇ Download Predictions (.csv)",
            data=csv_bytes,
            file_name="predictions.csv",
            mime="text/csv"
        )

        st.markdown("---")

        st.subheader("Model Evaluation")

        baseline = compute_baseline(problem_type, y_train, y_test)

        st.info(f"Baseline ({baseline['label']}): {baseline['value']:.3f}. "
                "A useful model should clearly beat this.")

        if problem_type == "Classification":

            show_classification_report_cards(y_test, prediction)

            st.markdown("---")

            show_confusion_matrix(trained_model, X_test, y_test)

            show_roc_curve(trained_model, X_test, y_test)

            show_feature_importance(trained_model, X_train, top_n=10)

        else:

            show_regression_metrics_cards(y_test, prediction)

            st.markdown("---")

            show_actual_vs_predicted(y_test, prediction)

            show_residual_plot(y_test, prediction)

            show_feature_importance(trained_model, X_train, top_n=10)

        # =================================================
        # Hyperparameter Tuning
        # =================================================

        st.markdown("---")

        st.subheader("Hyperparameter Tuning")

        st.caption(
            "Fine-tune a specific model's hyperparameters using Grid Search or "
            "Randomized Search, and compare performance before vs after tuning."
        )

        available_models = result_df["Model"].tolist()

        tunable_models = [m for m in available_models if has_tunable_params(m)]

        if len(tunable_models) == 0:

            st.info("No tunable models available in this comparison.")

        else:

            selected_tune_models = st.multiselect(
                "Select Model(s) to Tune",
                tunable_models,
                default=tunable_models[:1],
                key="tune_model_select"
            )

            slow_selected = [m for m in selected_tune_models if is_slow_model(m)]

            if len(slow_selected) > 1:

                st.warning(
                    f"⚠️ You've selected multiple slower models "
                    f"({', '.join(slow_selected)}). Tuning these together may take "
                    f"longer. Consider tuning one at a time for faster results."
                )

            search_type = st.radio(
                "Search Method",
                ["Grid Search", "Randomized Search"],
                horizontal=True,
                key="tune_search_type"
            )

            if selected_tune_models:

                with st.expander("View Parameter Grid(s) Being Searched"):

                    for m in selected_tune_models:

                        st.markdown(f"**{m}**")
                        st.json(PARAM_GRIDS.get(m, {}))

            if st.button("Run Hyperparameter Tuning"):

                if not selected_tune_models:

                    st.warning("Please select at least one model to tune.")

                else:

                    tuning_results = {}

                    for model_name in selected_tune_models:

                        fresh_models = get_models(problem_type, "Full AutoML")

                        if model_name not in fresh_models:

                            fresh_models = get_models(problem_type, "Quick Train")

                        base_model = fresh_models.get(model_name)

                        if base_model is None:

                            tuning_results[model_name] = {
                                "error": "Could not reconstruct the base model for tuning."
                            }

                            continue

                        with st.spinner(f"Running {search_type} on {model_name}..."):

                            try:

                                base_model.fit(X_train, y_train)

                                result = tune_hyperparameters(
                                    model=base_model,
                                    model_name=model_name,
                                    X_train=X_train,
                                    y_train=y_train,
                                    X_test=X_test,
                                    y_test=y_test,
                                    problem_type=problem_type,
                                    search_type=search_type
                                )

                            except Exception as e:

                                result = {"error": f"Tuning failed: {e}"}

                        tuning_results[model_name] = result

                    st.session_state["tuning_results"] = tuning_results

            # =================================================
            # Render tuning results
            # =================================================

            if "tuning_results" in st.session_state:

                tuning_results = st.session_state["tuning_results"]

                valid_results  = {m: r for m, r in tuning_results.items() if "error" not in r}
                failed_results = {m: r for m, r in tuning_results.items() if "error" in r}

                for m, r in failed_results.items():

                    st.warning(f"⚠️ {m}: {r['error']}")

                if valid_results:

                    st.success("Tuning Completed")

                    score_label = list(valid_results.values())[0]["score_label"]

                    st.markdown(" Model Comparison — Before vs After Tuning")

                    comparison_rows = []

                    for m, r in valid_results.items():

                        comparison_rows.append({
                            "Model": m,
                            f"Before ({score_label})": r["before_score"],
                            f"After ({score_label})":  r["after_score"],
                            "Improvement":             r["improvement"],
                            "Tuning Time (s)":         r["tuning_time"]
                        })

                    comparison_df = pd.DataFrame(comparison_rows).sort_values(
                        by=f"After ({score_label})", ascending=False
                    ).reset_index(drop=True)

                    st.dataframe(comparison_df, width="stretch")

                    best_tuned_name = comparison_df.iloc[0]["Model"]

                    st.info(f"Best model after tuning: **{best_tuned_name}**")

                    for m, r in valid_results.items():

                        with st.expander(f" Details — {m}"):

                            best_params_df = pd.DataFrame(
                                list(r["best_params"].items()),
                                columns=["Parameter", "Best Value"]
                            )

                            st.dataframe(best_params_df, width="stretch")

                            if r["improvement"] > 0:

                                st.success(
                                    f" Improved {score_label} by {r['improvement']:.4f} "
                                    f"({r['improvement']*100:.2f}%)."
                                )

                            elif r["improvement"] == 0:

                                st.info(
                                    "No improvement — the default parameters were already "
                                    "optimal for this search space."
                                )

                            else:

                                st.warning(
                                    "The tuned model performed slightly worse on this test "
                                    "split. This can happen with small datasets or high "
                                    "variance — consider a different search space or more "
                                    "cross-validation folds."
                                )

                    st.markdown("---")

                    download_choice = st.selectbox(
                        "Select tuned model to download",
                        list(valid_results.keys()),
                        key="tuned_download_select"
                    )

                    tuned_model_bytes = pickle.dumps(
                        valid_results[download_choice]["tuned_model"]
                    )

                    st.download_button(
                        label=f"⬇ Download Tuned Model ({download_choice}.pkl)",
                        data=tuned_model_bytes,
                        file_name=f"{download_choice.replace(' ', '_')}_tuned.pkl",
                        mime="application/octet-stream"
                    )