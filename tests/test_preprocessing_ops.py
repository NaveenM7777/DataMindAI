import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import preprocessing_ops as ops


@pytest.fixture
def df():
    return pd.DataFrame({
        "Age": [20, 30, None, 40], "Spend": [10.0, None, 30.0, 500.0],
        "Region": ["N", "S", None, "N"], "AutoPay": ["Yes", "No", "Yes", "No"],
        "Plan": ["a", "b", "c", "a"],
    })


def test_different_strategies_for_different_groups(df):
    out, done, _ = ops.impute(df, ["Age"], "Mean")
    out, done2, _ = ops.impute(out, ["Spend"], "Median")
    out, done3, _ = ops.impute(out, ["Region"], "Mode")
    assert (done, done2, done3) == (["Age"], ["Spend"], ["Region"])
    assert out["Age"].iloc[2] == 30 and out["Spend"].iloc[1] == 30 and out["Region"].iloc[2] == "N"
    assert df.isnull().sum().sum() == 3


def test_invalid_selection_is_reported_not_applied(df):
    out, done, skipped = ops.impute(df, ["Region"], "Mean")
    assert not done and skipped[0][0] == "Region" and out.equals(df)


def test_one_hot_then_binary_and_no_double_encoding(df):
    out, done, _ = ops.encode(df, ["Plan"], "One-Hot Encoding")
    out, done2, _ = ops.encode(out, ["AutoPay"], "Binary Encoding (0/1)")
    assert done == ["Plan"] and done2 == ["AutoPay"]
    assert out["AutoPay"].tolist() == [1, 0, 1, 0] and {"Plan_b", "Plan_c"} <= set(out.columns)
    assert not ops.encode(out, ["AutoPay"], "Label Encoding")[1]


@pytest.mark.parametrize("method", list(ops.SCALERS))
def test_scaling_many_columns(method):
    data = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0) * 5})
    assert ops.scale(data, ["a", "b"], method)[1] == ["a", "b"]


def test_int_conversion_never_truncates():
    assert not ops.convert_types(pd.DataFrame({"a": [1.5, 2.0]}), ["a"], "int")[1]


def test_page_imputes_selected_columns_and_can_undo():
    def page():
        import pandas as pd
        from app.preprocessing import show_preprocessing
        show_preprocessing(pd.DataFrame({"a": [1.0, None, 3.0], "b": [None, 2.0, 2.0]}))

    at = AppTest.from_function(page, default_timeout=60).run()
    at.multiselect(key="pp_impute_cols").select("a").run()
    at.button(key="pp_impute").click().run()
    assert not at.exception
    assert at.session_state["pp_df"].isnull().sum().to_dict() == {"a": 0, "b": 1}
    at.button(key="pp_undo_button").click().run()
    assert at.session_state["pp_df"].isnull().sum().sum() == 2


def test_prediction_rows_are_scaled_like_training_rows():
    from sklearn.preprocessing import StandardScaler

    from app.prediction_utils import build_input_row

    train = pd.DataFrame({"a": [0.0, 10.0]})
    meta = {"x_columns": ["a"], "categorical": {}, "numeric": {"a": {"median": 5.0}},
            "scaler": {"columns": ["a"], "scaler": StandardScaler().fit(train)}}
    assert build_input_row(meta, {"a": 10})["a"].iloc[0] == 1.0


def test_feature_page_transforms_several_columns_at_once():
    def page():
        import pandas as pd
        from app.feature_engineering import show_feature_engineering
        show_feature_engineering(pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}))

    at = AppTest.from_function(page, default_timeout=60).run()
    at.radio(key="fe_creation_type").set_value("Square").run()
    at.multiselect(key="fe_cols_single").select("a").select("b").run()
    at.button(key="fe_apply_single").click().run()
    assert not at.exception
    assert {"a_sq", "b_sq"} <= set(at.session_state["fe_df"].columns)
