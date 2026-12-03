from collections.abc import Callable
import datetime
import decimal
import json
import locale
from pathlib import Path
import re
import sys
from typing import Any
import warnings
from zoneinfo import ZoneInfo

import numpy as np
from packaging.version import Version
import pandas as pd
from pandas.core.dtypes.common import (
    is_datetime64_dtype,
    is_string_dtype,
)
import pytest

from howso.engine import Trainee
from howso.utilities import infer_feature_attributes
from howso.utilities.features import FeatureSerializer, FeatureType
from howso.utilities.internals import sanitize_for_json
from howso.utilities.tests import has_locales
from howso.utilities.utilities import is_null_value, LocaleOverride

cwd = Path(__file__).parent.parent.parent
monk_path = Path(cwd, "utilities", "tests", "data", "monk1.csv")

PANDAS_3 = Version(pd.__version__).major >= 3

COLUMN_CONTAINERS = {
    "list": list,
    "ndarray": np.array,
    "object_ndarray": lambda values: np.array(values, dtype=object),
    "series": pd.Series,
    "object_series": lambda values: pd.Series(values, dtype=object),
}
"""Ways a column of plain python values may reach the column formatter, keyed by test id."""


def _dtype_matches(actual: Any, expected: Any) -> bool:
    """Return whether `actual` is the expected dtype; the `pd.StringDtype` class matches any string dtype."""
    if expected is pd.StringDtype:
        return is_string_dtype(actual)
    return actual == expected


def _make_column(container: str, values: list[Any]) -> Any:
    """Make a column of `values` in the named container, skipping the test if the container can't hold them."""
    with warnings.catch_warnings():
        # pandas 2 clips ints beyond the int64 range mixed with negative ints, with only a RuntimeWarning
        warnings.simplefilter("error", RuntimeWarning)
        return COLUMN_CONTAINERS[container](values)


def _integer_feature(size: int | None = 8, *, unsigned: bool = False, **attributes: Any) -> dict[str, Any]:
    """Build the feature attributes of an integer feature."""
    original_type: dict[str, Any] = {"data_type": FeatureType.INTEGER.value}
    if size is not None:
        original_type["size"] = size
    if unsigned:
        original_type["unsigned"] = True
    return {"type": "continuous", "original_type": original_type, **attributes}


@pytest.mark.parametrize("data_format", ["pandas", "numpy"])
@pytest.mark.parametrize("data, original_type, should_warn", [
    ([datetime.datetime(2020, 10, 10, 10, 5,
                        tzinfo=ZoneInfo("US/Eastern"))],
     {"data_type": str(FeatureType.DATETIME), "timezone": "US/Eastern"}, False),
    ([datetime.datetime(2020, 10, 10, 10, 5, tzinfo=datetime.timezone(datetime.timedelta(minutes=-300)))],
     {"data_type": str(FeatureType.DATETIME)}, True),
    ([datetime.datetime.fromisoformat("2022-01-01")],
     {"data_type": str(FeatureType.DATE)}, False),
    ([datetime.datetime.fromisoformat("2022-01-01T10:00:00-05:00")],
     {"data_type": str(FeatureType.DATETIME)}, True),
    ([datetime.datetime(2022, 1, 1, 10, 0, 0, tzinfo=ZoneInfo("GMT"))],
     {"data_type": str(FeatureType.DATETIME), "timezone": "GMT"}, False),
    ([datetime.date.fromisoformat("2022-01-01")],
     {"data_type": str(FeatureType.DATE)}, False),
    ([datetime.timedelta(days=1, seconds=60)],
     {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"}, False),
    ([datetime.timedelta(microseconds=1000)],
     {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"}, False),
    pytest.param(
        [np.timedelta64(5, "Y")],
        {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"},
        False,
        marks=pytest.mark.skipif(PANDAS_3, reason="pandas 3 rejects ambiguous timedelta units"),
    ),
    pytest.param(
        [np.timedelta64(3, "M")],
        {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"},
        False,
        marks=pytest.mark.skipif(PANDAS_3, reason="pandas 3 rejects ambiguous timedelta units"),
    ),
    ([np.timedelta64(50, "W")],
     {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"}, False),
    ([np.timedelta64(10, "D")],
     {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"}, False),
    ([np.timedelta64(91, "D")],
     {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"}, False),
    ([np.timedelta64(10, "h"), np.timedelta64(10, "m")],
     {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"}, False),
    ([np.timedelta64(55, "m")],
     {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"}, False),
    ([np.timedelta64(60, "s")],
     {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"}, False),
    ([np.timedelta64(1000, "ms")],
     {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"}, False),
    ([np.timedelta64(1000, "us")],
     {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"}, False),
    ([np.timedelta64(1000, "ns")],
     {"data_type": str(FeatureType.TIMEDELTA), "unit": "seconds"}, False),
    ([100, 100000000000], {"data_type": str(FeatureType.INTEGER), "size": 8}, False),
    ([np.int8(125)], {"data_type": str(FeatureType.INTEGER), "size": 1}, False),
    ([np.int16(1000)], {"data_type": str(FeatureType.INTEGER), "size": 2}, False),
    ([np.int32(1000)], {"data_type": str(FeatureType.INTEGER), "size": 4}, False),
    ([np.int64(1000)], {"data_type": str(FeatureType.INTEGER), "size": 8}, False),
    ([5, None], {"data_type": str(FeatureType.NUMERIC), "size": 8}, False),
    ([5.5, None], {"data_type": str(FeatureType.NUMERIC), "size": 8}, False),
    ([5.5, 1000000.0], {"data_type": str(FeatureType.NUMERIC), "size": 8}, False),
    ([np.float16(1.5)], {"data_type": str(FeatureType.NUMERIC), "size": 2}, False),
    ([np.float32(10.5)], {"data_type": str(FeatureType.NUMERIC), "size": 4}, False),
    ([np.float64(100.5)], {"data_type": str(FeatureType.NUMERIC), "size": 8}, False),
    ([decimal.Decimal("1.1")], {"data_type": str(FeatureType.NUMERIC),
                                "format": "decimal"}, False),
    ([None, "test"],
     {"data_type": str(FeatureType.STRING)}, False),
    ([True, False], {"data_type": str(FeatureType.BOOLEAN)}, False),
    ([None, None], {"data_type": str(FeatureType.UNKNOWN)}, False),
    (["The quick brown fox jumped over the lazy dog."],
     {"data_type": FeatureType.TOKENIZABLE_STRING.value}, False),
])
def test_feature_deserialization(data_format, data, original_type, should_warn):
    """
    Test case serialization.

    Tests serialization of data from DataFrame/Numpy to JSON then back again, results
    in original data types.
    """
    action = "ignore" if should_warn else "error"
    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore", category=FutureWarning)
        warnings.simplefilter(action=action, append=True)
        columns = ["a"]
        df = pd.DataFrame(pd.Series(data, name="a"))
        if original_type["data_type"] == FeatureType.TOKENIZABLE_STRING.value:
            features = infer_feature_attributes(df, default_time_zone="UTC", text_features=["a"],
                                                enable_suggestions=False)
        else:
            features = infer_feature_attributes(df, default_time_zone="UTC", enable_suggestions=False)
        if data_format == "numpy":
            df_numpy = np.array(data)
            df_numpy = np.array([[value] for value in df_numpy])
            cases = FeatureSerializer.serialize(df_numpy, columns, features)
        else:
            cases = FeatureSerializer.serialize(df, columns, features)
        json_data = json.dumps(sanitize_for_json(cases))
        new_df = FeatureSerializer.deserialize(
            json.loads(json_data), columns, features)

        assert "original_type" in features["a"]
        assert features["a"]["original_type"] == original_type
        difference = df.compare(new_df)
        assert difference.empty


@pytest.mark.parametrize(("data", "expected_dtype", "original_type"), [
    # Integers
    ([[1], [2]], "int8", {"data_type": str(FeatureType.INTEGER), "size": 1}),
    ([[1], [2]], "uint8", {"data_type": str(FeatureType.INTEGER), "size": 1, "unsigned": True}),
    ([[1], [None], [2]], "Int64", {"data_type": str(FeatureType.INTEGER), "size": 8}),
    ([[1], [float("nan")], [2]], "Int16", {"data_type": str(FeatureType.INTEGER), "size": 2}),
    ([[10.5], [None], [5.0]], "Int64", {"data_type": str(FeatureType.INTEGER), "size": 8}),
    ([[10.5], [float("nan")], [5.0]], "Int32", {"data_type": str(FeatureType.INTEGER), "size": 4}),
    ([["1.2"], [None], ["3.3"]], "Int64", {"data_type": str(FeatureType.INTEGER), "size": 8}),
    ([["1.2"], ["1"], ["3.3"]], "int64", {"data_type": str(FeatureType.INTEGER), "size": 8}),
    ([["1.2"], [float("nan")], ["3.3"]], "Int32", {"data_type": str(FeatureType.INTEGER), "size": 4}),
    ([["1.2"], [float("nan")], ["3.3"]], "UInt32",
     {"data_type": str(FeatureType.INTEGER), "size": 4, "unsigned": True}),
    ([["1"], [None], ["3"]], "Int64", {"data_type": str(FeatureType.INTEGER), "size": 8}),
    ([["1"], [float("nan")], ["3"]], "Int32", {"data_type": str(FeatureType.INTEGER), "size": 4}),
    # Floats
    ([[1], [2], [3]], "float64", {"data_type": str(FeatureType.NUMERIC), "size": 8}),
    ([[1.5], [float("nan")], [None], [float("inf")], [3.0]], "float64",
     {"data_type": str(FeatureType.NUMERIC), "size": 8}),
    ([["1"], ["nan"], ["3"]], "float32", {"data_type": str(FeatureType.NUMERIC), "size": 4}),
    ([["1.5"], [float("nan")], [float("inf")], ["3.3"]], "float128",
     {"data_type": str(FeatureType.NUMERIC), "size": 16}),
    ([["1.5"], ["NaN"], [None], ["3.3"]], "object", {"data_type": str(FeatureType.NUMERIC), "format": "decimal"}),
])
def test_feature_deserialization_number_conversions(
    data: list[Any],
    expected_dtype: str,
    original_type: dict[str, str],
):
    """Test the deserialization of number conversions."""
    if expected_dtype in ["longdouble", "float128", "float256"] and not hasattr(np, expected_dtype):
        pytest.skip("Unsupported platform")

    # No warnings should be raised
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        features = {"a": {"type": "continuous", "original_type": original_type}}
        df = FeatureSerializer.deserialize(data, list(features), features)
        assert not df.empty
        dtype = df["a"].dtype
        if "size" in original_type:
            assert dtype.itemsize == original_type["size"]
        assert dtype == expected_dtype


@pytest.mark.parametrize("data_format", ["pandas", "numpy"])
@pytest.mark.parametrize(("data", "dt_format", "valid_dtype", "expected_data", "default_tz", "should_warn"), [
    (
        [datetime.datetime(2020, 10, 25, 10, 5, tzinfo=ZoneInfo("US/Eastern"))],
        "%Y-%m-%dT%H:%M:%S%z", lambda dtype: isinstance(dtype, pd.DatetimeTZDtype),
        [datetime.datetime(2020, 10, 25, 10, 5, tzinfo=ZoneInfo("US/Eastern"))], None, False,
    ),
    (
        [datetime.datetime(2020, 10, 25, 10, 5, tzinfo=ZoneInfo("US/Eastern"))],
        "%Y-%m-%dT%H:%M:%S", lambda dtype: isinstance(dtype, pd.DatetimeTZDtype),
        [datetime.datetime(2020, 10, 25, 10, 5, tzinfo=ZoneInfo("US/Eastern"))], None, False,
    ),
    (
        [datetime.datetime(2020, 10, 25, 10, 5, tzinfo=ZoneInfo("UTC"))],
        "%Y-%m-%dT%H:%M:%S", lambda dtype: isinstance(dtype, pd.DatetimeTZDtype),
        [datetime.datetime(2020, 10, 25, 10, 5, tzinfo=ZoneInfo("UTC"))], None, False,
    ),
    (
        [datetime.datetime(2020, 10, 25, 10, 5, tzinfo=datetime.timezone(datetime.timedelta(minutes=-300)))],
        "%Y-%m-%dT%H:%M:%S%z", lambda dtype: isinstance(dtype, pd.DatetimeTZDtype),
        [datetime.datetime(2020, 10, 25, 10, 5, tzinfo=datetime.timezone(datetime.timedelta(minutes=-300)))], None, True,
    ),
    (
        [datetime.datetime(2020, 10, 25, 10, 5, tzinfo=datetime.timezone(datetime.timedelta(minutes=-300)))],
        "%Y-%m-%dT%I:%M:%S %p", lambda dtype: is_datetime64_dtype(dtype),
        [datetime.datetime(2020, 10, 25, 10, 5)], None, True,
    ),
    (
        [datetime.datetime.fromisoformat("2022-01-25")],
        "%d/%m/%Y %H:%M:%S", lambda dtype: is_datetime64_dtype(dtype),
        [datetime.datetime.fromisoformat("2022-01-25")], "GMT", False,
    ),
    (
        [datetime.date.fromisoformat("2022-01-25")],
        "%Y/%m/%d", lambda dtype: is_datetime64_dtype(dtype),
        [datetime.date.fromisoformat("2022-01-25")], None, True,
    ),
])
def test_date_feature_serialization(
    data_format,
    data,
    dt_format,
    valid_dtype,
    expected_data,
    default_tz,
    should_warn,
):
    """Test the serialization of date features."""
    action = "ignore" if should_warn else "error"
    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore", category=FutureWarning)
        warnings.simplefilter(action=action, append=True)
        columns = ["a"]
        df = pd.DataFrame(pd.Series(data, name="a"))
        features = infer_feature_attributes(df, default_time_zone=default_tz, enable_suggestions=False)
        features["a"]["date_time_format"] = dt_format
        if data_format == "numpy":
            df_numpy = np.array(data)
            df_numpy = np.array([[value] for value in df_numpy])
            cases = FeatureSerializer.serialize(df_numpy, columns, features)
        else:
            cases = FeatureSerializer.serialize(df, columns, features)
        json_data = json.dumps(sanitize_for_json(cases))
        new_df = FeatureSerializer.deserialize(
            json.loads(json_data), columns, features)
        expected_df = pd.DataFrame(pd.Series(expected_data, name="a"))

        difference = expected_df.compare(new_df)
        assert valid_dtype(new_df["a"].dtype)
        assert difference.empty


@pytest.mark.skipif(not has_locales(["fr_FR.utf8", "fr_FR.iso88591"]), reason="Test locale: 'fr_FR' is not available")
@pytest.mark.parametrize("data_format", ["pandas", "numpy"])
@pytest.mark.parametrize(
    ("language_code", "encoding", "category", "dt_format", "valid_dtype", "data"), [
        (
            "fr_FR", "iso8859-1", locale.LC_ALL, "%a %d %B %Y %X",
            lambda dtype: isinstance(dtype, pd.DatetimeTZDtype),
            [datetime.datetime(2020, 11, 25, 10, 5, tzinfo=ZoneInfo("Europe/Paris"))],
        ),
        (
            "fr_FR", "iso8859-1", locale.LC_ALL, "%a %d %B %Y %X %z",
            lambda dtype: isinstance(dtype, pd.DatetimeTZDtype),
            [datetime.datetime(2020, 11, 25, 10, 5, tzinfo=ZoneInfo("Europe/Paris"))],
        ),
        (
            "fr_FR", "utf-8", locale.LC_ALL, "%a %d %B %Y %X %z",
            lambda dtype: isinstance(dtype, pd.DatetimeTZDtype),
            [datetime.datetime(2020, 11, 25, 10, 5, tzinfo=ZoneInfo("Europe/Paris"))],
        ),
        (
            "fr_FR", None, locale.LC_ALL, "%a %d %B %Y %X",
            lambda dtype: isinstance(dtype, pd.DatetimeTZDtype),
            [datetime.datetime(2020, 11, 25, 10, 5)],
        ),
        (
            "fr_FR", None, locale.LC_ALL, "%a %d %B %Y %X",
            lambda dtype: isinstance(dtype, pd.DatetimeTZDtype),
            [datetime.date(2020, 11, 25)],
        ),
        (
            "fr_FR", "utf-8", locale.LC_ALL, "%a %d %B %Y %X",
            lambda dtype: is_string_dtype(dtype),
            ["mer. 25 novembre 2020 01:00:00"],
        ),
    ]
)
def test_date_locale_serialization(
    data_format,
    data,
    dt_format,
    language_code,
    encoding,
    valid_dtype,
    category
):
    """Test datetimes using alternate locales."""
    # No warnings should be raised
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with LocaleOverride(language_code=language_code, encoding=encoding,
                            category=category):
            columns = ["a"]
            df = pd.DataFrame(pd.Series(data, name="a"))
            features = infer_feature_attributes(df, enable_suggestions=False)
            features["a"]["date_time_format"] = dt_format
            features["a"]["locale"] = language_code
            if data_format == "numpy":
                df_numpy = np.array(data)
                df_numpy = np.array([[value] for value in df_numpy])
                cases = FeatureSerializer.serialize(df_numpy, columns, features)
            else:
                cases = FeatureSerializer.serialize(df, columns, features)

        # Deserialize outside locale override to test locale handling of
        # feature deserialize
        json_data = json.dumps(sanitize_for_json(cases))
        new_df = FeatureSerializer.deserialize(
            json.loads(json_data), columns, features)

        difference = df.compare(new_df)
        assert valid_dtype(new_df["a"].dtype)
        assert difference.empty


def test_boolean_features():
    """Test that binary nominal and boolean features result in a nearly equivalent output from HSE."""
    # Columns of all 0s and 1s will be nominal ints by default
    nominal_df = pd.read_csv(monk_path)
    boolean_df = nominal_df.copy()
    boolean_df["Has tie"] = boolean_df["Has tie"].astype("boolean")
    boolean_df["Is smiling"] = boolean_df["Is smiling"].astype("boolean")
    boolean_df["target"] = boolean_df["target"].astype("boolean")

    # Compute feature attributes
    nominal_attributes = infer_feature_attributes(nominal_df, enable_suggestions=False)
    boolean_attributes = infer_feature_attributes(boolean_df, enable_suggestions=False)

    # Ensure Pandas knows the boolean DataFrame has boolean types
    assert boolean_attributes["target"]["data_type"] == "boolean"

    # Train
    nominal_trainee = Trainee(features=nominal_attributes)
    nominal_trainee.train(nominal_df)

    boolean_trainee = Trainee(features=boolean_attributes)
    boolean_trainee.train(boolean_df)

    # Set action/context features
    action_features = ["target"]
    context_features = [col for col in nominal_df.columns if col not in action_features]

    # Set prediction stats/metrics
    prediction_stats = [
        "accuracy",
        "adjusted_smape",
        "smape",
        "mae",
        "mcc",
        "recall",
        "precision",
        "r2",
        "rmse",
        "spearman_coeff",
        "missing_value_accuracy",
    ]
    metrics = {
        "estimated_residual_lower_bound": True,
        "feature_full_residuals": True,
        "feature_robust_residuals": True,
        "feature_deviations": True,
        "feature_full_prediction_contributions": True,
        "feature_robust_prediction_contributions": True,
        "feature_full_accuracy_contributions": True,
        "feature_full_accuracy_contributions_permutation": True,
        "feature_robust_accuracy_contributions": True,
        "feature_robust_accuracy_contributions_permutation": True,
    }

    # Do a react for each data type
    nominal_react = nominal_trainee.react_aggregate(action_features=action_features,
                                                    feature_influences_action_feature="target",
                                                    context_features=context_features,
                                                    details={
                                                        "prediction_stats": True,
                                                        "selected_prediction_stats": prediction_stats,
                                                        **metrics,
                                                    })

    boolean_react = boolean_trainee.react_aggregate(action_features=action_features,
                                                    feature_influences_action_feature="target",
                                                    context_features=context_features,
                                                    details={
                                                        "prediction_stats": True,
                                                        "selected_prediction_stats": prediction_stats,
                                                        **metrics,
                                                    })

    # Compare metrics within a precision of 3 decimals
    for metric in nominal_react:
        pd.testing.assert_frame_equal(nominal_react[metric], boolean_react[metric], check_exact=False, rtol=3)


def test_feature_original_type_to_dtype():
    """Test deserialized feature dtypes given the original type including for derived time-series features."""
    df = pd.DataFrame(
        {
            # Define a time-series dataset for different combinations of feature type, data type and nullable
            "id": ["0", "0", "0", "1", "1", "1", "2", "2", "2", "3"],
            "time": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
            "a": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],  # continuous int
            "b": [0, 1, 2, None, 4, 5, 6, 7, None, 9],  # continuous int (Nullable)
            "c": [0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],  # continuous float
            "d": [0, 1.0, 2.0, float("nan"), 4.0, 5.0, 6.0, 7.0, float("nan"), 9],  # continuous float (NaN)
            "e": [0, 1.0, 2.0, None, 4.0, 5.0, 6.0, 7.0, None, 9],  # continuous float (Nullable)
            "f": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0],  # nominal int
            "g": [None, None, None, None, 1, 1, None, 1, 1, 2],  # nominal int (Nullable)
            "h": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],  # nominal str
            "i": ["0", "1", None, "3", "4", "5", "6", None, "8", "9"],  # nominal str (Nullable)
            "j": [True, True, False, True, True, False, False, False, False, True],  # nominal bool
            "k": [True, True, False, True, None, False, False, False, False, True],  # nominal bool (Nullable)
            "l": ["A", "B", "C", "C", "A", "B", "C", "A", "B", "B"],  # ordinal str
            "m": ["A", "B", "C", None, "A", "B", "C", "A", "B", "B"],  # ordinal str (Nullable)
            "n": [1, 2, 3, 2, 3, 1, 3, 1, 2, 2],  # ordinal int
            "o": [1, 2, 3, 2, 3, 1, None, 1, 2, 2],  # ordinal int (Nullable)
        }
    )
    # Correct inferred dtypes
    df["b"] = df["b"].astype("Int64")
    df["g"] = df["g"].astype("Int64")
    df["o"] = df["o"].astype("Int64")

    # Define the expected attribute types per feature
    expected_attributes = {
        # feature type, pandas dtype, original_type.data_type
        "id": {"type": "nominal", "dtype": pd.StringDtype, "otype": "string"},
        "time": {"type": "continuous", "dtype": "int", "otype": "integer"},
        "a": {"type": "continuous", "dtype": "int", "otype": "integer"},
        "b": {"type": "continuous", "dtype": "Int64", "otype": "integer", "nullable": True},
        "c": {"type": "continuous", "dtype": "float", "otype": "numeric"},
        "d": {"type": "continuous", "dtype": "float", "otype": "numeric", "nullable": True},
        "e": {"type": "continuous", "dtype": "float", "otype": "numeric", "nullable": True},
        "f": {"type": "nominal", "dtype": "int", "otype": "integer"},
        "g": {"type": "nominal", "dtype": "Int64", "otype": "integer", "nullable": True},
        "h": {"type": "nominal", "dtype": pd.StringDtype, "otype": "string"},
        "i": {"type": "nominal", "dtype": pd.StringDtype, "otype": "string", "nullable": True},
        "j": {"type": "nominal", "dtype": "bool", "otype": "boolean"},
        "k": {"type": "nominal", "dtype": "boolean", "otype": "boolean", "nullable": True},
        "l": {"type": "ordinal", "dtype": pd.StringDtype, "otype": "string"},
        "m": {"type": "ordinal", "dtype": pd.StringDtype, "otype": "string", "nullable": True},
        "n": {"type": "ordinal", "dtype": "int", "otype": "integer"},
        "o": {"type": "ordinal", "dtype": "Int64", "otype": "integer", "nullable": True},
        # Time series features
        ".reverse_series_index": {"type": "continuous", "dtype": "int", "otype": "integer"},
        ".series_index": {"type": "continuous", "dtype": "int", "otype": "integer"},
        ".synchronous_counter": {"type": "continuous", "dtype": "int", "otype": "integer"},
        ".synchronous_counter_lag_1": {"type": "continuous", "dtype": "Int64", "otype": "integer", "nullable": True},
        ".time_to_horizon": {"type": "continuous", "dtype": "float", "otype": "numeric"},
    }

    features = infer_feature_attributes(
        df,
        enable_suggestions=False,
        id_feature_name="id",
        time_feature_name="time",
        types={"nominal": ["f", "g"]},
        num_lags=2,
        ordinal_feature_values={
            "l": ["A", "B", "C"],
            "m": ["A", "B", "C"],
            "n": [1, 2, 3],
            "o": [1, 2, 3],
        },
    )
    trainee = Trainee("test", features=features, overwrite_existing=True)
    trainee.train(df)

    re_derived = re.compile(r"\.([^.]+)_(?:delta|rate|lag)_(\d+)")
    cases = trainee.get_cases()

    for name, attributes in trainee.features.items():
        if not name.startswith(".synchronous_counter") and (matches := re_derived.match(name)):
            # Define expected types for lag/delta/rate
            nullable = True
            if "_lag_" in name:
                # lags use parent type, except integer/bool should always be nullable
                expected = dict(expected_attributes[matches[1]])
                if expected["dtype"] == "int":
                    expected["dtype"] = "Int64"
                elif expected["dtype"] == "bool":
                    expected["dtype"] = "boolean"  # nullable bool
            else:
                # delta/rate should be numeric
                expected = {"type": "continuous", "dtype": "float", "otype": "numeric"}
        else:
            expected = dict(expected_attributes[name])
            nullable = expected.get("nullable")

        # Validate expected feature type
        assert attributes["type"] == expected["type"], f"{name} type: {attributes['type']} != {expected['type']}"

        # Validate expected original type
        assert "original_type" in attributes
        otype = attributes["original_type"]["data_type"]
        expected_otype = expected["otype"]
        assert otype == expected_otype, f"{name} original type: {otype} != {expected_otype}"

        # Validate expected dtypes given all cases or filtered cases
        expected_dtype = expected["dtype"]
        case_dtype = cases[name].dtype
        assert _dtype_matches(case_dtype, expected_dtype), f"{name} dtype: {case_dtype} != {expected_dtype}"

        filtered_cases = trainee.get_cases(features=[name], condition={name: None})
        if nullable:
            dtype = filtered_cases[name].dtype
            assert _dtype_matches(dtype, expected_dtype), f"{name} dtype: {dtype} != {expected_dtype}"
        else:
            assert len(filtered_cases) == 0, f"{name}: found unexpected null cases"


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
@pytest.mark.parametrize(("values", "feature", "expected"), [
    # Integers without nulls use the plain numpy dtype for the original size
    pytest.param([1, 2, 3], _integer_feature(8), pd.Series([1, 2, 3], dtype="int64"), id="int64"),
    pytest.param([1, -2, 3], _integer_feature(1), pd.Series([1, -2, 3], dtype="int8"), id="int8"),
    pytest.param([-128, 127], _integer_feature(1), pd.Series([-128, 127], dtype="int8"), id="int8_limits"),
    pytest.param([1, 2, 3], _integer_feature(2, unsigned=True), pd.Series([1, 2, 3], dtype="uint16"), id="uint16"),
    pytest.param([0, 255], _integer_feature(1, unsigned=True), pd.Series([0, 255], dtype="uint8"),
                 id="uint8_limits"),
    pytest.param([], _integer_feature(4), pd.Series([], dtype="int32"), id="empty"),
    # Nulls of any kind become NA in the nullable dtype, never 0
    pytest.param([1, None, 3], _integer_feature(4), pd.Series([1, pd.NA, 3], dtype="Int32"), id="none"),
    pytest.param([1.0, float("nan"), 3.0], _integer_feature(2), pd.Series([1, pd.NA, 3], dtype="Int16"), id="nan"),
    pytest.param([pd.NA, 5], _integer_feature(8), pd.Series([pd.NA, 5], dtype="Int64"), id="pd_na"),
    pytest.param([1, None, 3], _integer_feature(4, unsigned=True), pd.Series([1, pd.NA, 3], dtype="UInt32"),
                 id="none_unsigned"),
    pytest.param([0, None, 0, float("nan")], _integer_feature(1), pd.Series([0, pd.NA, 0, pd.NA], dtype="Int8"),
                 id="zeros_with_nulls"),
    pytest.param([None, None], _integer_feature(4), pd.Series([pd.NA, pd.NA], dtype="Int32"), id="all_null"),
    pytest.param([1, 2, 3], _integer_feature(4, bounds={"null_observed": True}),
                 pd.Series([1, 2, 3], dtype="Int32"), id="null_observed"),
    # Floats are truncated toward zero
    pytest.param([1.0, 2.0], _integer_feature(8), pd.Series([1, 2], dtype="int64"), id="whole_floats"),
    pytest.param([1.9, 2.5, 3.0], _integer_feature(8), pd.Series([1, 2, 3], dtype="int64"), id="fractional_floats"),
    pytest.param([1.9, None, 3.5], _integer_feature(4), pd.Series([1, pd.NA, 3], dtype="Int32"),
                 id="fractional_floats_with_null"),
    pytest.param([-1.9, -0.5, 2.5], _integer_feature(8), pd.Series([-1, 0, 2], dtype="int64"),
                 id="negative_fractional_floats"),
    # Strings are parsed
    pytest.param(["1", "2", "3"], _integer_feature(8), pd.Series([1, 2, 3], dtype="int64"), id="strings"),
    pytest.param(["-5", "6"], _integer_feature(2), pd.Series([-5, 6], dtype="int16"), id="negative_strings"),
    pytest.param(["1", None, "3"], _integer_feature(2), pd.Series([1, pd.NA, 3], dtype="Int16"),
                 id="strings_with_null"),
    pytest.param(["1.7", "2", None], _integer_feature(8), pd.Series([1, 2, pd.NA], dtype="Int64"),
                 id="float_strings_with_null"),
    pytest.param([1, "2", 3.5, None], _integer_feature(8), pd.Series([1, 2, 3, pd.NA], dtype="Int64"),
                 id="mixed_objects"),
    # Scientific notation strings are parsed and truncated like any other float
    pytest.param(["1e3", "2.5e1", "-4E2"], _integer_feature(4), pd.Series([1000, 25, -400], dtype="int32"),
                 id="scientific_strings"),
    pytest.param(["1e3", None, "1.9e0"], _integer_feature(2, unsigned=True),
                 pd.Series([1000, pd.NA, 1], dtype="UInt16"), id="scientific_strings_unsigned_with_null"),
    pytest.param(["1e18", "-1e18"], _integer_feature(8), pd.Series([10**18, -(10**18)], dtype="int64"),
                 id="scientific_strings_int64"),
    pytest.param([1, "1e3", None], _integer_feature(8), pd.Series([1, 1000, pd.NA], dtype="Int64"),
                 id="scientific_mixed_objects"),
    # Values at the limits of each dtype are kept exactly, never wrapped or clipped
    pytest.param([-128, None, 127], _integer_feature(1), pd.Series([-128, pd.NA, 127], dtype="Int8"),
                 id="Int8_limits"),
    pytest.param([-32768, 32767], _integer_feature(2), pd.Series([-32768, 32767], dtype="int16"),
                 id="int16_limits"),
    pytest.param([-32768, None, 32767], _integer_feature(2), pd.Series([-32768, pd.NA, 32767], dtype="Int16"),
                 id="Int16_limits"),
    pytest.param([-(2**31), 2**31 - 1], _integer_feature(4), pd.Series([-(2**31), 2**31 - 1], dtype="int32"),
                 id="int32_limits"),
    pytest.param([-(2**31), None, 2**31 - 1], _integer_feature(4),
                 pd.Series([-(2**31), pd.NA, 2**31 - 1], dtype="Int32"), id="Int32_limits"),
    pytest.param([255, None, 0], _integer_feature(1, unsigned=True), pd.Series([255, pd.NA, 0], dtype="UInt8"),
                 id="UInt8_limits"),
    pytest.param([0, 65535], _integer_feature(2, unsigned=True), pd.Series([0, 65535], dtype="uint16"),
                 id="uint16_limits"),
    pytest.param([0, None, 65535], _integer_feature(2, unsigned=True), pd.Series([0, pd.NA, 65535], dtype="UInt16"),
                 id="UInt16_limits"),
    pytest.param([0, 2**32 - 1], _integer_feature(4, unsigned=True), pd.Series([0, 2**32 - 1], dtype="uint32"),
                 id="uint32_limits"),
    pytest.param([0, None, 2**32 - 1], _integer_feature(4, unsigned=True),
                 pd.Series([0, pd.NA, 2**32 - 1], dtype="UInt32"), id="UInt32_limits"),
    pytest.param([4294967295.0, 0.0], _integer_feature(4, unsigned=True),
                 pd.Series([4294967295, 0], dtype="uint32"), id="uint32_limits_floats"),
    pytest.param([0.9, None, 255.9], _integer_feature(1, unsigned=True), pd.Series([0, pd.NA, 255], dtype="UInt8"),
                 id="UInt8_fractional_floats"),
    pytest.param(["65535", None, "0"], _integer_feature(2, unsigned=True),
                 pd.Series([65535, pd.NA, 0], dtype="UInt16"), id="UInt16_limits_strings"),
    # Unsupported or missing sizes fall back to 64 bits
    pytest.param([1, 2], _integer_feature(None), pd.Series([1, 2], dtype="int64"), id="no_size"),
    pytest.param([1, 2], _integer_feature(3), pd.Series([1, 2], dtype="int64"), id="size_3"),
    pytest.param([1, 2], _integer_feature(16), pd.Series([1, 2], dtype="int64"), id="size_16"),
    # Unique and int-id features are always 64 bits
    pytest.param([1, 2], _integer_feature(1, subtype="int-id"), pd.Series([1, 2], dtype="int64"), id="int_id"),
    pytest.param([1, None], _integer_feature(2, unique=True), pd.Series([1, pd.NA], dtype="Int64"), id="unique"),
])
def test_format_integer_column(container: str, values: list[Any], feature: dict[str, Any], expected: pd.Series):
    """Test integer columns are formatted to the integer dtype of the feature, whatever container holds them."""
    column = _make_column(container, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature)
    assert isinstance(result, pd.Series)
    pd.testing.assert_series_equal(result, expected)


@pytest.mark.parametrize(("column", "feature", "expected"), [
    pytest.param(np.array([1.9, np.nan, 3.0]), _integer_feature(4), pd.Series([1, pd.NA, 3], dtype="Int32"),
                 id="float64_ndarray"),
    pytest.param(np.array([1.5, np.nan], dtype=np.float32), _integer_feature(2), pd.Series([1, pd.NA], dtype="Int16"),
                 id="float32_ndarray"),
    pytest.param(np.array([1, 2], dtype=np.int16), _integer_feature(8), pd.Series([1, 2], dtype="int64"),
                 id="int16_ndarray"),
    pytest.param(np.array([1000, 2], dtype=np.int64), _integer_feature(2), pd.Series([1000, 2], dtype="int16"),
                 id="int64_ndarray"),
    pytest.param(np.array([2**63 + 1, 1], dtype=np.uint64), _integer_feature(8, unsigned=True),
                 pd.Series([2**63 + 1, 1], dtype="uint64"), id="uint64_ndarray"),
    pytest.param(np.array([np.uint64(2**63 + 1), None], dtype=object), _integer_feature(8, unsigned=True),
                 pd.Series([2**63 + 1, pd.NA], dtype="UInt64"), id="uint64_scalar_object_ndarray"),
    pytest.param(np.array([1, 2], dtype=np.uint8), _integer_feature(1, unsigned=True),
                 pd.Series([1, 2], dtype="uint8"), id="uint8_ndarray"),
    pytest.param(pd.array([1.5, None], dtype="Float64"), _integer_feature(8), pd.Series([1, pd.NA], dtype="Int64"),
                 id="Float64_array"),
    pytest.param(pd.array([None, 7], dtype="Int64"), _integer_feature(2), pd.Series([pd.NA, 7], dtype="Int16"),
                 id="Int64_array"),
    pytest.param(pd.array(["1", None], dtype="string"), _integer_feature(8), pd.Series([1, pd.NA], dtype="Int64"),
                 id="string_array"),
    pytest.param(pd.Series([np.nan, 2.0], dtype="float32"), _integer_feature(4),
                 pd.Series([pd.NA, 2], dtype="Int32"), id="float32_series"),
    pytest.param(pd.Series([1, 2], dtype="int8"), _integer_feature(8), pd.Series([1, 2], dtype="int64"),
                 id="int8_series"),
    pytest.param(pd.Series([1, 2], dtype="Int64"), _integer_feature(8), pd.Series([1, 2], dtype="int64"),
                 id="Int64_series_without_nulls"),
    pytest.param(pd.Series([None, 1], dtype="UInt8"), _integer_feature(1, unsigned=True),
                 pd.Series([pd.NA, 1], dtype="UInt8"), id="UInt8_series"),
    pytest.param(pd.Series(["5", None], dtype="string"), _integer_feature(8), pd.Series([5, pd.NA], dtype="Int64"),
                 id="string_series"),
    pytest.param(np.array([-(2**63), 2**63 - 1]), _integer_feature(8),
                 pd.Series([-(2**63), 2**63 - 1], dtype="int64"), id="int64_limits_ndarray"),
    pytest.param(pd.Series([2**53 + 1, -(2**53 + 1)]), _integer_feature(8),
                 pd.Series([2**53 + 1, -(2**53 + 1)], dtype="int64"), id="int64_series_beyond_float"),
    pytest.param(pd.Series([2**53 + 1, None], dtype="Int64"), _integer_feature(8),
                 pd.Series([2**53 + 1, pd.NA], dtype="Int64"), id="Int64_series_beyond_float_with_null"),
    pytest.param(pd.array([2**64 - 1, None], dtype="UInt64"), _integer_feature(8, unsigned=True),
                 pd.Series([2**64 - 1, pd.NA], dtype="UInt64"), id="UInt64_array_limit_with_null"),
    pytest.param(pd.Series([2**62 + 1, 7], dtype="uint64"), _integer_feature(8, unsigned=True, unique=True),
                 pd.Series([2**62 + 1, 7], dtype="uint64"), id="uint64_series_unique"),
])
def test_format_integer_column_typed_inputs(column: Any, feature: dict[str, Any], expected: pd.Series):
    """Test integer columns given as typed arrays and Series, nulls become NA and never 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature)
    pd.testing.assert_series_equal(result, expected)


INVALID_INTEGER_COLUMNS = [
    pytest.param([-1, 2, 3], _integer_feature(8, unsigned=True), id="unsigned_negative"),
    pytest.param([1, None, -5], _integer_feature(4, unsigned=True), id="unsigned_negative_with_null"),
    pytest.param([-1.5, 2.0], _integer_feature(8, unsigned=True), id="unsigned_negative_float"),
    pytest.param(["-3", "4"], _integer_feature(2, unsigned=True), id="unsigned_negative_string"),
    pytest.param([1.0, float("inf")], _integer_feature(8), id="infinity"),
    pytest.param([1.0, -float("inf"), None], _integer_feature(4), id="negative_infinity_with_null"),
    pytest.param([float("nan"), float("inf")], _integer_feature(8), id="infinity_with_nan"),
    pytest.param([float("inf")], _integer_feature(8, unsigned=True), id="unsigned_infinity"),
    pytest.param(["1", "inf"], _integer_feature(8), id="infinity_string"),
    pytest.param(["1", "abc"], _integer_feature(8), id="unparsable_string"),
    pytest.param([128], _integer_feature(1), id="int8_above"),
    pytest.param([-129, None], _integer_feature(1), id="Int8_below"),
    pytest.param([256, None], _integer_feature(1, unsigned=True), id="UInt8_above"),
    pytest.param([2**31], _integer_feature(4), id="int32_above"),
    pytest.param([2**32], _integer_feature(4, unsigned=True), id="uint32_above"),
    pytest.param(["70000"], _integer_feature(2), id="int16_string_above"),
    pytest.param(["1e5", None], _integer_feature(2, unsigned=True), id="UInt16_scientific_string_above"),
    pytest.param([65536.0], _integer_feature(2, unsigned=True), id="uint16_float_above"),
    pytest.param([2**63], _integer_feature(8), id="int64_above"),
    pytest.param([-(2**63) - 1, 5], _integer_feature(8), id="int64_below"),
    # The float max, used to mean infinity by engine, is far outside every integer dtype
    pytest.param([1, sys.float_info.max], _integer_feature(8), id="int64_float_max"),
    pytest.param([1, None, -sys.float_info.max], _integer_feature(8), id="Int64_negative_float_max"),
    pytest.param([sys.float_info.max, None], _integer_feature(8, unsigned=True), id="UInt64_float_max"),
    # Values a float holds exactly, outside the range even when mixed with others in range
    pytest.param([-1, 2**63], _integer_feature(8), id="int64_negative_and_above"),
    pytest.param([-1, 2**63, None], _integer_feature(8, unsigned=True), id="UInt64_negative_and_above_with_null"),
    pytest.param([2**64, None], _integer_feature(8, unsigned=True), id="UInt64_above"),
]
"""Integer columns with values that cannot be formatted, as (values, feature)."""


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
@pytest.mark.parametrize(("values", "feature"), INVALID_INTEGER_COLUMNS)
def test_format_integer_column_raises(container: str, values: list[Any], feature: dict[str, Any]):
    """Test the integer formatter raises for negative unsigned, infinite, or unparsable values."""
    column = _make_column(container, values)
    with pytest.raises((ValueError, OverflowError, TypeError)):
        FeatureSerializer._format_integer_column(column, feature, name="a")


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
@pytest.mark.parametrize(("values", "feature"), INVALID_INTEGER_COLUMNS)
def test_format_integer_column_fallback(container: str, values: list[Any], feature: dict[str, Any]):
    """Test integer columns that cannot be formatted keep their values; infinities and nulls never become 0."""
    column = _make_column(container, values)
    with pytest.warns(UserWarning, match='Unable to format integer column "a"'):
        result = FeatureSerializer.format_column(column, feature, name="a")
    assert isinstance(result, pd.Series)
    assert result.name == "a"
    assert len(result) == len(values)
    for actual, original in zip(result, values, strict=True):
        if is_null_value(original):
            assert is_null_value(actual)
        else:
            assert actual == original


@pytest.mark.parametrize("make_column", [
    pytest.param(lambda: np.array([1.9, np.nan, -2.5]), id="ndarray"),
    pytest.param(lambda: pd.array([1.9, None, -2.5], dtype="Float64"), id="extension_array"),
    pytest.param(lambda: pd.Series([1.9, np.nan, -2.5]), id="series"),
    pytest.param(lambda: pd.Series(["1.9", None, "-2.5"], dtype=object), id="object_series"),
])
def test_format_integer_column_does_not_modify_input(make_column: Callable[[], Any]):
    """Test formatting an integer column leaves the given array or Series unchanged."""
    column = make_column()
    FeatureSerializer.format_column(column, _integer_feature(8))
    expected = make_column()
    if isinstance(column, pd.Series):
        pd.testing.assert_series_equal(column, expected)
    elif isinstance(column, np.ndarray):
        np.testing.assert_array_equal(column, expected)
    else:
        pd.testing.assert_extension_array_equal(column, expected)


def test_format_integer_column_index_and_name():
    """Test the index and name are applied to integer columns by position, never aligned."""
    feature = _integer_feature(8)
    index = pd.Index([10, 20, 30])
    result = FeatureSerializer.format_column([1, None, 3], feature, index=index, name="a")
    pd.testing.assert_series_equal(result, pd.Series([1, pd.NA, 3], index=index, name="a", dtype="Int64"))

    # A Series keeps its own index and name by default
    column = pd.Series([1.5, None, 3.0], index=["x", "y", "z"], name="b")
    result = FeatureSerializer.format_column(column, feature)
    pd.testing.assert_series_equal(result, pd.Series([1, pd.NA, 3], index=["x", "y", "z"], name="b", dtype="Int64"))

    # An explicit index replaces the Series index by position
    index = pd.Index(["z", "y", "x"])
    result = FeatureSerializer.format_column(column, feature, index=index, name="c")
    pd.testing.assert_series_equal(result, pd.Series([1, pd.NA, 3], index=index, name="c", dtype="Int64"))


# 2**53 + 1 is the first int a float rounds (to 2**53)
@pytest.mark.parametrize(("values", "feature", "expected"), [
    pytest.param([2**53 + 1, -(2**53 + 1)], _integer_feature(8),
                 pd.Series([2**53 + 1, -(2**53 + 1)], dtype="int64"), id="int64_beyond_float"),
    pytest.param([1234567890123456789, None], _integer_feature(1, unique=True),
                 pd.Series([1234567890123456789, pd.NA], dtype="Int64"), id="Int64_id_with_null"),
    pytest.param([-(2**63), 2**63 - 1], _integer_feature(8),
                 pd.Series([-(2**63), 2**63 - 1], dtype="int64"), id="int64_limits"),
    pytest.param([0, 2**64 - 1], _integer_feature(8, unsigned=True),
                 pd.Series([0, 2**64 - 1], dtype="uint64"), id="uint64_limits"),
    pytest.param([2**64 - 1, None, 0], _integer_feature(8, unsigned=True),
                 pd.Series([2**64 - 1, pd.NA, 0], dtype="UInt64"), id="UInt64_limits_with_null"),
    pytest.param(["9007199254740993", None], _integer_feature(8),
                 pd.Series([2**53 + 1, pd.NA], dtype="Int64"), id="digit_strings"),
    # Other values in the same column are still truncated toward zero
    pytest.param([2**53 + 1, 1.9, -1.9, "2.5", "1e3", None], _integer_feature(8),
                 pd.Series([2**53 + 1, 1, -1, 2, 1000, pd.NA], dtype="Int64"), id="mixed_objects"),
])
def test_format_integer_column_exact_parsed_ints(values: list[Any], feature: dict[str, Any], expected: pd.Series):
    """Test ints and digit strings of a list or object Series beyond what a float holds are kept exactly."""
    column = _make_column("list", values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature)
    pd.testing.assert_series_equal(result, expected)


def test_format_integer_column_exact_string_series():
    """Test digit strings of a string Series beyond what a float holds are kept exactly."""
    column = pd.Series(["9007199254740993", None], dtype="string")
    result = FeatureSerializer.format_column(column, _integer_feature(8))
    pd.testing.assert_series_equal(result, pd.Series([2**53 + 1, pd.NA], dtype="Int64"))


@pytest.mark.parametrize("feature", [
    pytest.param(_integer_feature(8), id="int64"),
    pytest.param(_integer_feature(8, bounds={"null_observed": True}), id="Int64"),
    pytest.param(_integer_feature(4), id="int32"),
])
@pytest.mark.parametrize("make_column", [
    pytest.param(lambda: pd.Series([1.9, 2.0, -2.5]), id="float64_series"),
    pytest.param(lambda: pd.Series([1.9, 2.0, -2.5], dtype="Float64"), id="Float64_series"),
    pytest.param(lambda: pd.Series([1.5, 2.5, -2.5], dtype="float32"), id="float32_series"),
    pytest.param(lambda: np.array([1.9, 2.0, -2.5]), id="float64_ndarray"),
])
def test_format_integer_column_never_reuses_input(make_column: Callable[[], Any], feature: dict[str, Any]):
    """Test the ints are never written over the floats of a given array or Series, only over parsed ones."""
    column = make_column()
    result = FeatureSerializer.format_column(column, feature)
    assert not np.shares_memory(np.asarray(column), np.asarray(result, dtype=result.dtype.name.lower()))
    expected = make_column()
    if isinstance(column, pd.Series):
        pd.testing.assert_series_equal(column, expected)
    else:
        np.testing.assert_array_equal(column, expected)


def test_deserialize_integer_json_cases():
    """Test integer cases deserialized from JSON keep their values, and JSON nulls become NA rather than 0."""
    features = {
        "a": _integer_feature(2),
        "b": _integer_feature(8, unsigned=True),
        "c": _integer_feature(8),
    }
    # The engine's numbers are 64-bit floats, so large ints are those a float holds exactly
    data = json.loads("[[1, 0, 4611686018427387904], [null, 9223372036854775808, null], [1e3, null, -1.9]]")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = FeatureSerializer.deserialize(data, list(features), features=features)
    expected = pd.DataFrame({
        "a": pd.Series([1, pd.NA, 1000], dtype="Int16"),
        "b": pd.Series([0, 2**63, pd.NA], dtype="UInt64"),
        "c": pd.Series([2**62, pd.NA, -1], dtype="Int64"),
    })
    pd.testing.assert_frame_equal(df, expected)


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
@pytest.mark.parametrize(("values", "nulls"), [
    pytest.param([json.dumps(["hello", "world"]), None, json.dumps(["goodbye"])], [False, True, False], id="strings"),
    pytest.param(np.array([["hello", "world"], None, ["goodbye"]], dtype=object), [False, True, False], id="array"),
    pytest.param([None, None], [True, True], id="all_null"),
    pytest.param([], [], id="empty"),
])
def test_format_tokenizable_string_column_dtype(container: str, values: list[Any], nulls: list[bool]):
    """Test tokenizable string columns have the string dtype."""
    feature = {"type": "continuous", "original_type": {"data_type": FeatureType.TOKENIZABLE_STRING.value}}
    column = _make_column(container, values)
    index = pd.RangeIndex(0, len(column))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature, name="a", index=index)
    assert pd.api.types.is_string_dtype(result.dtype)
    assert result.name == "a"
    assert result.index is index
    assert result.isna().tolist() == nulls
    assert all(isinstance(value, str) for value in result.dropna())
