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
    is_timedelta64_dtype,
)
import pytest

from howso.client.exceptions import HowsoError, HowsoWarning
from howso.engine import Trainee
from howso.utilities import infer_feature_attributes
from howso.utilities.features import (
    deserialize_cases,
    FeatureSerializer,
    FeatureType,
    format_column,
    format_dataframe,
    serialize_cases,
)
from howso.utilities.internals import sanitize_for_json
from howso.utilities.tests import has_locales
from howso.utilities.utilities import is_null_value, ISO_8601_FORMAT, LocaleOverride

cwd = Path(__file__).parent.parent.parent
monk_path = Path(cwd, "utilities", "tests", "data", "monk1.csv")

PANDAS_3 = Version(pd.__version__).major >= 3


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


def _feature(
    original_data_type: FeatureType | str,
    original_type_opts: dict[str, Any] | None = None,
    feature_type: str = "continuous",
    **attributes: Any,
) -> dict[str, Any]:
    """Build the feature attributes of a feature with the given original data type."""
    return {
        "type": feature_type,
        "original_type": {"data_type": str(original_data_type), **(original_type_opts or {})},
        **attributes,
    }


def _assert_values(result: pd.Series, expected: list[Any]) -> None:
    """Assert the values of `result` are `expected`, where a null of any kind matches a null of any kind."""
    actual = result.tolist()
    assert len(actual) == len(expected)
    for actual_value, expected_value in zip(actual, expected, strict=True):
        if is_null_value(expected_value):
            assert is_null_value(actual_value), f"{actual_value!r} is not null"
        else:
            assert not is_null_value(actual_value), f"{expected_value!r} became null"
            assert actual_value == expected_value



COLUMN_CONTAINERS = {
    "list": list,
    "ndarray": np.array,
    "object_ndarray": lambda values: np.array(values, dtype=object),
    "series": pd.Series,
    "object_series": lambda values: pd.Series(values, dtype=object),
}
"""Ways a column of plain python values may reach the column formatter, keyed by test id."""


COLUMN_SAMPLES: dict[FeatureType, tuple[list[Any], dict[str, Any], list[Any], Callable[[Any], bool]]] = {
    FeatureType.UNKNOWN: (
        ["a", None, 1],
        _feature(FeatureType.UNKNOWN),
        ["a", None, 1],
        pd.api.types.is_object_dtype,
    ),
    FeatureType.STRING: (
        ["a", None, "b"],
        _feature(FeatureType.STRING),
        ["a", None, "b"],
        is_string_dtype,
    ),
    FeatureType.TOKENIZABLE_STRING: (
        [json.dumps(["hello", "world"]), None, json.dumps(["goodbye"])],
        _feature(FeatureType.TOKENIZABLE_STRING),
        ["hello world", None, "goodbye"],
        is_string_dtype,
    ),
    FeatureType.NUMERIC: (
        [1.5, None, 3],
        _feature(FeatureType.NUMERIC, {"size": 4}),
        [1.5, None, 3.0],
        lambda dtype: dtype == "float32",
    ),
    FeatureType.INTEGER: (
        [1, None, 3],
        _feature(FeatureType.INTEGER, {"size": 2}),
        [1, None, 3],
        lambda dtype: dtype == "Int16",
    ),
    FeatureType.BOOLEAN: (
        [True, None, False],
        _feature(FeatureType.BOOLEAN),
        [True, None, False],
        lambda dtype: dtype == "boolean",
    ),
    FeatureType.DATETIME: (
        ["2020-01-02T03:04:05", None, "2021-06-07T08:09:10"],
        _feature(FeatureType.DATETIME, {"timezone": "UTC"}, date_time_format=ISO_8601_FORMAT),
        [pd.Timestamp("2020-01-02T03:04:05", tz="UTC"), None, pd.Timestamp("2021-06-07T08:09:10", tz="UTC")],
        lambda dtype: isinstance(dtype, pd.DatetimeTZDtype),
    ),
    FeatureType.DATE: (
        ["2020-01-02", None, "2021-06-07"],
        _feature(FeatureType.DATE, date_time_format="%Y-%m-%d"),
        [pd.Timestamp("2020-01-02"), None, pd.Timestamp("2021-06-07")],
        is_datetime64_dtype,
    ),
    FeatureType.TIME: (
        [3661, None, 0],
        _feature(FeatureType.TIME),
        [datetime.time(1, 1, 1), None, datetime.time(0, 0)],
        pd.api.types.is_object_dtype,
    ),
    FeatureType.TIMEDELTA: (
        [90, None, 0.5],
        _feature(FeatureType.TIMEDELTA, {"unit": "seconds"}),
        [pd.Timedelta(seconds=90), None, pd.Timedelta(milliseconds=500)],
        is_timedelta64_dtype,
    ),
    FeatureType.CONTAINER: (
        [json.dumps({"a": 1}), None, json.dumps([1, 2])],
        _feature(FeatureType.CONTAINER),
        [{"a": 1}, None, [1, 2]],
        pd.api.types.is_object_dtype,
    ),
}
"""
A sample column of every feature data type, as (serialized values, feature attributes, expected values,
expected dtype check). The values are those the engine returns for the type, each with a null in the middle.
"""

DATA_TYPE_PARAMS = [pytest.param(data_type, id=str(data_type)) for data_type in COLUMN_SAMPLES]
"""Pytest parameterize params for every FeatureType value."""


class _PipeTokenizer:
    """A tokenizer that splits and joins on the pipe character, to tell it apart from the default tokenizer."""

    def tokenize(self, text: str, **kwargs: Any) -> list[str]:
        """Split the text on pipes."""
        return text.split("|")

    def detokenize(self, tokens: list[str], **kwargs: Any) -> str:
        """Join the tokens with pipes."""
        return "|".join(tokens)


def test_module_functions():
    """Test the public functions serialize and deserialize like the serializer's methods."""
    features = SERIALIZE_FEATURES
    df = pd.DataFrame({"i": [1, 2], "f": [1.5, 2.5], "s": ["a", "b"]})
    cases = serialize_cases(df, None, features)
    assert cases == [[1, 1.5, "a"], [2, 2.5, "b"]]

    result = deserialize_cases(cases, df.columns.tolist(), features)
    assert result.columns.tolist() == ["i", "f", "s"]
    assert result["i"].dtype == "int64"
    assert result["f"].dtype == "float64"
    assert result.values.tolist() == df.values.tolist()

    formatted = format_dataframe(pd.DataFrame({"i": ["1", "2"]}), features)
    pd.testing.assert_series_equal(formatted["i"], pd.Series([1, 2], dtype="int64", name="i"))
    column = format_column(["1", "2"], features["i"], name="i")
    pd.testing.assert_series_equal(column, pd.Series([1, 2], dtype="int64", name="i"))


def test_feature_type_values():
    """Test the feature types are the original data type names used in feature attributes."""
    assert {str(data_type) for data_type in FeatureType} == {
        "object", "string", "tokenizable_string", "numeric", "integer", "boolean", "datetime", "date", "time",
        "timedelta", "container",
    }
    assert all(FeatureType(str(data_type)) is data_type for data_type in FeatureType)


@pytest.mark.parametrize("data_format", ["pandas", "numpy"])
@pytest.mark.parametrize(("data", "original_type", "should_warn"), [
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
def test_feature_deserialization(data_format: str, data: list[Any], original_type: dict[str, Any], should_warn: bool):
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
    with warnings.catch_warnings(category=HowsoWarning):
        warnings.simplefilter("ignore")  # ignore warning about analyze
        nominal_react = nominal_trainee.react_aggregate(
            action_features=action_features,
            feature_influences_action_feature="target",
            context_features=context_features,
            details={
                "prediction_stats": True,
                "selected_prediction_stats": prediction_stats,
                **metrics,
            },
        )
        boolean_react = boolean_trainee.react_aggregate(
            action_features=action_features,
            feature_influences_action_feature="target",
            context_features=context_features,
            details={
                "prediction_stats": True,
                "selected_prediction_stats": prediction_stats,
                **metrics,
            },
        )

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
    pytest.param([1, 2, 3], _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([1, 2, 3], dtype="int64"), id="int64"),
    pytest.param([1, -2, 3], _feature(FeatureType.INTEGER, {"size": 1}),
                 pd.Series([1, -2, 3], dtype="int8"), id="int8"),
    pytest.param([-128, 127], _feature(FeatureType.INTEGER, {"size": 1}),
                 pd.Series([-128, 127], dtype="int8"), id="int8_limits"),
    pytest.param([1, 2, 3], _feature(FeatureType.INTEGER, {"size": 2, "unsigned": True}),
                 pd.Series([1, 2, 3], dtype="uint16"), id="uint16"),
    pytest.param([0, 255],  _feature(FeatureType.INTEGER, {"size": 1, "unsigned": True}),
                 pd.Series([0, 255], dtype="uint8"), id="uint8_limits"),
    pytest.param([], _feature(FeatureType.INTEGER, {"size": 4}), pd.Series([], dtype="int32"), id="empty"),
    # Nulls of any kind become NA in the nullable dtype, never 0
    pytest.param([1, None, 3], _feature(FeatureType.INTEGER, {"size": 4}),
                 pd.Series([1, pd.NA, 3], dtype="Int32"), id="none"),
    pytest.param([1.0, float("nan"), 3.0], _feature(FeatureType.INTEGER, {"size": 2}),
                 pd.Series([1, pd.NA, 3], dtype="Int16"), id="nan"),
    pytest.param([pd.NA, 5], _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([pd.NA, 5], dtype="Int64"), id="pd_na"),
    pytest.param([1, None, 3], _feature(FeatureType.INTEGER, {"size": 4, "unsigned": True}),
                 pd.Series([1, pd.NA, 3], dtype="UInt32"), id="none_unsigned"),
    pytest.param([0, None, 0, float("nan")], _feature(FeatureType.INTEGER, {"size": 1}),
                 pd.Series([0, pd.NA, 0, pd.NA], dtype="Int8"), id="zeros_with_nulls"),
    pytest.param([None, None], _feature(FeatureType.INTEGER, {"size": 4}),
                 pd.Series([pd.NA, pd.NA], dtype="Int32"), id="all_null"),
    pytest.param([1, 2, 3], _feature(FeatureType.INTEGER, {"size": 4}, bounds={"null_observed": True}),
                 pd.Series([1, 2, 3], dtype="Int32"), id="null_observed"),
    # Floats are truncated toward zero
    pytest.param([1.0, 2.0], _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([1, 2], dtype="int64"), id="whole_floats"),
    pytest.param([1.9, 2.5, 3.0], _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([1, 2, 3], dtype="int64"), id="fractional_floats"),
    pytest.param([1.9, None, 3.5], _feature(FeatureType.INTEGER, {"size": 4}),
                 pd.Series([1, pd.NA, 3], dtype="Int32"), id="fractional_floats_with_null"),
    pytest.param([-1.9, -0.5, 2.5], _feature(FeatureType.INTEGER, {"size": 8}), pd.Series([-1, 0, 2], dtype="int64"),
                 id="negative_fractional_floats"),
    # Strings are parsed
    pytest.param(["1", "2", "3"], _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([1, 2, 3], dtype="int64"), id="strings"),
    pytest.param(["-5", "6"], _feature(FeatureType.INTEGER, {"size": 2}),
                 pd.Series([-5, 6], dtype="int16"), id="negative_strings"),
    pytest.param(["1", None, "3"], _feature(FeatureType.INTEGER, {"size": 2}),
                 pd.Series([1, pd.NA, 3], dtype="Int16"), id="strings_with_null"),
    pytest.param(["1.7", "2", None], _feature(FeatureType.INTEGER, {"size": 8}), pd.Series([1, 2, pd.NA], dtype="Int64"),
                 id="float_strings_with_null"),
    pytest.param([1, "2", 3.5, None], _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([1, 2, 3, pd.NA], dtype="Int64"), id="mixed_objects"),
    # Scientific notation strings are parsed and truncated like any other float
    pytest.param(["1e3", "2.5e1", "-4E2"], _feature(FeatureType.INTEGER, {"size": 4}),
                 pd.Series([1000, 25, -400], dtype="int32"), id="scientific_strings"),
    pytest.param(["1e3", None, "1.9e0"], _feature(FeatureType.INTEGER, {"size": 2, "unsigned": True}),
                 pd.Series([1000, pd.NA, 1], dtype="UInt16"), id="scientific_strings_unsigned_with_null"),
    pytest.param(["1e18", "-1e18"], _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([10**18, -(10**18)], dtype="int64"), id="scientific_strings_int64"),
    pytest.param([1, "1e3", None], _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([1, 1000, pd.NA], dtype="Int64"), id="scientific_mixed_objects"),
    # Values at the limits of each dtype are kept exactly, never wrapped or clipped
    pytest.param([-128, None, 127], _feature(FeatureType.INTEGER, {"size": 1}),
                 pd.Series([-128, pd.NA, 127], dtype="Int8"), id="Int8_limits"),
    pytest.param([-32768, 32767], _feature(FeatureType.INTEGER, {"size": 2}),
                 pd.Series([-32768, 32767], dtype="int16"), id="int16_limits"),
    pytest.param([-32768, None, 32767], _feature(FeatureType.INTEGER, {"size": 2}),
                 pd.Series([-32768, pd.NA, 32767], dtype="Int16"), id="Int16_limits"),
    pytest.param([-(2**31), 2**31 - 1], _feature(FeatureType.INTEGER, {"size": 4}),
                 pd.Series([-(2**31), 2**31 - 1], dtype="int32"), id="int32_limits"),
    pytest.param([-(2**31), None, 2**31 - 1], _feature(FeatureType.INTEGER, {"size": 4}),
                 pd.Series([-(2**31), pd.NA, 2**31 - 1], dtype="Int32"), id="Int32_limits"),
    pytest.param([255, None, 0], _feature(FeatureType.INTEGER, {"size": 1, "unsigned": True}),
                 pd.Series([255, pd.NA, 0], dtype="UInt8"), id="UInt8_limits"),
    pytest.param([0, 65535], _feature(FeatureType.INTEGER, {"size": 2, "unsigned": True}),
                 pd.Series([0, 65535], dtype="uint16"), id="uint16_limits"),
    pytest.param([0, None, 65535], _feature(FeatureType.INTEGER, {"size": 2, "unsigned": True}),
                 pd.Series([0, pd.NA, 65535], dtype="UInt16"), id="UInt16_limits"),
    pytest.param([0, 2**32 - 1], _feature(FeatureType.INTEGER, {"size": 4, "unsigned": True}),
                 pd.Series([0, 2**32 - 1], dtype="uint32"), id="uint32_limits"),
    pytest.param([0, None, 2**32 - 1], _feature(FeatureType.INTEGER, {"size": 4, "unsigned": True}),
                 pd.Series([0, pd.NA, 2**32 - 1], dtype="UInt32"), id="UInt32_limits"),
    pytest.param([4294967295.0, 0.0], _feature(FeatureType.INTEGER, {"size": 4, "unsigned": True}),
                 pd.Series([4294967295, 0], dtype="uint32"), id="uint32_limits_floats"),
    pytest.param([0.9, None, 255.9], _feature(FeatureType.INTEGER, {"size": 1, "unsigned": True}),
                 pd.Series([0, pd.NA, 255], dtype="UInt8"), id="UInt8_fractional_floats"),
    pytest.param(["65535", None, "0"], _feature(FeatureType.INTEGER, {"size": 2, "unsigned": True}),
                 pd.Series([65535, pd.NA, 0], dtype="UInt16"), id="UInt16_limits_strings"),
    # Unsupported or missing sizes fall back to 64 bits
    pytest.param([1, 2], _feature(FeatureType.INTEGER), pd.Series([1, 2], dtype="int64"), id="no_size"),
    pytest.param([1, 2], _feature(FeatureType.INTEGER, {"size": 3}), pd.Series([1, 2], dtype="int64"), id="size_3"),
    pytest.param([1, 2], _feature(FeatureType.INTEGER, {"size": 16}), pd.Series([1, 2], dtype="int64"), id="size_16"),
    # Unique and int-id features are always 64 bits
    pytest.param([1, 2], _feature(FeatureType.INTEGER, {"size": 1}, subtype="int-id"),
                 pd.Series([1, 2], dtype="int64"), id="int_id"),
    pytest.param([1, None], _feature(FeatureType.INTEGER, {"size": 2}, unique=True),
                 pd.Series([1, pd.NA], dtype="Int64"), id="unique"),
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
    pytest.param(np.array([1.9, np.nan, 3.0]), _feature(FeatureType.INTEGER, {"size": 4}),
                 pd.Series([1, pd.NA, 3], dtype="Int32"), id="float64_ndarray"),
    pytest.param(np.array([1.5, np.nan], dtype=np.float32),_feature(FeatureType.INTEGER, {"size": 2}),
                 pd.Series([1, pd.NA], dtype="Int16"), id="float32_ndarray"),
    pytest.param(np.array([1, 2], dtype=np.int16), _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([1, 2], dtype="int64"), id="int16_ndarray"),
    pytest.param(np.array([1000, 2], dtype=np.int64), _feature(FeatureType.INTEGER, {"size": 2}),
                 pd.Series([1000, 2], dtype="int16"), id="int64_ndarray"),
    pytest.param(np.array([2**63 + 1, 1], dtype=np.uint64),
                 _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}),
                 pd.Series([2**63 + 1, 1], dtype="uint64"), id="uint64_ndarray"),
    pytest.param(np.array([np.uint64(2**63 + 1), None], dtype=object),
                 _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}),
                 pd.Series([2**63 + 1, pd.NA], dtype="UInt64"), id="uint64_scalar_object_ndarray"),
    pytest.param(np.array([1, 2], dtype=np.uint8), _feature(FeatureType.INTEGER, {"size": 1, "unsigned": True}),
                 pd.Series([1, 2], dtype="uint8"), id="uint8_ndarray"),
    pytest.param(pd.array([1.5, None], dtype="Float64"), _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([1, pd.NA], dtype="Int64"), id="Float64_array"),
    pytest.param(pd.array([None, 7], dtype="Int64"), _feature(FeatureType.INTEGER, {"size": 2}),
                 pd.Series([pd.NA, 7], dtype="Int16"), id="Int64_array"),
    pytest.param(pd.array(["1", None], dtype="string"), _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([1, pd.NA], dtype="Int64"), id="string_array"),
    pytest.param(pd.Series([np.nan, 2.0], dtype="float32"), _feature(FeatureType.INTEGER, {"size": 4}),
                 pd.Series([pd.NA, 2], dtype="Int32"), id="float32_series"),
    pytest.param(pd.Series([1, 2], dtype="int8"), _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([1, 2], dtype="int64"), id="int8_series"),
    pytest.param(pd.Series([1, 2], dtype="Int64"), _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([1, 2], dtype="int64"), id="Int64_series_without_nulls"),
    pytest.param(pd.Series([None, 1], dtype="UInt8"), _feature(FeatureType.INTEGER, {"size": 1, "unsigned": True}),
                 pd.Series([pd.NA, 1], dtype="UInt8"), id="UInt8_series"),
    pytest.param(pd.Series(["5", None], dtype="string"), _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([5, pd.NA], dtype="Int64"), id="string_series"),
    pytest.param(np.array([-(2**63), 2**63 - 1]), _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([-(2**63), 2**63 - 1], dtype="int64"), id="int64_limits_ndarray"),
    pytest.param(pd.Series([2**53 + 1, -(2**53 + 1)]), _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([2**53 + 1, -(2**53 + 1)], dtype="int64"), id="int64_series_beyond_float"),
    pytest.param(pd.Series([2**53 + 1, None], dtype="Int64"), _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([2**53 + 1, pd.NA], dtype="Int64"), id="Int64_series_beyond_float_with_null"),
    pytest.param(pd.array([2**64 - 1, None], dtype="UInt64"),
                 _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}),
                 pd.Series([2**64 - 1, pd.NA], dtype="UInt64"), id="UInt64_array_limit_with_null"),
    pytest.param(pd.Series([2**62 + 1, 7], dtype="uint64"),
                 _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}, unique=True),
                 pd.Series([2**62 + 1, 7], dtype="uint64"), id="uint64_series_unique"),
])
def test_format_integer_column_typed_inputs(column: Any, feature: dict[str, Any], expected: pd.Series):
    """Test integer columns given as typed arrays and Series, nulls become NA and never 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature)
    pd.testing.assert_series_equal(result, expected)


INVALID_INTEGER_COLUMNS = [
    pytest.param([-1, 2, 3], _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}), id="unsigned_negative"),
    pytest.param([1, None, -5], _feature(FeatureType.INTEGER, {"size": 4, "unsigned": True}),
                 id="unsigned_negative_with_null"),
    pytest.param([-1.5, 2.0], _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}),
                 id="unsigned_negative_float"),
    pytest.param(["-3", "4"], _feature(FeatureType.INTEGER, {"size": 2, "unsigned": True}),
                 id="unsigned_negative_string"),
    pytest.param([1.0, float("inf")], _feature(FeatureType.INTEGER, {"size": 8}), id="infinity"),
    pytest.param([1.0, -float("inf"), None], _feature(FeatureType.INTEGER, {"size": 4}),
                 id="negative_infinity_with_null"),
    pytest.param([float("nan"), float("inf")], _feature(FeatureType.INTEGER, {"size": 8}), id="infinity_with_nan"),
    pytest.param([float("inf")], _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}), id="unsigned_infinity"),
    pytest.param(["1", "inf"], _feature(FeatureType.INTEGER, {"size": 8}), id="infinity_string"),
    pytest.param(["1", "abc"], _feature(FeatureType.INTEGER, {"size": 8}), id="unparsable_string"),
    pytest.param([128], _feature(FeatureType.INTEGER, {"size": 1}), id="int8_above"),
    pytest.param([-129, None], _feature(FeatureType.INTEGER, {"size": 1}), id="Int8_below"),
    pytest.param([256, None], _feature(FeatureType.INTEGER, {"size": 1, "unsigned": True}), id="UInt8_above"),
    pytest.param([2**31], _feature(FeatureType.INTEGER, {"size": 4}), id="int32_above"),
    pytest.param([2**32], _feature(FeatureType.INTEGER, {"size": 4, "unsigned": True}), id="uint32_above"),
    pytest.param(["70000"], _feature(FeatureType.INTEGER, {"size": 2}), id="int16_string_above"),
    pytest.param(["1e5", None],_feature(FeatureType.INTEGER, {"size": 2, "unsigned": True}),
                 id="UInt16_scientific_string_above"),
    pytest.param([65536.0], _feature(FeatureType.INTEGER, {"size": 2, "unsigned": True}), id="uint16_float_above"),
    pytest.param([2**63], _feature(FeatureType.INTEGER, {"size": 8}), id="int64_above"),
    pytest.param([-(2**63) - 1, 5], _feature(FeatureType.INTEGER, {"size": 8}), id="int64_below"),
    # The float max, used to mean infinity by engine, is far outside every integer dtype
    pytest.param([1, sys.float_info.max], _feature(FeatureType.INTEGER, {"size": 8}), id="int64_float_max"),
    pytest.param([1, None, -sys.float_info.max], _feature(FeatureType.INTEGER, {"size": 8}), id="Int64_negative_float_max"),
    pytest.param([sys.float_info.max, None], _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}),
                 id="UInt64_float_max"),
    # Values a float holds exactly, outside the range even when mixed with others in range
    pytest.param([-1, 2**63], _feature(FeatureType.INTEGER, {"size": 8}), id="int64_negative_and_above"),
    pytest.param([-1, 2**63, None], _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}),
                 id="UInt64_negative_and_above_with_null"),
    pytest.param([2**64, None], _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}), id="UInt64_above"),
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
    FeatureSerializer.format_column(column, _feature(FeatureType.INTEGER, {"size": 8}))
    expected = make_column()
    if isinstance(column, pd.Series):
        pd.testing.assert_series_equal(column, expected)
    elif isinstance(column, np.ndarray):
        np.testing.assert_array_equal(column, expected)
    else:
        pd.testing.assert_extension_array_equal(column, expected)


def test_format_integer_column_index_and_name():
    """Test the index and name are applied to integer columns by position, never aligned."""
    feature = _feature(FeatureType.INTEGER, {"size": 8})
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
    pytest.param([2**53 + 1, -(2**53 + 1)], _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([2**53 + 1, -(2**53 + 1)], dtype="int64"), id="int64_beyond_float"),
    pytest.param([1234567890123456789, None], _feature(FeatureType.INTEGER, {"size": 1}, unique=True),
                 pd.Series([1234567890123456789, pd.NA], dtype="Int64"), id="Int64_id_with_null"),
    pytest.param([-(2**63), 2**63 - 1], _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([-(2**63), 2**63 - 1], dtype="int64"), id="int64_limits"),
    pytest.param([0, 2**64 - 1], _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}),
                 pd.Series([0, 2**64 - 1], dtype="uint64"), id="uint64_limits"),
    pytest.param([2**64 - 1, None, 0], _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}),
                 pd.Series([2**64 - 1, pd.NA, 0], dtype="UInt64"), id="UInt64_limits_with_null"),
    pytest.param(["9007199254740993", None], _feature(FeatureType.INTEGER, {"size": 8}),
                 pd.Series([2**53 + 1, pd.NA], dtype="Int64"), id="digit_strings"),
    # Other values in the same column are still truncated toward zero
    pytest.param([2**53 + 1, 1.9, -1.9, "2.5", "1e3", None], _feature(FeatureType.INTEGER, {"size": 8}),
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
    result = FeatureSerializer.format_column(column, _feature(FeatureType.INTEGER, {"size": 8}))
    pd.testing.assert_series_equal(result, pd.Series([2**53 + 1, pd.NA], dtype="Int64"))


@pytest.mark.parametrize("feature", [
    pytest.param(_feature(FeatureType.INTEGER, {"size": 8}), id="int64"),
    pytest.param(_feature(FeatureType.INTEGER, {"size": 8}, bounds={"null_observed": True}), id="Int64"),
    pytest.param(_feature(FeatureType.INTEGER, {"size": 4}), id="int32"),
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
        "a": _feature(FeatureType.INTEGER, {"size": 2}),
        "b": _feature(FeatureType.INTEGER, {"size": 8, "unsigned": True}),
        "c": _feature(FeatureType.INTEGER, {"size": 8}),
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


def test_column_samples_cover_every_feature_type():
    """Test there is a sample column for every feature data type, so a new type can't be left untested."""
    assert set(COLUMN_SAMPLES) == set(FeatureType)


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
@pytest.mark.parametrize("data_type", DATA_TYPE_PARAMS)
def test_format_column_of_every_type(container: str, data_type: FeatureType):
    """Test a column of each data type is formatted to its values and dtype, without warnings."""
    values, feature, expected, is_expected_dtype = COLUMN_SAMPLES[data_type]
    column = _make_column(container, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature)
    assert isinstance(result, pd.Series)
    assert is_expected_dtype(result.dtype), result.dtype
    assert isinstance(result.index, pd.RangeIndex)
    _assert_values(result, expected)


@pytest.mark.parametrize("data_type", DATA_TYPE_PARAMS)
def test_format_column_index_and_name_of_every_type(data_type: FeatureType):
    """Test the index and name are applied by position to a column of each data type."""
    values, feature, expected, _ = COLUMN_SAMPLES[data_type]
    index = pd.Index(["x", "y", "z"])

    result = FeatureSerializer.format_column(list(values), feature, index=index, name="a")
    assert result.name == "a"
    assert result.index.equals(index)
    _assert_values(result, expected)

    # A Series keeps its own index and name by default
    column = pd.Series(values, index=[30, 20, 10], name="b", dtype=object)
    result = FeatureSerializer.format_column(column, feature)
    assert result.name == "b"
    assert result.index.tolist() == [30, 20, 10]
    _assert_values(result, expected)

    # An explicit index and name replace those of the Series, values are never aligned to the new index
    result = FeatureSerializer.format_column(column, feature, index=pd.Index([10, 20, 30]), name="c")
    assert result.name == "c"
    assert result.index.tolist() == [10, 20, 30]
    _assert_values(result, expected)


@pytest.mark.parametrize("data_type", DATA_TYPE_PARAMS)
def test_format_column_does_not_modify_input_of_any_type(data_type: FeatureType):
    """Test formatting a column of each data type leaves the given list or Series unchanged."""
    values, feature, _, _ = COLUMN_SAMPLES[data_type]
    as_list = list(values)
    FeatureSerializer.format_column(as_list, feature)
    assert as_list == values

    column = pd.Series(values, dtype=object)
    FeatureSerializer.format_column(column, feature)
    pd.testing.assert_series_equal(column, pd.Series(values, dtype=object))


@pytest.mark.parametrize(("column", "feature"), [
    pytest.param(pd.Series([1.5, 2.5], name="a"), _feature(FeatureType.NUMERIC, {"size": 8}), id="numeric"),
    pytest.param(pd.Series([1, 2], dtype="int64", name="a"), _feature(FeatureType.INTEGER, {"size": 8}), id="integer"),
    pytest.param(pd.Series(["a", "b"], name="a"), _feature(FeatureType.STRING), id="string"),
    pytest.param(pd.Series([True, False], name="a"), _feature(FeatureType.BOOLEAN), id="boolean"),
    pytest.param(pd.Series([True, None], dtype="boolean", name="a"), _feature(FeatureType.BOOLEAN),
                 id="nullable_boolean"),
    pytest.param(pd.Series(pd.to_timedelta([1, 2], unit="s"), name="a"),
                 _feature(FeatureType.TIMEDELTA, {"unit": "seconds"}), id="timedelta"),
    pytest.param(pd.Series(["a", 1], name="a"), _feature(FeatureType.UNKNOWN), id="unknown"),
    pytest.param(pd.Series(["a", 1], name="a"), None, id="no_feature"),
])
def test_format_column_returns_series_that_needs_no_formatting(column: pd.Series, feature: dict[str, Any] | None):
    """Test a Series that is already of the feature's dtype is returned as is, never copied."""
    assert FeatureSerializer.format_column(column, feature) is column


@pytest.mark.parametrize(("column", "feature", "expected"), [
    pytest.param(pd.Index(["1.5", "2.5"], name="a"), _feature(FeatureType.NUMERIC, {"size": 8}),
                 pd.Series([1.5, 2.5], name="a"), id="index"),
    pytest.param(np.array([1, 0, 1]), _feature(FeatureType.BOOLEAN),
                 pd.Series([True, False, True]), id="ndarray"),
    pytest.param(pd.array([1.5, None], dtype="Float64"), _feature(FeatureType.NUMERIC, {"size": 4}),
                 pd.Series([1.5, np.nan], dtype="float32"), id="extension_array"),
    pytest.param(pd.array(["true", None], dtype="string"), _feature(FeatureType.BOOLEAN),
                 pd.Series([True, pd.NA], dtype="boolean"), id="string_array"),
])
def test_format_column_array_inputs(column: Any, feature: dict[str, Any], expected: pd.Series):
    """Test columns given as an Index, numpy array or extension array are formatted like any other."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature)
    pd.testing.assert_series_equal(result, expected)


@pytest.mark.parametrize("feature", [
    pytest.param(None, id="no_feature"),
    pytest.param({}, id="empty_feature"),
    pytest.param({"type": "nominal"}, id="no_original_type"),
    pytest.param({"type": "nominal", "original_type": None}, id="null_original_type"),
    pytest.param({"type": "nominal", "original_type": {}}, id="empty_original_type"),
    pytest.param(_feature("not_a_data_type"), id="unsupported_data_type"),
    pytest.param(_feature(FeatureType.UNKNOWN), id="object"),
])
def test_format_column_without_typing_info(feature: dict[str, Any] | None):
    """Test a column without a known original data type keeps its values and the dtype pandas infers."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column([1, 2, 3], feature, name="a")
        mixed = FeatureSerializer.format_column(["a", 1, None], feature, name="a")
    pd.testing.assert_series_equal(result, pd.Series([1, 2, 3], name="a"))
    assert mixed.dtype == object
    _assert_values(mixed, ["a", 1, None])


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
@pytest.mark.parametrize(("values", "feature", "expected"), [
    pytest.param([1, 2.5, None], _feature(FeatureType.NUMERIC, {"size": 8}),
                 pd.Series([1.0, 2.5, np.nan], dtype="float64"), id="float64"),
    pytest.param([1.5, 2.5], _feature(FeatureType.NUMERIC, {"size": 4}),
                 pd.Series([1.5, 2.5], dtype="float32"), id="float32"),
    pytest.param([1.5, 2.5], _feature(FeatureType.NUMERIC, {"size": 2}),
                 pd.Series([1.5, 2.5], dtype="float16"), id="float16"),
    pytest.param([1, 2], _feature(FeatureType.NUMERIC, {"size": 8}),
                 pd.Series([1.0, 2.0], dtype="float64"), id="ints"),
    # Strings are parsed, including the names of the non-finite numbers
    pytest.param(["1.5", "nan", None, "inf", "-inf"], _feature(FeatureType.NUMERIC, {"size": 8}),
                 pd.Series([1.5, np.nan, np.nan, np.inf, -np.inf], dtype="float64"), id="strings"),
    pytest.param([float("inf"), float("nan"), -float("inf")], _feature(FeatureType.NUMERIC, {"size": 4}),
                 pd.Series([np.inf, np.nan, -np.inf], dtype="float32"), id="non_finite"),
    pytest.param([None, None], _feature(FeatureType.NUMERIC, {"size": 8}),
                 pd.Series([np.nan, np.nan], dtype="float64"), id="all_null"),
    pytest.param([], _feature(FeatureType.NUMERIC, {"size": 4}), pd.Series([], dtype="float32"), id="empty"),
    # Unsupported or missing sizes fall back to 64 bits
    pytest.param([1, 2], _feature(FeatureType.NUMERIC), pd.Series([1.0, 2.0], dtype="float64"), id="no_size"),
    pytest.param([1, 2], _feature(FeatureType.NUMERIC, {"size": 3}),
                 pd.Series([1.0, 2.0], dtype="float64"), id="size_3"),
    # Unique and int-id features are always 64 bits
    pytest.param([1.5, 2.5], _feature(FeatureType.NUMERIC, {"size": 4}, unique=True),
                 pd.Series([1.5, 2.5], dtype="float64"), id="unique"),
    pytest.param([1.5, 2.5], _feature(FeatureType.NUMERIC, {"size": 4}, subtype="int-id"),
                 pd.Series([1.5, 2.5], dtype="float64"), id="int_id"),
])
def test_format_numeric_column(container: str, values: list[Any], feature: dict[str, Any], expected: pd.Series):
    """Test numeric columns are formatted to the float dtype of the feature, whatever container holds them."""
    column = _make_column(container, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature)
    pd.testing.assert_series_equal(result, expected)


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
def test_format_numeric_column_decimal(container: str):
    """Test numeric columns with the decimal format hold exact decimals, built from the text of each value."""
    feature = _feature(FeatureType.NUMERIC, {"format": "decimal"})
    column = _make_column(container, [1.1, "2.20", None, 3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature)
    assert result.dtype == object
    assert result.tolist() == [decimal.Decimal("1.1"), decimal.Decimal("2.20"), None, decimal.Decimal(3)]
    # Trailing zeros of the text are kept, a float would have dropped them
    assert str(result[1]) == "2.20"


def test_format_numeric_column_fallback():
    """Test numeric columns that cannot be parsed keep their values, with a warning."""
    with pytest.warns(UserWarning, match='Unable to format numeric column "a"'):
        result = FeatureSerializer.format_column(["abc", 1.5, None], _feature(FeatureType.NUMERIC), name="a")
    assert result.name == "a"
    _assert_values(result, ["abc", 1.5, None])


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
@pytest.mark.parametrize("values", [
    pytest.param(["a", "b", "c"], id="strings"),
    pytest.param(["a", None, ""], id="with_null_and_empty_string"),
    pytest.param(["1", "2.5", "true"], id="number_like_strings"),
])
def test_format_string_column(container: str, values: list[Any]):
    """Test string columns keep their values as strings, whatever container holds them."""
    column = _make_column(container, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, _feature(FeatureType.STRING), name="a")
    assert is_string_dtype(result.dtype)
    assert result.name == "a"
    _assert_values(result, values)
    assert all(isinstance(value, str) for value in result.dropna())


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
@pytest.mark.parametrize(("values", "expected"), [
    pytest.param([True, False], pd.Series([True, False], dtype="bool"), id="bools"),
    pytest.param([], pd.Series([], dtype="bool"), id="empty"),
    # Nulls of any kind become NA in the nullable dtype, never False
    pytest.param([True, None, False], pd.Series([True, pd.NA, False], dtype="boolean"), id="none"),
    pytest.param([True, float("nan"), False], pd.Series([True, pd.NA, False], dtype="boolean"), id="nan"),
    pytest.param([None, None], pd.Series([pd.NA, pd.NA], dtype="boolean"), id="all_null"),
    # Numbers are true unless they are zero
    pytest.param([1, 0, 2, -1], pd.Series([True, False, True, True], dtype="bool"), id="ints"),
    pytest.param([1.0, 0.0, 0.5], pd.Series([True, False, True], dtype="bool"), id="floats"),
    pytest.param([1, None, 0], pd.Series([True, pd.NA, False], dtype="boolean"), id="ints_with_null"),
    # Only the known names for true are true, in any case and with any surrounding whitespace
    pytest.param(["true", "TRUE", " True ", "y", "yes", "on", ".true", "(true)"],
                 pd.Series([True] * 8, dtype="bool"), id="true_strings"),
    pytest.param(["false", "no", "off", "n", "0", "1", "t", ""], pd.Series([False] * 8, dtype="bool"),
                 id="other_strings"),
    pytest.param(["true", None, "false"], pd.Series([True, pd.NA, False], dtype="boolean"),
                 id="strings_with_null"),
])
def test_format_boolean_column(container: str, values: list[Any], expected: pd.Series):
    """Test boolean columns are formatted to bool, or nullable boolean when they hold nulls."""
    column = _make_column(container, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, _feature(FeatureType.BOOLEAN))
    pd.testing.assert_series_equal(result, expected)


def test_format_boolean_column_null_observed():
    """Test boolean values of a feature with observed nulls use the nullable dtype, even without nulls."""
    feature = _feature(FeatureType.BOOLEAN, bounds={"null_observed": True})
    result = FeatureSerializer.format_column([True, False], feature)
    pd.testing.assert_series_equal(result, pd.Series([True, False], dtype="boolean"))

    result = FeatureSerializer.format_column([True, pd.NA], feature)
    pd.testing.assert_series_equal(result, pd.Series([True, pd.NA], dtype="boolean"))


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
@pytest.mark.parametrize(("values", "feature", "expected", "expected_tz"), [
    pytest.param(
        ["2020-01-02T03:04:05", None],
        _feature(FeatureType.DATETIME, date_time_format=ISO_8601_FORMAT),
        [pd.Timestamp("2020-01-02T03:04:05"), None], None, id="naive"),
    # A format without a timezone is localized to the timezone of the feature
    pytest.param(
        ["2020-01-02T03:04:05", None],
        _feature(FeatureType.DATETIME, {"timezone": "US/Eastern"}, date_time_format=ISO_8601_FORMAT),
        [pd.Timestamp("2020-01-02T03:04:05", tz="US/Eastern"), None], "US/Eastern", id="localized"),
    # A format with a timezone is converted to the timezone of the feature
    pytest.param(
        ["2020-01-02T03:04:05+0000", None],
        _feature(FeatureType.DATETIME, {"timezone": "US/Eastern"}, date_time_format=ISO_8601_FORMAT + "%z"),
        [pd.Timestamp("2020-01-01T22:04:05", tz="US/Eastern"), None], "US/Eastern", id="converted"),
    # A format with a timezone but a feature without one keeps the offset of the values
    pytest.param(
        ["2020-01-02T03:04:05-0500", "2020-06-02T03:04:05-0500"],
        _feature(FeatureType.DATETIME, date_time_format=ISO_8601_FORMAT + "%z"),
        [pd.Timestamp("2020-01-02T03:04:05-0500"), pd.Timestamp("2020-06-02T03:04:05-0500")],
        "UTC-05:00", id="offset_only"),
    pytest.param(
        ["2020-01-02T03:04:05.123456"],
        _feature(FeatureType.DATETIME, date_time_format=ISO_8601_FORMAT + ".%f"),
        [pd.Timestamp("2020-01-02T03:04:05.123456")], None, id="fractional_seconds"),
    pytest.param(
        ["01/02/2020 03:04 PM"],
        _feature(FeatureType.DATETIME, date_time_format="%m/%d/%Y %I:%M %p"),
        [pd.Timestamp("2020-01-02T15:04:00")], None, id="custom_format"),
    pytest.param(
        ["2020-01-02T03:04:05", "2020-01-03T03:04:05"],
        _feature(FeatureType.DATETIME),
        [pd.Timestamp("2020-01-02T03:04:05"), pd.Timestamp("2020-01-03T03:04:05")], None, id="no_format"),
    pytest.param(
        [None, None],
        _feature(FeatureType.DATETIME, date_time_format=ISO_8601_FORMAT),
        [None, None], None, id="all_null"),
])
def test_format_datetime_column(
    container: str,
    values: list[Any],
    feature: dict[str, Any],
    expected: list[Any],
    expected_tz: str | None,
):
    """Test datetime columns are parsed with the format of the feature, into its timezone."""
    column = _make_column(container, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature)
    assert pd.api.types.is_datetime64_any_dtype(result.dtype)
    if expected_tz is None:
        assert result.dt.tz is None
    else:
        assert str(result.dt.tz) == expected_tz
    _assert_values(result, expected)


def test_format_datetime_column_empty():
    """Test an empty datetime column is still a datetime column."""
    feature = _feature(FeatureType.DATETIME, date_time_format=ISO_8601_FORMAT)
    result = FeatureSerializer.format_column([], feature)
    assert pd.api.types.is_datetime64_any_dtype(result.dtype)
    assert result.empty


def test_format_datetime_column_unknown_timezone():
    """Test datetime columns of a feature with an unknown timezone are left timezone naive, with a warning."""
    feature = _feature(FeatureType.DATETIME, {"timezone": "Not/AZone"}, date_time_format=ISO_8601_FORMAT)
    with pytest.warns(UserWarning, match='Unknown timezone "Not/AZone" for feature "a"'):
        result = FeatureSerializer.format_column(["2020-01-02T03:04:05"], feature, name="a")
    assert result.dt.tz is None
    _assert_values(result, [pd.Timestamp("2020-01-02T03:04:05")])


def test_format_datetime_column_fallback():
    """Test datetime columns that do not match the format keep their values, with a warning."""
    feature = _feature(FeatureType.DATETIME, date_time_format=ISO_8601_FORMAT)
    with pytest.warns(UserWarning, match='Unable to format datetime column "a"'):
        result = FeatureSerializer.format_column(["not a date", None], feature, name="a")
    assert result.name == "a"
    _assert_values(result, ["not a date", None])


def test_format_column_unavailable_locale(monkeypatch: pytest.MonkeyPatch):
    """Test columns of a feature whose locale is not installed keep their values, with a warning."""
    def _unavailable(*args: Any, **kwargs: Any) -> str:
        raise locale.Error("unsupported locale setting")

    # Mock locale failure for portability.
    monkeypatch.setattr(locale, "setlocale", _unavailable)
    feature = _feature(FeatureType.DATETIME, date_time_format="%Y-%m-%d", locale="zz_ZZ")
    with pytest.warns(UserWarning, match='the required locale "zz_ZZ" does not appear to be available'):
        result = FeatureSerializer.format_column(["2020-01-02"], feature, name="a")
    assert result.name == "a"
    _assert_values(result, ["2020-01-02"])


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
@pytest.mark.parametrize(("values", "feature", "expected"), [
    pytest.param(["2020-01-02", None], _feature(FeatureType.DATE, date_time_format="%Y-%m-%d"),
                 [pd.Timestamp("2020-01-02"), None], id="iso"),
    pytest.param(["01/02/2020", "12/31/1999"], _feature(FeatureType.DATE, date_time_format="%m/%d/%Y"),
                 [pd.Timestamp("2020-01-02"), pd.Timestamp("1999-12-31")], id="custom_format"),
    pytest.param(["2020-01-02", "2020-01-03"], _feature(FeatureType.DATE),
                 [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")], id="no_format"),
    # The timezone of a date feature is not applied, dates are always timezone naive
    pytest.param(["2020-01-02"], _feature(FeatureType.DATE, {"timezone": "US/Eastern"}, date_time_format="%Y-%m-%d"),
                 [pd.Timestamp("2020-01-02")], id="timezone_ignored"),
])
def test_format_date_column(container: str, values: list[Any], feature: dict[str, Any], expected: list[Any]):
    """Test date columns are parsed with the format of the feature, into timezone naive datetimes."""
    column = _make_column(container, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature)
    assert is_datetime64_dtype(result.dtype)
    _assert_values(result, expected)


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
@pytest.mark.parametrize(("values", "feature", "expected"), [
    # Time features without a format are the number of seconds since midnight
    pytest.param([3661, 0, 86399], _feature(FeatureType.TIME),
                 [datetime.time(1, 1, 1), datetime.time(0, 0), datetime.time(23, 59, 59)], id="seconds"),
    pytest.param([0.5, None, 3661.25], _feature(FeatureType.TIME),
                 [datetime.time(0, 0, 0, 500000), None, datetime.time(1, 1, 1, 250000)],
                 id="fractional_seconds_with_null"),
    pytest.param([3661], _feature(FeatureType.TIME, {"timezone": "UTC"}),
                 [datetime.time(1, 1, 1, tzinfo=ZoneInfo("UTC"))], id="timezone"),
    pytest.param([3661], _feature(FeatureType.TIME, {"timezone": None}), [datetime.time(1, 1, 1)],
                 id="null_timezone"),
])
def test_format_time_column(container: str, values: list[Any], feature: dict[str, Any], expected: list[Any]):
    """Test time columns without a format are converted from seconds to python times."""
    column = _make_column(container, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature)
    assert result.dtype == object
    _assert_values(result, expected)
    assert all(isinstance(value, datetime.time) for value in result.dropna())
    assert [value.tzinfo for value in result.dropna()] == [value.tzinfo for value in expected if value is not None]


def test_format_time_column_with_format():
    """Test time columns with a format are parsed as datetimes, like a datetime column."""
    feature = _feature(FeatureType.TIME, date_time_format="%H:%M:%S")
    result = FeatureSerializer.format_column(["03:04:05", None], feature)
    assert is_datetime64_dtype(result.dtype)
    assert result.isna().tolist() == [False, True]
    assert result[0].time() == datetime.time(3, 4, 5)


def test_format_time_column_unknown_timezone():
    """Test time columns of a feature with an unknown timezone are left timezone naive, with a warning."""
    feature = _feature(FeatureType.TIME, {"timezone": "Not/AZone"})
    with pytest.warns(UserWarning, match='Unknown timezone defined for feature "a"'):
        result = FeatureSerializer.format_column([3661], feature, name="a")
    assert result.tolist() == [datetime.time(1, 1, 1)]
    assert result[0].tzinfo is None


@pytest.mark.parametrize("container", list(COLUMN_CONTAINERS))
@pytest.mark.parametrize(("values", "unit", "expected"), [
    pytest.param([90, 0, -30], "seconds",
                 [pd.Timedelta(seconds=90), pd.Timedelta(0), pd.Timedelta(seconds=-30)], id="seconds"),
    pytest.param([1.5, None, 86400], "seconds",
                 [pd.Timedelta(milliseconds=1500), None, pd.Timedelta(days=1)], id="fractional_seconds_with_null"),
    pytest.param([1, 2], "days", [pd.Timedelta(days=1), pd.Timedelta(days=2)], id="days"),
    pytest.param([1500, 2], "nanoseconds", [pd.Timedelta(1500, unit="ns"), pd.Timedelta(2, unit="ns")],
                 id="nanoseconds"),
    pytest.param([None, None], "seconds", [None, None], id="all_null"),
])
def test_format_timedelta_column(container: str, values: list[Any], unit: str, expected: list[Any]):
    """Test timedelta columns are converted from numbers of the feature's unit."""
    column = _make_column(container, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, _feature(FeatureType.TIMEDELTA, {"unit": unit}))
    assert is_timedelta64_dtype(result.dtype)
    _assert_values(result, expected)


def test_format_timedelta_column_empty():
    """Test an empty timedelta column is still a timedelta column."""
    result = FeatureSerializer.format_column([], _feature(FeatureType.TIMEDELTA, {"unit": "seconds"}))
    assert is_timedelta64_dtype(result.dtype)
    assert result.empty


@pytest.mark.parametrize("original_type", [
    pytest.param({}, id="no_unit"),
    pytest.param({"unit": None}, id="null_unit"),
    pytest.param({"unit": "weeks"}, id="unsupported_unit"),
])
def test_format_timedelta_column_unknown_unit(original_type: dict[str, Any]):
    """Test timedelta columns of a feature without a supported unit keep their values, with a warning."""
    feature = _feature(FeatureType.TIMEDELTA, original_type)
    with pytest.warns(UserWarning, match='Unknown timedelta unit for feature "a"'):
        result = FeatureSerializer.format_column([1, None, 3], feature, name="a")
    assert not is_timedelta64_dtype(result.dtype)
    _assert_values(result, [1, None, 3])


@pytest.mark.parametrize("container", ["list", "object_ndarray", "object_series"])
@pytest.mark.parametrize(("values", "original_type", "expected"), [
    pytest.param([json.dumps({"a": [1, 2]}), json.dumps([1, "b", None]), json.dumps("text"), json.dumps(5)], {},
                 [{"a": [1, 2]}, [1, "b", None], "text", 5], id="json_strings"),
    # A null and the JSON literal null are both None
    pytest.param([None, "null", float("nan"), "{}"], {}, [None, None, None, {}], id="nulls"),
    # Values that are not strings are already decoded, and are kept as they are
    pytest.param([{"a": 1}, [1, 2], None], {}, [{"a": 1}, [1, 2], None], id="decoded_values"),
    pytest.param(["[1, 2, 2]", None, [3, 3], "[]"], {"coercion": "set"}, [{1, 2}, None, {3}, set()], id="sets"),
])
def test_format_container_column(
    container: str,
    values: list[Any],
    original_type: dict[str, Any],
    expected: list[Any],
):
    """Test container columns are decoded from JSON into python objects, of the object dtype."""
    column = _make_column(container, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, _feature(FeatureType.CONTAINER, original_type))
    assert result.dtype == object
    actual = result.tolist()
    assert actual == expected
    assert [type(value) for value in actual] == [type(value) for value in expected]


def test_format_container_column_empty():
    """Test an empty container column has the object dtype."""
    result = FeatureSerializer.format_column([], _feature(FeatureType.CONTAINER))
    assert result.dtype == object
    assert result.empty


def test_format_container_column_fallback():
    """Test container columns that are not valid JSON keep their values, with a warning."""
    with pytest.warns(UserWarning, match='Unable to format container column "a"'):
        result = FeatureSerializer.format_column(["{not json", None], _feature(FeatureType.CONTAINER), name="a")
    _assert_values(result, ["{not json", None])


@pytest.mark.parametrize("container", ["list", "object_ndarray", "object_series"])
def test_format_tokenizable_string_column(container: str):
    """Test tokenizable string columns are detokenized from their JSON encoded or decoded tokens."""
    feature = _feature(FeatureType.TOKENIZABLE_STRING)
    column = _make_column(container, [json.dumps(["hello", "world", "!"]), None, ["good", "bye"], "null"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_column(column, feature)
    _assert_values(result, ["hello world!", None, "good bye", None])


def test_format_tokenizable_string_column_custom_tokenizer():
    """Test tokenizable string columns are detokenized by the given tokenizer."""
    feature = _feature(FeatureType.TOKENIZABLE_STRING)
    result = FeatureSerializer.format_column([json.dumps(["a", "b"]), None], feature, tokenizer=_PipeTokenizer())
    _assert_values(result, ["a|b", None])


# Serialize

SERIALIZE_FEATURES = {
    "i": _feature(FeatureType.INTEGER, {"size": 8}),
    "f": _feature(FeatureType.NUMERIC, {"size": 8}),
    "s": _feature(FeatureType.STRING),
}


def test_serialize_none():
    """Test serializing no data is None."""
    assert FeatureSerializer.serialize(None, ["i"], SERIALIZE_FEATURES) is None


def test_serialize_dataframe():
    """Test a DataFrame is serialized to rows of python values, in the order of the given columns."""
    df = pd.DataFrame({"i": [1, 2], "f": [1.5, 2.5], "s": ["a", "b"]})
    expected_df = df.copy()

    # All columns of the DataFrame by default
    assert FeatureSerializer.serialize(df, None, SERIALIZE_FEATURES) == [[1, 1.5, "a"], [2, 2.5, "b"]]
    # A subset of columns, in the order given
    assert FeatureSerializer.serialize(df, ["s", "i"], SERIALIZE_FEATURES) == [["a", 1], ["b", 2]]
    assert FeatureSerializer.serialize(df, ("f",), SERIALIZE_FEATURES) == [[1.5], [2.5]]
    # Columns without feature attributes are serialized as they are
    assert FeatureSerializer.serialize(df, ["i", "s"], {}) == [[1, "a"], [2, "b"]]
    # The DataFrame is left as it was
    pd.testing.assert_frame_equal(df, expected_df)


def test_serialize_empty():
    """Test serializing data without any cases is an empty list."""
    df = pd.DataFrame({"i": [], "s": []})
    assert FeatureSerializer.serialize(df, None, SERIALIZE_FEATURES) == []
    assert FeatureSerializer.serialize([], ["i", "s"], SERIALIZE_FEATURES) == []


def test_serialize_dataframe_missing_columns():
    """Test serializing columns that the DataFrame does not have raises."""
    df = pd.DataFrame({"i": [1, 2]})
    with pytest.raises(HowsoError, match="missing one or more of the expected named columns"):
        FeatureSerializer.serialize(df, ["i", "s"], SERIALIZE_FEATURES)


def test_serialize_dataframe_duplicate_columns():
    """Test serializing a DataFrame with duplicate column names raises."""
    df = pd.DataFrame([[1, 2]], columns=["i", "i"])
    with pytest.raises(ValueError, match="duplicate column names"):
        FeatureSerializer.serialize(df, None, SERIALIZE_FEATURES)


def test_serialize_ndarray():
    """Test a numpy array is serialized to rows, and requires the columns."""
    assert FeatureSerializer.serialize(
        np.array([[1, 1.5], [2, 2.5]]), ["i", "f"], SERIALIZE_FEATURES
    ) == [[1.0, 1.5], [2.0, 2.5]]
    assert FeatureSerializer.serialize(
        np.array([[1, "a"], [2, "b"]], dtype=object), ["i", "s"], SERIALIZE_FEATURES
    ) == [[1, "a"], [2, "b"]]

    with pytest.raises(HowsoError, match="Columns must be provided with numpy arrays"):
        FeatureSerializer.serialize(np.array([[1, 1.5]]), None, SERIALIZE_FEATURES)


def test_serialize_iterable():
    """Test python iterables of rows are serialized, and require the columns."""
    assert FeatureSerializer.serialize([[1, "a"], [2, "b"]], ["i", "s"], SERIALIZE_FEATURES) == [[1, "a"], [2, "b"]]
    # A generator of rows
    rows = ([value, "a"] for value in range(2))
    assert FeatureSerializer.serialize(rows, ["i", "s"], SERIALIZE_FEATURES) == [[0, "a"], [1, "a"]]
    # A single case given as a 1d list is serialized as one row
    assert FeatureSerializer.serialize([1, "a"], ["i", "s"], SERIALIZE_FEATURES) == [[1, "a"]]

    with pytest.raises(HowsoError, match="Columns must be provided with python Iterables"):
        FeatureSerializer.serialize([[1, "a"]], None, SERIALIZE_FEATURES)


@pytest.mark.parametrize("data", [
    pytest.param("abc", id="str"),
    pytest.param(5, id="int"),
    pytest.param(1.5, id="float"),
])
def test_serialize_unsupported_data(data: Any):
    """Test serializing data that is not a DataFrame, array or iterable of rows raises."""
    with pytest.raises(TypeError, match="Received unexpected data type for case data"):
        FeatureSerializer.serialize(data, ["i"], SERIALIZE_FEATURES)


def test_serialize_date_and_time_columns():
    """Test datetimes, dates and times are serialized to the format of each feature, and nulls to None."""
    features = {
        "datetime": _feature(FeatureType.DATETIME, {"timezone": "UTC"}, date_time_format=ISO_8601_FORMAT + "%z"),
        "date": _feature(FeatureType.DATE, date_time_format="%m/%d/%Y"),
        "time": _feature(FeatureType.TIME),
    }
    df = pd.DataFrame({
        "datetime": pd.to_datetime(["2020-01-02T03:04:05", None]).tz_localize("UTC"),
        "date": [datetime.date(2020, 1, 2), None],
        "time": [datetime.time(1, 1, 1), None],
    })
    expected = [["2020-01-02T03:04:05+0000", "01/02/2020", 3661.0], [None, None, None]]
    assert FeatureSerializer.serialize(df, None, features) == expected

    # The same values given as rows of python objects
    rows = [
        [datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=ZoneInfo("UTC")), datetime.date(2020, 1, 2),
         datetime.time(1, 1, 1)],
        [None, None, None],
    ]
    assert FeatureSerializer.serialize(rows, list(features), features) == expected


def test_serialize_timedelta_column():
    """Test timedelta columns of a DataFrame are serialized to python timedeltas."""
    features = {"a": _feature(FeatureType.TIMEDELTA, {"unit": "seconds"})}
    df = pd.DataFrame({"a": pd.to_timedelta([90, 0.5], unit="s")})
    result = FeatureSerializer.serialize(df, None, features)
    assert result == [[datetime.timedelta(seconds=90)], [datetime.timedelta(milliseconds=500)]]
    assert all(isinstance(row[0], datetime.timedelta) for row in result)


def test_serialize_datetime_format_warning():
    """Test values that do not match the datetime format of a feature only warn when asked to."""
    features = {"a": _feature(FeatureType.DATE, date_time_format="%Y-%m-%d")}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        FeatureSerializer.serialize([["2020/01/02"]], ["a"], features)

    with pytest.warns(UserWarning, match='"a" has values with an incorrect datetime format'):
        FeatureSerializer.serialize([["2020/01/02"]], ["a"], features, warn=True)


def test_serialize_json_columns():
    """Test container and tokenizable string values of JSON features are JSON encoded, and nulls left null."""
    features = {
        "container": _feature(FeatureType.CONTAINER, data_type="json"),
        "set": _feature(FeatureType.CONTAINER, {"coercion": "set"}, data_type="json"),
        "text": _feature(FeatureType.TOKENIZABLE_STRING, data_type="json"),
        # JSON features that were strings originally are already encoded
        "string": _feature(FeatureType.STRING, data_type="json"),
        # Containers of features that are not JSON are not encoded
        "other": _feature(FeatureType.CONTAINER),
    }
    data = [
        [{"a": [1, 2]}, {2}, "hello world!", '{"x": 1}', [1]],
        [[1, "b"], set(), "bye", "[]", {"y": 2}],
        [None, None, None, None, None],
        [float("nan"), pd.NA, float("nan"), None, None],
    ]
    assert FeatureSerializer.serialize(data, list(features), features) == [
        ['{"a": [1, 2]}', "[2]", '["hello", "world", "!"]', '{"x": 1}', [1]],
        ['[1, "b"]', "[]", '["bye"]', "[]", {"y": 2}],
        [None, None, None, None, None],
        [None, None, None, None, None],
    ]


def test_serialize_tokenizer():
    """Test tokenizable strings are tokenized by the given tokenizer, which must be a tokenizer."""
    features = {"text": _feature(FeatureType.TOKENIZABLE_STRING, data_type="json")}
    assert FeatureSerializer.serialize(
        [["a|b"], [None]], ["text"], features, tokenizer=_PipeTokenizer()
    ) == [['["a", "b"]'], [None]]

    with pytest.raises(ValueError, match="TokenizerProtocol"):
        FeatureSerializer.serialize(  # pyright: ignore[reportCallIssue]
            [["a|b"]], ["text"], features, tokenizer=object()  # pyright: ignore[reportArgumentType]
        )


# Deserialize

def test_deserialize_every_type():
    """Test cases with a column of every data type are deserialized to the values and dtype of each."""
    columns = [str(data_type) for data_type in COLUMN_SAMPLES]
    features = {str(data_type): sample[1] for data_type, sample in COLUMN_SAMPLES.items()}
    data = [list(row) for row in zip(*(sample[0] for sample in COLUMN_SAMPLES.values()), strict=True)]
    # As received from the engine
    data = json.loads(json.dumps(data))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = FeatureSerializer.deserialize(data, columns, features)

    assert df.columns.tolist() == columns
    assert df.index.equals(pd.RangeIndex(3))
    for data_type, (_, _, expected, is_expected_dtype) in COLUMN_SAMPLES.items():
        column = df[str(data_type)]
        assert is_expected_dtype(column.dtype), f"{data_type}: {column.dtype}"
        _assert_values(column, expected)


def test_deserialize_column_order():
    """Test columns of the DataFrame follow the order of the given columns, which map to row values by position."""
    features = SERIALIZE_FEATURES
    df = FeatureSerializer.deserialize([["a", 1.5, 1], ["b", 2.5, 2]], ("s", "f", "i"), features)
    assert df.columns.tolist() == ["s", "f", "i"]
    assert df["s"].tolist() == ["a", "b"]
    pd.testing.assert_series_equal(df["f"], pd.Series([1.5, 2.5], name="f"))
    pd.testing.assert_series_equal(df["i"], pd.Series([1, 2], dtype="int64", name="i"))


@pytest.mark.parametrize("data", [
    pytest.param(None, id="none"),
    pytest.param([], id="empty"),
])
def test_deserialize_without_cases(data: Any):
    """Test deserializing no cases is an empty DataFrame, which keeps its columns and their dtypes."""
    df = FeatureSerializer.deserialize(data, ["i", "f", "s"], SERIALIZE_FEATURES)
    assert df.empty
    assert df.columns.tolist() == ["i", "f", "s"]
    assert df["i"].dtype == "int64"
    assert df["f"].dtype == "float64"


def test_deserialize_without_columns():
    """Test deserializing rows without any values keeps one row per case."""
    df = FeatureSerializer.deserialize([[], []], [], SERIALIZE_FEATURES)
    assert df.shape == (2, 0)
    assert df.index.tolist() == [0, 1]


@pytest.mark.parametrize("features", [
    pytest.param(None, id="no_features"),
    pytest.param({}, id="empty_features"),
    pytest.param({"other": _feature(FeatureType.INTEGER, {"size": 1})}, id="other_features"),
])
def test_deserialize_columns_without_feature_attributes(features: dict[str, Any] | None):
    """Test columns without feature attributes keep their values, with the dtype pandas infers."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = FeatureSerializer.deserialize([[1, "a", 1.5], [2, None, 2.5]], ["x", "y", "z"], features)
    assert df.columns.tolist() == ["x", "y", "z"]
    pd.testing.assert_series_equal(df["x"], pd.Series([1, 2], name="x"))
    pd.testing.assert_series_equal(df["z"], pd.Series([1.5, 2.5], name="z"))
    _assert_values(df["y"], ["a", None])


def test_deserialize_index():
    """Test the given index is the index of the DataFrame, applied by position."""
    index = pd.Index(["x", "y"], name="idx")
    df = FeatureSerializer.deserialize([[1, "a"], [None, "b"]], ["i", "s"], SERIALIZE_FEATURES, index=index)
    assert df.index.equals(index)
    assert df.index.name == "idx"
    pd.testing.assert_series_equal(df["i"], pd.Series([1, pd.NA], index=index, dtype="Int64", name="i"))


@pytest.mark.parametrize("data", [
    pytest.param([[1, 1.5], [2]], id="short_row"),
    pytest.param([[1, 1.5], [2, 2.5, 3]], id="long_row"),
    pytest.param([[]], id="empty_row"),
])
def test_deserialize_row_length_mismatch(data: list[list[Any]]):
    """Test rows that do not have one value per column raise, before any row is consumed."""
    expected = [list(row) for row in data]
    with pytest.raises(ValueError, match="Every row must have 2 values"):
        FeatureSerializer.deserialize(data, ["i", "f"], SERIALIZE_FEATURES)
    assert data == expected


def test_deserialize_consumes_data():
    """Test the given rows are consumed as they are deserialized, so the values are never held twice."""
    data = [[1, 1.5, "a"], [2, 2.5, "b"]]
    df = FeatureSerializer.deserialize(data, ["i", "f", "s"], SERIALIZE_FEATURES)
    assert data == []
    assert df.shape == (2, 3)


def test_deserialize_duplicate_columns():
    """Test columns of the same name are each deserialized from their own values."""
    df = FeatureSerializer.deserialize([[1, 2, "a"], [3, None, "b"]], ["i", "i", "s"], SERIALIZE_FEATURES)
    assert df.columns.tolist() == ["i", "i", "s"]
    pd.testing.assert_series_equal(df.iloc[:, 0], pd.Series([1, 3], dtype="int64", name="i"))
    pd.testing.assert_series_equal(df.iloc[:, 1], pd.Series([2, pd.NA], dtype="Int64", name="i"))


def test_deserialize_unformattable_column():
    """Test a column that cannot be formatted keeps its values with a warning, other columns are still formatted."""
    with pytest.warns(UserWarning, match='Unable to format integer column "i"'):
        df = FeatureSerializer.deserialize([["x", "1.5"], [None, "2.5"]], ["i", "f"], SERIALIZE_FEATURES)
    _assert_values(df["i"], ["x", None])
    pd.testing.assert_series_equal(df["f"], pd.Series([1.5, 2.5], name="f"))


def test_deserialize_tokenizer():
    """Test tokenizable strings are detokenized by the given tokenizer."""
    features = {"text": _feature(FeatureType.TOKENIZABLE_STRING), "i": _feature(FeatureType.INTEGER, {"size": 8})}
    df = FeatureSerializer.deserialize(
        [[json.dumps(["a", "b"]), 1], [None, 2]], ["text", "i"], features, tokenizer=_PipeTokenizer()
    )
    _assert_values(df["text"], ["a|b", None])
    assert df["i"].tolist() == [1, 2]


def test_serialize_deserialize_json_round_trip():
    """Test container and tokenizable string values survive serialization to JSON and back."""
    features = {
        "container": _feature(FeatureType.CONTAINER, data_type="json"),
        "set": _feature(FeatureType.CONTAINER, {"coercion": "set"}, data_type="json"),
        "text": _feature(FeatureType.TOKENIZABLE_STRING, data_type="json"),
    }
    df = pd.DataFrame({
        "container": [{"a": [1, 2]}, None, [1, "b"]],
        "set": [{1, 2}, {3}, None],
        "text": ["a|b", None, "c"],
    })
    tokenizer = _PipeTokenizer()
    cases = FeatureSerializer.serialize(df, None, features, tokenizer=tokenizer)
    cases = json.loads(json.dumps(cases))
    result = FeatureSerializer.deserialize(cases, df.columns.tolist(), features, tokenizer=tokenizer)

    assert result.columns.tolist() == df.columns.tolist()
    for name in df.columns:
        _assert_values(result[name], df[name].tolist())


# Format DataFrame

def test_format_dataframe_every_type():
    """Test a DataFrame with a column of every data type is formatted to the values and dtype of each."""
    features = {str(data_type): sample[1] for data_type, sample in COLUMN_SAMPLES.items()}
    index = pd.Index(["x", "y", "z"], name="idx")
    df = pd.DataFrame({
        str(data_type): pd.Series(sample[0], index=index, dtype=object)
        for data_type, sample in COLUMN_SAMPLES.items()
    })
    df.columns.name = "features"
    expected_df = df.copy()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FeatureSerializer.format_dataframe(df, features)

    assert result is not df
    assert result.columns.equals(df.columns)
    assert result.columns.name == "features"
    assert result.index.equals(index)
    assert result.index.name == "idx"
    for data_type, (_, _, expected, is_expected_dtype) in COLUMN_SAMPLES.items():
        column = result[str(data_type)]
        assert is_expected_dtype(column.dtype), f"{data_type}: {column.dtype}"
        _assert_values(column, expected)
    # The given DataFrame is left as it was
    pd.testing.assert_frame_equal(df, expected_df)


def test_format_dataframe_columns_without_feature_attributes():
    """Test columns without feature attributes are kept as they are, in their position."""
    marker = object()
    df = pd.DataFrame({"x": [marker, "a"], "i": ["1", None], "y": [1.5, 2.5]})
    result = FeatureSerializer.format_dataframe(df, SERIALIZE_FEATURES)
    assert result.columns.tolist() == ["x", "i", "y"]
    assert result["x"].tolist() == [marker, "a"]
    pd.testing.assert_series_equal(result["i"], pd.Series([1, pd.NA], dtype="Int64", name="i"))
    pd.testing.assert_series_equal(result["y"], df["y"])


@pytest.mark.parametrize("make_df", [
    pytest.param(lambda: pd.DataFrame({"x": [1, 2], "y": ["a", "b"]}), id="no_feature_attributes"),
    pytest.param(lambda: pd.DataFrame({"i": pd.Series([1, 2], dtype="int64"), "f": [1.5, 2.5], "s": ["a", "b"]}),
                 id="already_formatted"),
    pytest.param(lambda: pd.DataFrame({"i": pd.Series([], dtype="int64")}), id="no_rows"),
    pytest.param(pd.DataFrame, id="empty"),
])
def test_format_dataframe_returns_frame_that_needs_no_formatting(make_df: Callable[[], pd.DataFrame]):
    """Test a DataFrame whose columns all need no formatting is returned as is, never rebuilt."""
    df = make_df()
    assert FeatureSerializer.format_dataframe(df, SERIALIZE_FEATURES) is df


def test_format_dataframe_duplicate_columns():
    """Test columns of the same name are each formatted from their own values."""
    df = pd.DataFrame([["1", "2", "a"], ["3", None, "b"]], columns=["i", "i", "s"])
    result = FeatureSerializer.format_dataframe(df, SERIALIZE_FEATURES)
    assert result.columns.tolist() == ["i", "i", "s"]
    pd.testing.assert_series_equal(result.iloc[:, 0], pd.Series([1, 3], dtype="int64", name="i"))
    pd.testing.assert_series_equal(result.iloc[:, 1], pd.Series([2, pd.NA], dtype="Int64", name="i"))
    assert result["s"].tolist() == ["a", "b"]


def test_format_dataframe_unformattable_column():
    """Test a column that cannot be formatted is kept with a warning, other columns are still formatted."""
    df = pd.DataFrame({"i": ["x", "2"], "f": ["1.5", "2.5"]})
    with pytest.warns(UserWarning, match='Unable to format integer column "i"'):
        result = FeatureSerializer.format_dataframe(df, SERIALIZE_FEATURES)
    assert result["i"].tolist() == ["x", "2"]
    pd.testing.assert_series_equal(result["f"], pd.Series([1.5, 2.5], name="f"))


def test_format_dataframe_tokenizer():
    """Test tokenizable strings are detokenized by the given tokenizer."""
    features = {"text": _feature(FeatureType.TOKENIZABLE_STRING)}
    df = pd.DataFrame({"text": [json.dumps(["a", "b"]), None]})
    result = FeatureSerializer.format_dataframe(df, features, tokenizer=_PipeTokenizer())
    _assert_values(result["text"], ["a|b", None])
