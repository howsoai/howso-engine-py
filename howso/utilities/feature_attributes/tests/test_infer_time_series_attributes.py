"""Tests infer_feature_attributes with time series data (InferFeatureAttributesTimeSeries)."""
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from pprint import pprint
import random
from typing import Any
import warnings

import numpy as np
import pandas as pd
import pytest

from howso import client
from howso.engine import Trainee
from howso.utilities.feature_attributes import infer_feature_attributes
from howso.utilities.feature_attributes.base import InferFeatureAttributesBase, SingleTableFeatureAttributes
from howso.utilities.feature_attributes.suggestions import IFASuggestionCollector

root_path = (
    Path(client.__file__).parent.parent
)
data_path = root_path.joinpath("utilities/tests/data")
example_timeseries_path = data_path.joinpath("example_timeseries.csv")
mini_stock_data_path = data_path.joinpath("mini_stock_data.csv")

# Partially defined dictionary-1
features_1 = {
    "f1": {
        "bounds": {
            "allow_null": True,
            "max": 5103.08,
            "min": 20.08
        },
        "type": "continuous"
    },
    "f2": {
        "bounds": {
            "allow_null": True,
            "max": 6103,
            "min": 0
        },
        "time_series": True,
        "type": "continuous"
    },
}


# Partially defined "ordered" dict
features_2 = OrderedDict(
    (f_name, features_1[f_name]) for f_name in features_1
)


def test_infer_features_attributes_single_ID():
    """Litmus test for infer feature types for iris dataset."""
    df = pd.read_csv(example_timeseries_path)

    # Define time format
    time_format = "%Y%m%d"

    # Identify id-feature and time-feature
    id_feature_name = "ID"
    time_feature_name = "date"

    expected_types = {
        "ID": "nominal",
        "f1": "continuous",
        "f2": "continuous",
        "f3": "continuous",
        "date": "continuous"
    }
    features = infer_feature_attributes(
        df,
        time_feature_name=time_feature_name,
        id_feature_name=id_feature_name,
        datetime_feature_formats={time_feature_name: time_format},
        include_sample=True,
        enable_suggestions=False
    )

    for feature, attributes in features.items():
        print(feature)
        assert expected_types[feature] == attributes["type"]
        assert "sample" in attributes and attributes["sample"] is not None


def test_infer_features_attributes_multiple_ID():
    """Litmus test for infer feature types for iris dataset with multiple ID features."""
    df = pd.read_csv(example_timeseries_path)
    df["ID2"] = df["ID"].copy()

    # Define time format
    time_format = "%Y%m%d"

    # Identify id-feature and time-feature
    id_feature_name = ["ID", "ID2"]
    time_feature_name = "date"

    expected_types = {
        "ID": "nominal",
        "ID2": "nominal",
        "f1": "continuous",
        "f2": "continuous",
        "f3": "continuous",
        "date": "continuous"
    }
    features = infer_feature_attributes(
        df,
        time_feature_name=time_feature_name,
        id_feature_name=id_feature_name,
        datetime_feature_formats={time_feature_name: time_format},
        enable_suggestions=False
    )

    for feature, attributes in features.items():
        print(feature)
        assert expected_types[feature] == attributes["type"]

    assert features["ID"]["id_feature"] is True
    assert features["ID2"]["id_feature"] is True


def test_set_rate_delta_boundaries():
    """Test infer_feature_attributes for time series with rate/delta boundaries set."""
    df = pd.read_csv(example_timeseries_path)

    # Define time format
    time_format = "%Y%m%d"

    # Identify id-feature and time-feature
    id_feature_name = "ID"
    time_feature_name = "date"

    # Test overwrite order 0
    rate_boundaries = {"f3": {"min": {"0": 1234.5678, "1": 12345}, "max": {"0": 5678.1234}}}
    delta_boundaries = {"date": {"min": {"0": 8765.4321}, "max": {"0": 4321.8765, "1": 54321}}}

    features = infer_feature_attributes(
        df,
        time_feature_name=time_feature_name,
        id_feature_name=id_feature_name,
        datetime_feature_formats={time_feature_name: time_format},
        rate_boundaries=rate_boundaries,
        delta_boundaries=delta_boundaries,
        enable_suggestions=False
    )

    # Make sure that order 0 was overwritten for rate/delta min & max
    assert features["f3"]["time_series"]["rate_min"][0] == rate_boundaries["f3"]["min"]["0"]
    assert features["f3"]["time_series"]["rate_max"][0] == rate_boundaries["f3"]["max"]["0"]
    assert features["date"]["time_series"]["delta_min"][0] == delta_boundaries["date"]["min"]["0"]
    assert features["date"]["time_series"]["delta_max"][0] == delta_boundaries["date"]["max"]["0"]

    # Make sure that order 1 was ignored
    assert len(features["f3"]["time_series"]["rate_min"]) == 1
    assert len(features["f3"]["time_series"]["rate_max"]) == 1
    assert len(features["date"]["time_series"]["delta_min"]) == 1
    assert len(features["date"]["time_series"]["delta_max"]) == 1

    # If a boundary type is mismatched, a warning should be raised and the value should be ignored
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rate_boundaries = {"date": {"min": {"0": 1234.5678, "1": 12345}, "max": {"0": 5678.1234}}}
        delta_boundaries = {"f3": {"min": {"0": 8765.4321}, "max": {"0": 4321.8765, "1": 54321}}}
        features = infer_feature_attributes(
            df,
            time_feature_name=time_feature_name,
            id_feature_name=id_feature_name,
            datetime_feature_formats={time_feature_name: time_format},
            rate_boundaries=rate_boundaries,
            delta_boundaries=delta_boundaries,
            enable_suggestions=False
        )
        assert "rate_min" not in features["date"]["time_series"]
        assert "rate_max" not in features["date"]["time_series"]
        assert "delta_min" not in features["f3"]["time_series"]
        assert "delta_max" not in features["f3"]["time_series"]


@pytest.mark.parametrize(
    ("universal_value", "expected"),
    [
        (True, True),
        (False, False),
        (None, None),
    ]
)
def test_time_feature_is_universal(universal_value, expected):
    """Validates that time_feature_is_universal is working as expected."""
    df = pd.read_csv(example_timeseries_path)

    # Define time format
    time_format = "%Y%m%d"
    # Identify id-feature and time-feature
    id_feature_name = "ID"
    time_feature_name = "date"

    features = infer_feature_attributes(
        df,
        time_feature_name=time_feature_name,
        id_feature_name=id_feature_name,
        datetime_feature_formats={time_feature_name: time_format},
        time_feature_is_universal=universal_value,
        enable_suggestions=False
    )

    assert features[time_feature_name]["time_series"].get("universal") == expected


def test_infer_features_attributes_tight_bounds_dependent_functionality():
    """Test tight bounds and dependent features functionality for time series IFA."""
    df = pd.read_csv(example_timeseries_path)

    # Define time format
    time_format = "%Y%m%d"

    # Identify id-feature and time-feature
    id_feature_name = "ID"
    time_feature_name = "date"

    features = infer_feature_attributes(
        df,
        dependent_features={"f1": ["f2"]},
        tight_bounds=["f3"],
        time_feature_name=time_feature_name,
        id_feature_name=id_feature_name,
        datetime_feature_formats={time_feature_name: time_format},
        include_sample=True,
        enable_suggestions=False
    )

    f3_max = df["f3"].max()
    f3_min = df["f3"].min()

    assert features["f1"]["dependent_features"] == ["f2"]
    assert features["f3"]["bounds"]["max"] == f3_max
    assert features["f3"]["bounds"]["min"] == f3_min


def test_invalid_time_feature_format():
    """Validates that an invalid time feature date_time_format raises."""
    df = pd.read_csv(example_timeseries_path)
    time_feature_name = "date"

    with pytest.raises(ValueError, match="does not match the data"), warnings.catch_warnings():
        # warnings are expected
        warnings.filterwarnings("ignore")
        infer_feature_attributes(
            df,
            time_feature_name=time_feature_name,
            id_feature_name="ID",
            datetime_feature_formats={time_feature_name: "%Y-%m-%dT%H"},  # invalid format
            enable_suggestions=False
        )


def test_time_feature_declared_not_datetime():
    """Validates that declaring the time feature as not a date/time raises."""
    df = pd.read_csv(example_timeseries_path)
    with pytest.raises(ValueError, match="time_feature_name cannot be declared as not a date/time"):
        infer_feature_attributes(
            df,
            time_feature_name="date",
            id_feature_name="ID",
            datetime_feature_formats={"date": False},
            enable_suggestions=False
        )


@pytest.mark.parametrize("label_type", [None, "continuous"])
def test_datetime_feature_formats_false_time_series(label_type):
    """Validates that a `False` datetime format keeps a date-like string feature as a string."""
    df = pd.read_csv(example_timeseries_path)
    df["label"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        features = infer_feature_attributes(
            df,
            time_feature_name="date",
            id_feature_name="ID",
            datetime_feature_formats={"date": "%Y%m%d", "label": False},
            types={"label": label_type} if label_type else None,
            enable_suggestions=False
        )
    assert features["label"]["data_type"] != "formatted_date_time"
    assert "date_time_format" not in features["label"]


@pytest.mark.parametrize("data, types, expected_types, is_valid", [
    (pd.DataFrame({"a": [0, 1, 2, 3, 4, 5], "b": [3, 4, 5, 6, 7, 8]}), dict(b="continuous"), dict(b="continuous"),
     True),
    (pd.DataFrame({"a": [0, 1, 2, 3, 4, 5], "b": [3, 4, 5, 6, 7, 8]}), dict(a="nominal"), dict(a="continuous"), True),
    (pd.DataFrame({"a": [0, 1, 2, 3, 4, 5, 6, 7], "b": [3, 4, 5, 6, 7, 8, 9, 1]}), dict(b="nominal"),
     dict(b="nominal"), True),
    (pd.DataFrame({"a": [True, False, False, True], "b": [False, True, False, True]}), dict(b="continuous"),
     dict(b="nominal"), True),
])
def test_preset_feature_types(data, types, expected_types, is_valid):
    """Test that infer_feature_attributes correctly presets feature types with the `types` parameter."""
    features = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if is_valid:
            features = infer_feature_attributes(data, types=types, time_feature_name="a", enable_suggestions=False)
            for feature_name, expected_type in expected_types.items():
                # Make sure it is the correct type
                assert features[feature_name]["type"] == expected_type
                # All features in this test, including nominals, should have bounds (at the very least: `allow_null`)
                assert "allow_null" in features[feature_name].get("bounds", {}).keys()
        else:
            with pytest.raises(ValueError):
                infer_feature_attributes(data, types=types, enable_suggestions=False)


def test_lags():
    """Validates that `lags` can be set as an argument for time series IFA."""
    df = pd.read_csv(example_timeseries_path)

    # The below should not raise any exceptions
    lags = {"date": 0}
    fa = infer_feature_attributes(df, time_feature_name="date", id_feature_name="ID", lags=lags,
                                  enable_suggestions=False)
    Trainee(features=fa)

    # Ensure that an invalid lags value raises a helpful TypeError
    with pytest.raises(TypeError):
        fa = infer_feature_attributes(df, time_feature_name="date", id_feature_name="ID", lags={"date": "0"},
                                      enable_suggestions=False)


def test_lags_num_lags_confusion():
    """Validates that passing one of `lags`/`num_lags` the other's type raises a helpful TypeError."""
    df = pd.read_csv(example_timeseries_path)

    # `lags` takes a list or dict; an int is almost certainly a `num_lags` value.
    with pytest.raises(TypeError, match=r"`lags` must be a list or dict.*Did you mean `num_lags`\?"):
        infer_feature_attributes(df, time_feature_name="date", id_feature_name="ID", lags=3, enable_suggestions=False)

    # ...and the mirror case.
    with pytest.raises(TypeError, match=r"`num_lags` must be an int or dict.*Did you mean `lags`\?"):
        infer_feature_attributes(df, time_feature_name="date", id_feature_name="ID", num_lags=[1, 3, 5],
                                 enable_suggestions=False)

    # Other unsupported types still raise, just without the cross-reference.
    with pytest.raises(TypeError, match=r"`lags` must be a list or dict"):
        infer_feature_attributes(df, time_feature_name="date", id_feature_name="ID", lags="3",
                                 enable_suggestions=False)


def test_nominal_vs_continuous_detection():
    """Test that IFA correctly determines nominal vs. continuous features in time series data."""
    # Time-series data with 4756 cases, 41 series; avg. 116 cases/series; sqrt(116) ~= 10.77
    df = pd.read_csv(example_timeseries_path)
    # Add a new integer column with n_uniques > sqrt(avg_n_cases_per_series) -- should be continuous
    series = np.resize(np.arange(11), len(df))
    np.random.shuffle(series)
    df["f4"] = series
    # Add a new integer column with n_uniques < sqrt(avg_n_cases_per_series) -- should be nominal
    series = np.resize(np.arange(10), len(df))
    np.random.shuffle(series)
    df["f5"] = series
    # Ensure that feature types were properly inferred
    features = infer_feature_attributes(df, id_feature_name="ID", time_feature_name="date", enable_suggestions=False)
    assert features["f4"]["type"] == "continuous"
    assert features["f5"]["type"] == "nominal"
    # Ensure that pre-setting feature types overrides this logic
    features = infer_feature_attributes(df, id_feature_name="ID", time_feature_name="date",
                                        types={"f4": "nominal", "f5": "continuous"}, enable_suggestions=False)
    assert features["f5"]["type"] == "continuous"
    assert features["f4"]["type"] == "nominal"


@pytest.mark.parametrize(
    "data_type, value",
    [
        ("json", ['{"potion": 5, "gauntlet": 2}', '{"staff": 1, "potion": 2}']),
        ("yaml", ["potion: 5\ngauntlet: 2", "staff: 1\npotion: 2"]),
    ],
)
def test_semi_structured_features(data_type: str, value: list[str]):
    """Test that IFA detects semi structured features."""
    df = pd.DataFrame([
        {"class": "Fighter", "turn": 1, "hp": 100, "magic": 0, "inventory": value[0]},
        {"class": "Fighter", "turn": 2, "hp": 70, "magic": 0, "inventory": value[1]},
        {"class": "Mage", "turn": 1, "hp": 100, "magic": 100, "inventory": value[0]},
        {"class": "Mage", "turn": 2, "hp": 100, "magic": 85, "inventory": value[1]},
    ])

    features = infer_feature_attributes(
        df,
        time_feature_name="turn",
        id_feature_name="class",
        num_lags=3,
        enable_suggestions=False
    )
    assert features["inventory"]["type"] == "continuous"
    assert features["inventory"]["data_type"] == data_type
    assert features["inventory"]["original_type"] == {"data_type": "string"}
    assert "type" not in features["inventory"]["time_series"]
    assert features["inventory"]["time_series"]["num_lags"] == 3


def test_digit_string_time_feature():
    """Test that a time feature of digit strings gets deltas, unlike other continuous strings."""
    df = pd.DataFrame({
        "id": [1, 1, 1, 2, 2, 2],
        "date": ["20100131", "20100228", "20100331"] * 2,
        "name": ["alice", "alicia", "alice", "bob", "rob", "bob"],
    })
    features = infer_feature_attributes(df, time_feature_name="date", id_feature_name="id",
                                        types={"name": "continuous"}, enable_suggestions=False)
    assert features["date"]["data_type"] == "string"
    assert features["date"]["time_series"]["type"] == "delta"
    assert features["date"]["time_series"]["time_feature"] is True
    assert "delta_min" in features["date"]["time_series"]
    assert features["name"]["data_type"] == "string"
    assert features["name"]["time_series"] == {}


def test_time_series_features_pandas():
    valid = SingleTableFeatureAttributes.from_json(json_path=data_path.joinpath("example_timeseries.features.json"))

    df = pd.read_csv(data_path.joinpath("example_timeseries.csv"))
    features = infer_feature_attributes(
        df,
        id_feature_name="ID",
        time_feature_name="date",
        datetime_feature_formats={"date": "%Y%m%d"},
        enable_suggestions=False
    )
    pprint(pprint(features))

    for feature, attrs in features.items():
        if "time_series" in attrs:
            assert "time_series" in valid[feature]
            if valid[feature]["time_series"]["type"] == "rate":
                assert attrs["time_series"]["type"] == "rate"
                assert valid[feature]["time_series"]["rate_min"] == attrs["time_series"]["rate_min"]
                assert valid[feature]["time_series"]["rate_max"] == attrs["time_series"]["rate_max"]
            elif valid[feature]["time_series"]["type"] == "delta":
                assert attrs["time_series"]["type"] == "delta"
                assert valid[feature]["time_series"]["delta_min"] == attrs["time_series"]["delta_min"]
                assert valid[feature]["time_series"]["delta_max"] == attrs["time_series"]["delta_max"]
            else:
                raise ValueError(f"Invalid time-series type: {valid[feature]['time_series']['type']} for {feature=}.")


def test_time_series_features_pandas_native_date():
    valid = SingleTableFeatureAttributes.from_json(json_path=data_path.joinpath("example_timeseries.features.json"))

    df = pd.read_csv(data_path.joinpath("example_timeseries.csv"))
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")

    features = infer_feature_attributes(
        df,
        id_feature_name = "ID",
        time_feature_name="date",
        enable_suggestions=False
    )
    pprint(pprint(features))

    for feature, attrs in features.items():
        if "time_series" in attrs:
            assert "time_series" in valid[feature]
            if valid[feature]["time_series"]["type"] == "rate":
                assert attrs["time_series"]["type"] == "rate"
                assert valid[feature]["time_series"]["rate_min"] == attrs["time_series"]["rate_min"]
                assert valid[feature]["time_series"]["rate_max"] == attrs["time_series"]["rate_max"]
            elif valid[feature]["time_series"]["type"] == "delta":
                assert attrs["time_series"]["type"] == "delta"
                assert valid[feature]["time_series"]["delta_min"] == attrs["time_series"]["delta_min"]
                assert valid[feature]["time_series"]["delta_max"] == attrs["time_series"]["delta_max"]
            else:
                raise ValueError(f"Invalid time-series type: {valid[feature]['time_series']['type']} for {feature=}.")


@pytest.mark.parametrize("id_feature_name", [None, "ID", ["ID", "ID2"]])
@pytest.mark.parametrize("datetime_time", [False, True])
def test_time_series_bounds_ignore_unique_time_row_order(id_feature_name, datetime_time):
    """Unique-time permutations preserve bounds without mutating data or relying on index labels."""
    df = pd.DataFrame({"time": [0., 1., 3., 6.], "value": [2., 7., 3., 15.]})
    if id_feature_name is not None:
        df = pd.concat([df.assign(ID="a", ID2="x"), (df * 2).assign(ID="b", ID2="x")])
        if isinstance(id_feature_name, list):
            df = pd.concat([df, df.iloc[:4].assign(ID2="y", value=[10., 4., 8., 20.])])
    # Deliberately nonunique labels, unrelated to time or series order.
    df.index = [1, 0] * (len(df) // 2)
    kwargs = dict(
        time_feature_name="time",
        id_feature_name=id_feature_name,
        types={"value": "continuous"},
        enable_suggestions=False,
    )
    for ts_type in ("rate", "delta"):
        expected = infer_feature_attributes(df, time_series_type_default=ts_type, **kwargs)
        data = df.copy(deep=True)
        if datetime_time:
            # This format's lexical order differs from chronological order across the month boundary.
            data["time"] = (pd.Timestamp("2024-01-31 23:59:59") + pd.to_timedelta(data["time"], unit="s"))
            data["time"] = data["time"].dt.strftime("%d/%m/%Y %H:%M:%S")
        for shuffled in (data.iloc[::-1], data.sample(frac=1, random_state=42)):
            original = shuffled.copy(deep=True)
            actual = infer_feature_attributes(
                shuffled,
                time_series_type_default=ts_type,
                datetime_feature_formats={"time": "%d/%m/%Y %H:%M:%S"} if datetime_time else None,
                default_time_zone="UTC",
                **kwargs,
            )
            for feature, bound_type in (("time", "delta"), ("value", ts_type)):
                for bound in ("min", "max"):
                    key = f"{bound_type}_{bound}"
                    assert actual[feature]["time_series"][key] == expected[feature]["time_series"][key]
            pd.testing.assert_frame_equal(shuffled, original)


@pytest.mark.parametrize("id_feature_name", ["ID", ["ID", "ID2"]])
@pytest.mark.parametrize("other_id", ["b", pd.Timestamp("2024-01-01")])
@pytest.mark.parametrize("datetime_time", [False, True])
def test_time_series_bounds_with_mixed_type_ids(id_feature_name, other_id, datetime_time, monkeypatch):
    """Public inference groups heterogeneous IDs without requiring them to be sortable."""
    # Keep random datetime detection of heterogeneous IDs out of this bounds regression.
    monkeypatch.setattr(InferFeatureAttributesBase, "_is_iso8601_datetime_column", lambda self, feature: False)
    df = pd.DataFrame(
        {"ID": [1, "a", other_id] * 3, "ID2": ["x"] * 9,
         "time": [3., 6., 3., 0., 0., 0., 1., 2., 1.],
         "value": [9., 19., 29., 0., 10., 20., 2., 15., 24.]},
    )
    if datetime_time:
        # Cross a month boundary so lexical and chronological order differ.
        df["time"] = pd.Timestamp("2024-01-31 23:59:59") + pd.to_timedelta(df["time"], unit="s")
        df["time"] = df["time"].dt.strftime("%d/%m/%Y %H:%M:%S")
    original = df.copy(deep=True)
    for ts_type in ("rate", "delta"):
        kwargs = dict(
            time_feature_name="time",
            id_feature_name=id_feature_name,
            types={"ID": "nominal", "value": "continuous"},
            time_invariant_features=["ID2"],
            time_series_type_default=ts_type,
            datetime_feature_formats={"time": "%d/%m/%Y %H:%M:%S"} if datetime_time else None,
            default_time_zone="UTC",
            enable_suggestions=False,
        )
        expected = infer_feature_attributes(df.assign(ID=["c", "a", "b"] * 3), **kwargs)
        actual = infer_feature_attributes(df, **kwargs)
        for feature in ("time", "value"):
            assert actual[feature]["time_series"] == expected[feature]["time_series"]
        pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("id_feature_name", [None, "ID", ["ID", "ID2"]])
@pytest.mark.parametrize("tie_values", [[2., 3., 4., 5., 6., 7.], [7., 6., 5., 4., 3., 2.]])
def test_time_series_bounds_preserve_equal_time_input_order(id_feature_name, tie_values):
    """Equal-time events retain their input order and use the 0.001 rate denominator."""
    df = pd.DataFrame(
        {"time": [2., *([1.] * len(tie_values)), 0.], "value": [9., *tie_values, 0.]},
        index=[1, 0] * 4,
    )
    if id_feature_name is not None:
        df = df.assign(ID="a", ID2="x")
    for ts_type in ("rate", "delta"):
        features = infer_feature_attributes(
            df,
            time_feature_name="time",
            id_feature_name=id_feature_name,
            types={"value": "continuous"},
            time_series_type_default=ts_type,
            enable_suggestions=False,
        )
        # Bounds reflect the input order of tied events.
        differences = np.diff([0., *tie_values, 9.])
        if ts_type == "rate":
            differences[1:-1] /= 0.001
        expected_min, expected_max = InferFeatureAttributesBase.infer_loose_feature_bounds(
            min(differences), max(differences)
        )
        assert features["value"]["time_series"][f"{ts_type}_min"] == pytest.approx([expected_min])
        assert features["value"]["time_series"][f"{ts_type}_max"] == pytest.approx([expected_max])


def test_missing_time():
    df = pd.DataFrame(
        {"time": [datetime.fromtimestamp(1234567890), None, datetime.fromtimestamp(1234567892)],
         "id": [1, 1, 1],
         "value": [1, 2, 3]}
    )
    features = infer_feature_attributes(df, time_feature_name="time", id_feature_name="id", default_time_zone="UTC",
                                        enable_suggestions=False)
    assert features is not None

def test_nominals_are_ignored_in_ifa_for_ts():
    """
    Ensure that nominals are never marked for a TS type in IFA.

    They should still have a "time_series" attribute dict though, so that lags
    can be stored there if necessary.
    """
    df = pd.read_csv(data_path.joinpath("mini_stock_data.csv"))

    # Add a nominal column that varies (this dataset's existing nominals are
    # all identical, and one is the ID feature.)
    action_map = {
        "BUY": 0.2,
        "HOLD": 0.6,
        "SELL": 0.2
    }
    df["ACTION"] = random.choices(list(action_map.keys()), weights=list(action_map.values()), k=len(df))

    # Also, add a semi-structured feature such as JSON for good measure. A
    # semi-structured data feature should also be ignored, even though it is
    # continuous.
    config_map = {
        '{"alpha": 0.1}': 0.1,
        '{"beta": 0.2}': 0.2,
        '{"gamma": 0.3}': 0.3,
        '{"delta": 0.4}': 0.4
    }
    df["CONFIG"] = random.choices(list(config_map.keys()), weights=list(config_map.values()), k=len(df))

    features = infer_feature_attributes(
        df,
        id_feature_name = "SERIES",
        time_feature_name="DATE",
        default_time_zone="UTC",
        enable_suggestions=False
    )

    # Verify that the semi-structured JSON continuous was set to continuous.
    assert features["CONFIG"]["type"] == "continuous" and features["CONFIG"]["data_type"] == "json"

    # Make sure continuous still work as expected...
    for feature in features.get_names(types=["continuous"]):
        # We do not wish to assert that semi-structured string-continuous features have time_series:type set.
        if features[feature]["data_type"] in {"json", "yaml", "amalgam", "string_mixable"}:
            continue
        assert "time_series" in features[feature]
        assert features[feature]["time_series"]["type"] in {"rate", "delta", "invariant"}

    # Are there any bad nominals? (the ID feature does not count)
    # Test that a "time_series" key exists, but that it does not contain a "type".
    nominals = set(features.get_names(types=["nominals"])) - {"SERIES" }
    bad_nominals = [
        feature for feature in nominals
        if (feature != "SERIES" and "time_series" not in features[feature]) or "type" in features[feature]["time_series"]
    ]
    print(", ".join(bad_nominals))
    assert bool(bad_nominals) is False


def test_nominal_id_feature():
    """Validates that IFA can handle nominal ID features."""
    df = pd.read_csv(mini_stock_data_path)

    # Identify the ID feature
    id_feature_name = "DATE"

    features = infer_feature_attributes(
        df,
        id_feature_name=id_feature_name,
        default_time_zone="UTC",
        enable_suggestions=False
    )
    assert "id_feature" in features[id_feature_name]
    features.validate(df, raise_errors=True)


def test_infer_time_invariant_features():
    """Test that `infer_feature_attributes` correctly infers time invariant features when none are provided."""
    data = {
        "ID1": ["a", "a", "a", "b", "b", "b"],
        "ID2": ["x", "x", "x", "y", "y", "y"],
        "time": [1, 2, 3, 1, 2, 3],
        "gender": ["male", "male", "male", "female", "female", "female"],
        "country": ["UK", "UK", "UK", "US", "US", "US"],
        "value": [11, 12, 15, 18, 23, 31],
        "balance": [1.0, 2.0, 3.0, 4.0, 4.9, 5.8],
    }
    df = pd.DataFrame(data)

    ifa_kwargs: dict[Any, Any] = dict(
        time_feature_name="time",
        id_feature_name=["ID1", "ID2"],
        default_time_zone="UTC",
    )

    features = infer_feature_attributes(df, **ifa_kwargs)  # pyright: ignore[reportArgumentType]

    # 4. Verify time invariant features are correct, others use defaults
    assert "time_series" not in features["gender"]
    assert "time_series" not in features["country"]


def test_infer_time_invariant_features_unhashable_values():
    """Test that unhashable values (e.g., lists) don't break time invariant feature inference."""
    data = {
        "ID1": ["a", "a", "a", "b", "b", "b"],
        "time": [1, 2, 3, 1, 2, 3],
        "invariant_list": [[1, 2], [1, 2], [1, 2], [3, 4], [3, 4], [3, 4]],
        "varying_list": [[1, 2], [1, 3], [1, 2], [3, 4], [3, 4], [3, 5]],
        "value": [11, 12, 15, 18, 23, 31],
    }
    df = pd.DataFrame(data)

    ifa_kwargs: dict[Any, Any] = dict(
        time_feature_name="time",
        id_feature_name="ID1",
        default_time_zone="UTC",
    )

    # Should not raise a TypeError due to the unhashable list values, but should warn
    # that these features could not be evaluated for time invariance.
    with pytest.warns(UserWarning, match="time_invariant_features"):
        features = infer_feature_attributes(df, **ifa_kwargs)  # pyright: ignore[reportArgumentType]

    # Since neither feature could be safely evaluated, both are treated as time series
    # features rather than guessed at.
    assert "time_series" in features["invariant_list"]
    assert "time_series" in features["varying_list"]

    # The user can still explicitly mark an unhashable feature as time invariant.
    features = infer_feature_attributes(
        df, **ifa_kwargs, time_invariant_features=["invariant_list"]  # pyright: ignore[reportArgumentType]
    )
    assert "time_series" not in features["invariant_list"]
    assert "time_series" in features["varying_list"]


def test_enable_suggestions_false_time_series():
    """enable_suggestions=False suppresses suggestion computation on the time series path."""
    df = pd.read_csv(example_timeseries_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        features = infer_feature_attributes(
            df,
            time_feature_name="date",
            id_feature_name="ID",
            datetime_feature_formats={"date": "%Y%m%d"},
            default_time_zone="UTC",
            enable_suggestions=False,
        )

    assert isinstance(features.suggestions, IFASuggestionCollector)
    assert len(features.suggestions.suggestions) == 0


def test_time_series_suggestions_collector_is_attached():
    """The time series IFA path must attach an IFASuggestionCollector to the result."""
    df = pd.read_csv(example_timeseries_path)
    features = infer_feature_attributes(
        df,
        time_feature_name="date",
        id_feature_name="ID",
        datetime_feature_formats={"date": "%Y%m%d"},
    )
    # Before the fix, features.suggestions returned the fallback string.
    assert isinstance(features.suggestions, IFASuggestionCollector)


def test_preserve_rare_values_time_series():
    """The rare-value distillation params are accepted and applied on the time series IFA path."""
    rng = np.random.default_rng(0)
    n_series, n_steps = 20, 100
    rows = []
    for sid in range(n_series):
        for t in range(n_steps):
            rows.append({
                "ID": f"s{sid}",
                "date": float(t),
                "value": float(rng.normal(100.0, 10.0)),
                # "rare" is significant on its own (count >= preserve_rare_values_min_cases) but
                # would drop below preserve_rare_values_distilled_min_cases after distillation,
                # making it a rare-value candidate.
                "cat": rng.choice(["a", "b", "c", "rare"], p=[0.4, 0.3, 0.27, 0.03]),
            })
    df = pd.DataFrame(rows)

    # Naming a feature with max_distilled_cases computes multipliers for its rare values.
    features = infer_feature_attributes(
        df,
        time_feature_name="date",
        id_feature_name="ID",
        max_distilled_cases=500,
        preserve_rare_values=["cat"],
        preserve_rare_values_min_cases=25,
        preserve_rare_values_distilled_min_cases=25,
        enable_suggestions=False,
    )
    assert "value_weight_multipliers" in features["cat"]

    # Rare values given with multipliers are funded by the other values of the feature.
    config = {"cat": [{"value": "rare", "multiplier": 5}]}
    features = infer_feature_attributes(
        df,
        time_feature_name="date",
        id_feature_name="ID",
        preserve_rare_values=config,
        enable_suggestions=False,
    )
    assert "value_weight_multipliers" in features["cat"]


def test_time_series_fanout_suggestions(capsys):
    """Fanout suggestions are accessible and applicable on the time series IFA path."""
    rng = np.random.default_rng(42)
    n_products, n_series_per_product, n_steps = 4, 5, 20

    rows = []
    for pid in range(n_products):
        for sid in range(n_series_per_product):
            for t in range(n_steps):
                rows.append({
                    "series_id": f"s{pid}_{sid}",
                    "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=t),
                    "product_id": f"prod_{pid}",
                    "product_category": f"cat_{pid}",  # always same per product_id
                    "product_size": float(pid * 10),    # always same per product_id
                    "value": float(rng.normal(100.0, 10.0)),
                })
    df = pd.DataFrame(rows)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        features = infer_feature_attributes(
            df,
            time_feature_name="date",
            id_feature_name="series_id",
        )
    # Suggestions are summarized on the console, not shouted about as a warning, and the
    # summary is printed exactly once: by the outer time-series call, not by the inner inferrer too.
    assert not [w for w in record if "suggestions" in str(w.message).lower()]
    summary = capsys.readouterr().out
    assert summary.count("Feature Attributes Summary") == 1
    assert "fan-out feature" in summary

    assert isinstance(features.suggestions, IFASuggestionCollector)
    assert "fanout_features" in features.suggestions.suggestions

    fof_map = features.suggestions.fanout_features.get_fanout_feature_map()
    assert len(fof_map) > 0

    # Applying the suggestion should write fanout_on to the affected features.
    features.apply_suggestion("fanout_features")
    fanout_on_values = [
        v for f in features.values()
        for v in f.get("fanout_on", [])
    ]
    assert len(fanout_on_values) > 0
