"""Tests the validation of the options given to `infer_feature_attributes`."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
import pytest

from howso.utilities.feature_attributes import infer_feature_attributes
from howso.utilities.feature_attributes.infer_feature_attributes import InferTimeSeriesOptions
from howso.utilities.feature_attributes.validation import (
    BOOLEAN_OPTIONS,
    CHOICE_OPTIONS,
    FEATURE_LIST_OPTIONS,
    INTEGER_OPTIONS,
    OPTION_CHECKS,
    OPTIONS_CHECKED_ELSEWHERE,
)

try:
    from howso.connectors.abstract_data import make_data_source
except (ModuleNotFoundError, ImportError):
    make_data_source = None


def test_every_option_is_validated():
    """
    Test that every declared option is listed in exactly one of the tables in `validation.py`.

    A failure for a newly declared option means it needs adding to one of those tables; the
    docstring of `validation.py` says which.
    """
    tables = {
        "BOOLEAN_OPTIONS": BOOLEAN_OPTIONS,
        "CHOICE_OPTIONS": CHOICE_OPTIONS,
        "FEATURE_LIST_OPTIONS": FEATURE_LIST_OPTIONS,
        "INTEGER_OPTIONS": INTEGER_OPTIONS,
        "OPTION_CHECKS": OPTION_CHECKS,
        "OPTIONS_CHECKED_ELSEWHERE": OPTIONS_CHECKED_ELSEWHERE,
    }
    declared = InferTimeSeriesOptions.__optional_keys__
    listed: dict[str, list[str]] = {}
    for table_name, table in tables.items():
        for option in table:
            listed.setdefault(option, []).append(table_name)
    assert sorted(declared - listed.keys()) == [], "Declared options missing from every table in validation.py"
    assert sorted(listed.keys() - declared) == [], "Options in validation.py that are not declared"
    assert {option: names for option, names in listed.items() if len(names) > 1} == {}, \
        "Options listed in more than one table in validation.py"


@pytest.fixture
def df() -> pd.DataFrame:
    """Get a small frame with an integer, a float, a nominal string, a date string and an ID feature."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "age": rng.integers(0, 90, 100),
        "height": rng.random(100),
        "color": rng.choice(["red", "blue"], 100),
        "date": pd.date_range("2020-01-01", periods=100, freq="D").astype(str),
        "id": rng.choice([1, 2], 100),
    })


@pytest.mark.parametrize(("options", "error", "match"), [
    # Feature name lists given a bool, a single name, or unknown names
    ({"tight_bounds": True}, TypeError, "`tight_bounds` must be a list of feature names, not True. To give every "
                                        "feature tight bounds, pass every feature name"),
    ({"tight_bounds": False}, TypeError, "`tight_bounds` must be a list of feature names, not False"),
    ({"tight_bounds": "age"}, TypeError, 'not the string "age". To name a single feature, pass `["age"]`'),
    ({"tight_bounds": {"age": True}}, TypeError, "`tight_bounds` must be a list of feature names, not a dict"),
    ({"tight_bounds": ["agee"]}, ValueError, "`tight_bounds` names features that are not in the data: `agee` "
                                             "(did you mean `age`?)"),
    ({"tight_bounds": ["zzz"]}, ValueError, "not in the data: `zzz`."),
    ({"mode_bound_features": True}, TypeError, "Omit it to allow mode bounds for every feature"),
    ({"mode_bound_features": "age"}, TypeError, "`mode_bound_features` must be a list of feature names"),
    ({"id_feature_name": True}, TypeError, "`id_feature_name` must be a feature name or a list of feature names"),
    ({"id_feature_name": "ID"}, ValueError, "`id_feature_name` names features that are not in the data: `ID`"),
    # Booleans
    ({"infer_bounds": ["age"]}, TypeError, "`infer_bounds` must be True or False, not a list. To give specific "
                                           "features tight bounds, pass their names in `tight_bounds`."),
    ({"include_sample": "false"}, TypeError, '`include_sample` must be True or False, not the string "false"'),
    ({"enable_suggestions": 1}, TypeError, "`enable_suggestions` must be True or False, not the int 1"),
    # Integers
    ({"max_workers": -1}, ValueError, "`max_workers` must be at least 0, not -1. Pass None to choose the number of "
                                      "workers automatically"),
    ({"max_rows_to_eval": 0}, ValueError, "`max_rows_to_eval` must be at least 1, not 0"),
    ({"max_distilled_cases": 1e5}, TypeError, "`max_distilled_cases` must be an int or None, not the float"),
    ({"max_distilled_cases": True}, TypeError, "`max_distilled_cases` must be an int or None, not True"),
    ({"memory_warning_threshold": "512"}, TypeError, "`memory_warning_threshold` must be an int or None"),
    ({"preserve_rare_values_min_cases": "15"}, TypeError, "`preserve_rare_values_min_cases` must be an int"),
    ({"preserve_rare_values_distilled_min_cases": 0}, ValueError,
     "`preserve_rare_values_distilled_min_cases` must be at least 1"),
    ({"default_time_zone": 5}, TypeError, "`default_time_zone` must be a time zone name"),
    # types
    ({"types": ["age"]}, TypeError, "`types` must be a dict"),
    ({"types": {"age": "categorical"}}, ValueError, '`types` gives `age` the unrecognized type "categorical"'),
    ({"types": {"nominal": "color"}}, TypeError, 'To give one feature that type, pass `["color"]`'),
    ({"types": {"categorical": ["color"]}}, ValueError, "`categorical` is not a feature type"),
    ({"types": {"colour": "nominal"}}, ValueError, "`types` names features that are not in the data: `colour` "
                                                   "(did you mean `color`?)"),
    ({"types": {"nominal": ["colour"]}}, ValueError, "`types` names features that are not in the data: `colour`"),
    # ordinal_feature_values
    ({"ordinal_feature_values": ["color"]}, TypeError, "`ordinal_feature_values` must be a dict"),
    ({"ordinal_feature_values": {"color": "rb"}}, TypeError, "The `ordinal_feature_values` entry for `color` must "
                                                             "be a list of its values"),
    ({"ordinal_feature_values": {"color": {"red", "blue"}}}, TypeError,
     "must be a list of its values, in order, not a set. A set has no order."),
    ({"ordinal_feature_values": {"size": ["s", "m"]}}, ValueError, "`ordinal_feature_values` names features"),
    # dependent_features
    ({"dependent_features": ["color"]}, TypeError, "`dependent_features` must be a dict"),
    ({"dependent_features": {"color": "age"}}, TypeError, 'To name a single feature, pass `["age"]`'),
    ({"dependent_features": {"color": ["weight"]}}, ValueError, "`dependent_features` names features that are not "
                                                                "in the data: `weight`"),
    ({"dependent_features": {"weight": ["color"]}}, ValueError, "`dependent_features` names features"),
    # datetime_feature_formats
    ({"datetime_feature_formats": "%Y-%m-%d"}, TypeError, "`datetime_feature_formats` must be a dict"),
    ({"datetime_feature_formats": {"date": True}}, TypeError, "The `datetime_feature_formats` entry for `date` must "
                                                              "be a format string"),
    ({"datetime_feature_formats": {"date": ("%Y-%m-%d",)}}, TypeError, "a (format, locale) pair"),
    ({"datetime_feature_formats": {"when": "%Y-%m-%d"}}, ValueError, "`datetime_feature_formats` names features"),
    # fanout_feature_map
    ({"fanout_feature_map": {"color": "age"}}, TypeError, "The fan-out features of `color` in `fanout_feature_map` "
                                                          "must be a list of feature names"),
    ({"fanout_feature_map": {"colour": ["age"]}}, ValueError, "`fanout_feature_map` names features"),
    ({"fanout_feature_map": [{"key_features": ["color"], "fanout_features": ["weight"]}]}, ValueError,
     "`fanout_feature_map` names features that are not in the data: `weight`"),
    # Time series options without a time feature
    ({"lags": [1]}, TypeError, "`lags` applies only to time series data; please also pass `time_feature_name`."),
    ({"num_lags": 2, "time_invariant_features": ["color"]}, TypeError,
     "`num_lags`, `time_invariant_features` apply only to time series data"),
])
def test_invalid_options(df: pd.DataFrame, options: dict[str, Any], error: type[Exception], match: str):
    """Test that each invalid option raises an error that names the option and what to pass instead."""
    with pytest.raises(error, match=re.escape(match)):
        infer_feature_attributes(df, **options)


@pytest.mark.parametrize("options", [
    {"tight_bounds": ("age",)},
    {"tight_bounds": {"age", "height"}},
    {"tight_bounds": np.array(["age"])},
    {"tight_bounds": pd.Index(["age"])},
    {"tight_bounds": []},
    {"mode_bound_features": []},
    {"id_feature_name": ["id"]},
    {"infer_bounds": np.bool_(False)},
    {"max_workers": np.int64(0)},
    {"memory_warning_threshold": None},
    {"max_distilled_cases": np.int32(1000)},
    {"types": {"nominal": ("color", "id"), "height": "continuous"}},
    {"ordinal_feature_values": {"color": ("blue", "red")}},
    {"dependent_features": {"color": ("age",)}},
    {"datetime_feature_formats": {"date": ["%Y-%m-%d", "en_US"]}},
    {"fanout_feature_map": {("color", "id"): ["age"]}},
])
def test_valid_options(df: pd.DataFrame, options: dict[str, Any]):
    """Test that each accepted form of an option passes validation."""
    infer_feature_attributes(df, enable_suggestions=False, **options)


def test_types_accepts_any_collection_of_names(df: pd.DataFrame):
    """Test that a type mapped to a tuple or set of names gives each of those features that type."""
    features = infer_feature_attributes(df, types={"nominal": ("age",), "continuous": {"id"}},
                                        enable_suggestions=False)
    assert features["age"]["type"] == "nominal"
    assert features["id"]["type"] == "continuous"


def test_validation_with_multiprocessing(df: pd.DataFrame):
    """Test that options are validated once, before features are split across processes."""
    with pytest.raises(TypeError, match="`tight_bounds` must be a list of feature names"):
        infer_feature_attributes(df, tight_bounds=True, max_workers=2)


@pytest.mark.parametrize(("options", "error", "match"), [
    ({"time_feature_name": "dat"}, ValueError, "`time_feature_name` is `dat`, which is not a feature in the data. "
                                               "Did you mean `date`?"),
    ({"tight_bounds": True}, TypeError, "`tight_bounds` must be a list of feature names, not True"),
    ({"id_feature_name": "ID"}, ValueError, "`id_feature_name` names features that are not in the data"),
    ({"time_invariant_features": True}, TypeError, "Omit it to have them inferred."),
    ({"time_invariant_features": ["colour"]}, ValueError, "`time_invariant_features` names features that are not "
                                                          "in the data: `colour` (did you mean `color`?)"),
    ({"time_feature_is_universal": "yes"}, TypeError, "`time_feature_is_universal` must be True, False or None"),
    ({"time_series_type_default": "rates"}, ValueError, '`time_series_type_default` must be one of "rate", '
                                                        '"delta", "covariate", not the string "rates"'),
    ({"time_series_types_override": {"height": "rates"}}, ValueError, "The `time_series_types_override` entry for "
                                                                      "`height` must be one of"),
    ({"time_series_types_override": {"weight": "delta"}}, ValueError, "`time_series_types_override` names features"),
    ({"lags": 3}, TypeError, "`lags` must be a list or dict, but a value of type int was provided. Did you mean "
                             "`num_lags`?"),
    ({"lags": True}, TypeError, "`lags` must be a list or dict"),
    ({"lags": [1, "2"]}, TypeError, "`lags` must be a list of ints"),
    ({"lags": {"height": "1"}}, TypeError, "The `lags` entry for `height` must be an int or a list of ints"),
    ({"lags": {"weight": [1]}}, ValueError, "`lags` names features that are not in the data: `weight`"),
    ({"num_lags": [1, 2]}, TypeError, "Did you mean `lags`?"),
    ({"num_lags": True}, TypeError, "`num_lags` must be an int or dict"),
    ({"num_lags": -1}, ValueError, "`num_lags` must be at least 0, not -1"),
    ({"num_lags": {"height": 1.5}}, TypeError, "The `num_lags` entry for `height` must be an int"),
    ({"num_lags": {"weight": 2}}, ValueError, "`num_lags` names features"),
    ({"orders_of_derivatives": 2}, TypeError, "`orders_of_derivatives` must be a dict of feature names to ints"),
    ({"orders_of_derivatives": {"height": -1}}, ValueError, "The `orders_of_derivatives` entry for `height` must "
                                                            "be at least 0"),
    ({"derived_orders": {"weight": 1}}, ValueError, "`derived_orders` names features"),
    ({"rate_boundaries": [1]}, TypeError, "`rate_boundaries` must be a dict"),
    ({"rate_boundaries": {"height": 0.5}}, TypeError, 'The `rate_boundaries` entry for `height` must be a dict '
                                                      'with "min" and/or "max"'),
    ({"delta_boundaries": {"height": {"minimum": {0: 1}}}}, ValueError, 'may have only "min" and "max", not '
                                                                        'minimum'),
    ({"delta_boundaries": {"height": {"min": 0.1}}}, TypeError, 'The "min" of the `delta_boundaries` entry for '
                                                                '`height` must be a dict'),
    ({"delta_boundaries": {"weight": {"min": {0: 1}}}}, ValueError, "`delta_boundaries` names features"),
])
def test_invalid_time_series_options(df: pd.DataFrame, options: dict[str, Any], error: type[Exception], match: str):
    """Test that each invalid time series option raises an error that names the option and what to pass instead."""
    options = {"time_feature_name": "date", "id_feature_name": "id", **options}
    with pytest.raises(error, match=re.escape(match)):
        infer_feature_attributes(df, **options)


@pytest.mark.skipif(make_data_source is None, reason="howso-engine-connectors not installed")
def test_invalid_options_abstract_data(df: pd.DataFrame):
    """Test that options are validated for AbstractData sources."""
    with pytest.raises(TypeError, match="`tight_bounds` must be a list of feature names, not True"):
        infer_feature_attributes(make_data_source(df), tight_bounds=True)
    with pytest.raises(ValueError, match="`types` names features that are not in the data: `colour`"):
        infer_feature_attributes(make_data_source(df), types={"colour": "nominal"})
