"""
Validation of the options given to :func:`~howso.utilities.infer_feature_attributes`.

Every option is checked once, before any feature is processed, by :func:`validate_infer_options`.
Each check raises a ``TypeError`` when an option is of the wrong form and a ``ValueError`` when it
is of the right form but holds an unusable value, such as a feature name that is not in the data.
Messages name the option, describe the value received with :func:`describe`, and say what to
pass instead.

Adding an option
----------------
Every option declared in ``InferOptions`` or ``InferTimeSeriesOptions`` (in
``infer_feature_attributes.py``) is listed in exactly one of the tables in this module;
``test_every_option_is_validated`` fails for an option listed in none of them.

1. Declare the option in ``InferOptions``, or in ``InferTimeSeriesOptions`` when it applies only
   to time series data. A time series option given without ``time_feature_name`` is rejected by
   :func:`~howso.utilities.infer_feature_attributes` without further work.
2. If the option takes one of these common forms, add it to the table for that form:

   =====================================  ==========================
   Form                                   Table
   =====================================  ==========================
   True or False                          :data:`BOOLEAN_OPTIONS`
   An int with a minimum                  :data:`INTEGER_OPTIONS`
   One of a fixed set of strings          :data:`CHOICE_OPTIONS`
   A list of feature names                :data:`FEATURE_LIST_OPTIONS`
   =====================================  ==========================

3. Otherwise, such as for a dict keyed by feature name, write a ``_check_<option>(parameter,
   value, feature_names)`` function in the "Checks for options of other forms" section and add it
   to :data:`OPTION_CHECKS`. The building blocks (:func:`check_feature_mapping`,
   :func:`check_feature_list`, :func:`check_int` and others) cover most of what such a check needs.
4. An option that can only be checked together with other options, such as one that conflicts
   with a feature's type, may be checked by the inferrer instead; list it, with where it is
   checked, in :data:`OPTIONS_CHECKED_ELSEWHERE`.
5. Add cases for the option to ``tests/test_parameter_validation.py``.

Options given as None, and options not given, pass every check, as None selects each option's
default.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence, Set as AbstractSet
from difflib import get_close_matches
from numbers import Integral, Real
from typing import Any, NamedTuple

import numpy as np

from howso.utilities.feature_attributes.suggestions import normalize_fanout_feature_map

# Accepted values
# ---------------

FEATURE_TYPES: tuple[str, ...] = ("continuous", "nominal", "ordinal")
"""The feature types accepted by ``types``."""

TIME_SERIES_TYPES: tuple[str, ...] = ("rate", "delta", "covariate")
"""The time series types accepted by ``time_series_type_default`` and ``time_series_types_override``."""


# Tables of options of common forms
# ---------------------------------
# Adding an option of one of these forms to its table is all that is needed to validate it.

class BooleanOption(NamedTuple):
    """How to check an option that takes True or False."""

    allow_none: bool = False
    """Whether None is accepted."""

    list_hint: str = ""
    """A sentence appended to the error message when the option is given a list of names."""


class IntegerOption(NamedTuple):
    """How to check an option that takes an int."""

    minimum: int
    """The smallest accepted value."""

    allow_none: bool = False
    """Whether None is accepted."""

    hint: str = ""
    """A sentence appended to the error message when the option is given a value below `minimum`."""


class FeatureListOption(NamedTuple):
    """How to check an option that takes a list of feature names."""

    allow_single: bool = False
    """Whether a single feature name, given as a string, is accepted."""

    bool_hint: str = ""
    """A sentence appended to the error message when the option is given True or False."""


BOOLEAN_OPTIONS: dict[str, BooleanOption] = {
    "attempt_infer_extended_nominals": BooleanOption(),
    "enable_suggestions": BooleanOption(),
    "include_extended_nominal_probabilities": BooleanOption(),
    "include_sample": BooleanOption(),
    "infer_bounds": BooleanOption(
        list_hint="To give specific features tight bounds, pass their names in `tight_bounds`."),
    "time_feature_is_universal": BooleanOption(allow_none=True),
}
"""The options that take True or False."""

INTEGER_OPTIONS: dict[str, IntegerOption] = {
    "max_distilled_cases": IntegerOption(minimum=1, allow_none=True),
    "max_rows_to_eval": IntegerOption(minimum=1),
    "max_workers": IntegerOption(
        minimum=0, allow_none=True,
        hint="Pass None to choose the number of workers automatically, or 0 to disable multiprocessing."),
    "memory_warning_threshold": IntegerOption(minimum=0, allow_none=True),
    "preserve_rare_values_distilled_min_cases": IntegerOption(minimum=1, allow_none=True),
    "preserve_rare_values_min_cases": IntegerOption(minimum=1, allow_none=True),
    "significance_threshold": IntegerOption(minimum=1, allow_none=True),
}
"""
The options that take an int.

The rare value thresholds are also checked, with :func:`check_integer_option`, before
``infer_feature_attributes`` compares them with each other.
"""

CHOICE_OPTIONS: dict[str, tuple[str, ...]] = {
    "time_series_type_default": TIME_SERIES_TYPES,
}
"""The options that take one of a fixed set of strings, mapped to the strings they accept."""

FEATURE_LIST_OPTIONS: dict[str, FeatureListOption] = {
    "id_feature_name": FeatureListOption(allow_single=True),
    "mode_bound_features": FeatureListOption(
        bool_hint="Omit it to allow mode bounds for every feature, or pass an empty list to allow them for none."),
    "tight_bounds": FeatureListOption(
        bool_hint="To give every feature tight bounds, pass every feature name; to give none, omit it."),
    "time_invariant_features": FeatureListOption(allow_single=True, bool_hint="Omit it to have them inferred."),
}
"""The options that take a list of feature names, each of which must be in the data."""

OPTIONS_CHECKED_ELSEWHERE: dict[str, str] = {
    "data_type_overrides": "InferFeatureAttributesBase._validate_data_type_parameters (base.py), which also checks "
                           "it against `types`, `text_features`, `ordinal_feature_values` and "
                           "`datetime_feature_formats`",
    "nominal_substitution_config": "the nominal detection engine, which reads it",
    "preserve_rare_values": "InferFeatureAttributesBase._validate_rare_value_parameters (base.py)",
    "preserve_rare_values_caps": "InferFeatureAttributesBase._validate_rare_value_parameters (base.py)",
    "text_features": "InferFeatureAttributesBase._validate_data_type_parameters (base.py), which also checks it "
                     "against `data_type_overrides`, `types`, `ordinal_feature_values` and "
                     "`datetime_feature_formats`",
}
"""The options that :func:`validate_infer_options` does not check, mapped to what checks them."""


# Building blocks
# ---------------

def describe(value: Any) -> str:
    """
    Describe a value for an error message, such as ``the string "age"`` or ``True``.

    Parameters
    ----------
    value : Any
        The value an option was given.

    Returns
    -------
    str
        A short description of the value that reads after "not" or "got".
    """
    if is_bool(value) or value is None:
        return str(value)
    if isinstance(value, str):
        return f'the string "{value}"'
    if isinstance(value, Real):
        return f"the {type(value).__name__} {value!r}"
    name = type(value).__name__
    return f"{'an' if name[0].lower() in 'aeiou' else 'a'} {name}"


def is_bool(value: Any) -> bool:
    """Get whether `value` is a Python or NumPy bool."""
    return isinstance(value, (bool, np.bool_))


def is_int(value: Any) -> bool:
    """Get whether `value` is a Python or NumPy integer, excluding bools."""
    return isinstance(value, Integral) and not is_bool(value)


def is_name_collection(value: Any) -> bool:
    """Get whether `value` is a collection that can hold feature names: not a string, bytes or mapping."""
    return isinstance(value, Collection) and not isinstance(value, (str, bytes, Mapping))


def check_known_features(parameter: str, names: Iterable[Any], feature_names: Collection[Any]) -> None:
    """
    Check that every name an option gives is a feature in the data.

    Parameters
    ----------
    parameter : str
        The option's name, for the error message.
    names : Iterable
        The feature names the option gives.
    feature_names : Collection
        The names of the features in the data.

    Raises
    ------
    ValueError
        If any name is not in `feature_names`. The message suggests the closest feature name for
        each, where one is similar.
    """
    unknown = [name for name in dict.fromkeys(names) if name not in feature_names]
    if not unknown:
        return
    candidates = [str(feature) for feature in feature_names]
    listed = []
    for name in unknown:
        close = get_close_matches(str(name), candidates, n=1)
        listed.append(f"`{name}` (did you mean `{close[0]}`?)" if close else f"`{name}`")
    raise ValueError(f"`{parameter}` names features that are not in the data: {', '.join(listed)}.")


def check_bool(parameter: str, value: Any, *, allow_none: bool = False, hint: str = "") -> None:
    """
    Check that an option is True or False.

    Parameters
    ----------
    parameter : str
        The option's name, for the error message.
    value : Any
        The option's value.
    allow_none : bool, default False
        Whether None is accepted.
    hint : str, optional
        A sentence appended to the error message.

    Raises
    ------
    TypeError
        If `value` is not a bool, or None where allowed.
    """
    if is_bool(value) or (allow_none and value is None):
        return
    expected = "True, False or None" if allow_none else "True or False"
    raise TypeError(f"`{parameter}` must be {expected}, not {describe(value)}.{f' {hint}' if hint else ''}")


def check_int(
    parameter: str,
    value: Any,
    *,
    minimum: int,
    allow_none: bool = False,
    feature: Any = None,
    hint: str = "",
) -> None:
    """
    Check that an option, or one feature's entry in it, is an integer of at least `minimum`.

    Parameters
    ----------
    parameter : str
        The option's name, for the error message.
    value : Any
        The option's value, or the feature's entry.
    minimum : int
        The smallest accepted value.
    allow_none : bool, default False
        Whether None is accepted.
    feature : Any, optional
        The feature whose entry `value` is, for the error message.
    hint : str, optional
        A sentence appended to the error message when `value` is below `minimum`.

    Raises
    ------
    TypeError
        If `value` is not an integer, or None where allowed.
    ValueError
        If `value` is less than `minimum`.
    """
    if allow_none and value is None:
        return
    subject = f"`{parameter}`" if feature is None else f"The `{parameter}` entry for `{feature}`"
    if not is_int(value):
        expected = "an int or None" if allow_none else "an int"
        raise TypeError(f"{subject} must be {expected}, not {describe(value)}.")
    if value < minimum:
        raise ValueError(f"{subject} must be at least {minimum}, not {value}.{f' {hint}' if hint else ''}")


def check_integer_option(parameter: str, options: Mapping[str, Any]) -> None:
    """
    Check an option listed in :data:`INTEGER_OPTIONS`, if it is given.

    Parameters
    ----------
    parameter : str
        The option's name.
    options : Mapping of str to Any
        The keyword arguments given to :func:`~howso.utilities.infer_feature_attributes`.

    Raises
    ------
    TypeError
        If the option is not an integer, or None where allowed.
    ValueError
        If the option is less than its minimum.
    """
    if parameter in options:
        rule = INTEGER_OPTIONS[parameter]
        check_int(parameter, options[parameter], minimum=rule.minimum, allow_none=rule.allow_none, hint=rule.hint)


def check_feature_list(
    parameter: str,
    value: Any,
    feature_names: Collection[Any],
    *,
    allow_single: bool = False,
    bool_hint: str = "",
) -> list[Any]:
    """
    Check an option that takes a list of feature names.

    Parameters
    ----------
    parameter : str
        The option's name, for the error message.
    value : Any
        The option's value, not None.
    feature_names : Collection
        The names of the features in the data.
    allow_single : bool, default False
        Whether a single feature name, given as a string, is accepted.
    bool_hint : str, optional
        A sentence appended to the error message when `value` is True or False.

    Returns
    -------
    list
        The named features.

    Raises
    ------
    TypeError
        If `value` is a bool, a string where one is not accepted, a mapping, or not a collection.
    ValueError
        If any name is not a feature in the data.
    """
    expected = "a feature name or a list of feature names" if allow_single else "a list of feature names"
    if isinstance(value, str) and allow_single:
        names = [value]
    elif isinstance(value, str):
        raise TypeError(f'`{parameter}` must be a list of feature names, not {describe(value)}. To name a single '
                        f'feature, pass `["{value}"]`.')
    elif is_name_collection(value):
        names = list(value)
    else:
        hint = bool_hint if is_bool(value) else ""
        raise TypeError(f"`{parameter}` must be {expected}, not {describe(value)}.{f' {hint}' if hint else ''}")
    check_known_features(parameter, names, feature_names)
    return names


def check_mapping(parameter: str, value: Any, form: str) -> Mapping[Any, Any]:
    """
    Check that an option is a mapping.

    Parameters
    ----------
    parameter : str
        The option's name, for the error message.
    value : Any
        The option's value, not None.
    form : str
        What the mapping should map, such as "of feature names to lists of feature names".

    Returns
    -------
    Mapping
        `value`.

    Raises
    ------
    TypeError
        If `value` is not a mapping.
    """
    if not isinstance(value, Mapping):
        raise TypeError(f"`{parameter}` must be a dict {form}, not {describe(value)}.")
    return value


def check_feature_mapping(
    parameter: str,
    value: Any,
    feature_names: Collection[Any],
    form: str,
) -> Mapping[Any, Any]:
    """
    Check that an option is a mapping whose keys are features in the data.

    Parameters
    ----------
    parameter : str
        The option's name, for the error message.
    value : Any
        The option's value, not None.
    feature_names : Collection
        The names of the features in the data.
    form : str
        What the mapping should map, such as "of feature names to lists of feature names".

    Returns
    -------
    Mapping
        `value`.

    Raises
    ------
    TypeError
        If `value` is not a mapping.
    ValueError
        If any key is not a feature in the data.
    """
    mapping = check_mapping(parameter, value, form)
    check_known_features(parameter, mapping, feature_names)
    return mapping


# Checks for options of other forms
# ---------------------------------
# Each check takes the option's name, its value (never None) and the names of the features in the
# data, and is listed in OPTION_CHECKS below.

def _check_time_zone(parameter: str, value: Any, feature_names: Collection[Any]) -> None:  # noqa: ARG001
    """
    Check ``default_time_zone``: the name of a time zone.

    Raises
    ------
    TypeError
        If it is not a string.
    """
    if not isinstance(value, str):
        raise TypeError(f'`{parameter}` must be a time zone name such as "America/New_York", not '
                        f"{describe(value)}.")


def _check_types(parameter: str, value: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``types``: feature names mapped to a feature type, and/or feature types mapped to feature names.

    Raises
    ------
    TypeError
        If it is not a mapping, or an entry is of neither form.
    ValueError
        If an entry gives an unrecognized feature type or names a feature that is not in the data.
    """
    types = check_mapping(parameter, value, 'of feature names to "continuous", "nominal" or "ordinal", or of '
                                            "those types to lists of feature names")
    valid = ", ".join(f'"{feature_type}"' for feature_type in FEATURE_TYPES)
    named: list[Any] = []
    for key, entry in types.items():
        if isinstance(entry, str):
            if entry in FEATURE_TYPES:
                named.append(key)
            elif key in FEATURE_TYPES:
                raise TypeError(f'`{parameter}` maps the type "{key}" to {describe(entry)}; a type maps to a list '
                                f'of feature names. To give one feature that type, pass `["{entry}"]`.')
            else:
                raise ValueError(f'`{parameter}` gives `{key}` the unrecognized type "{entry}"; the type must be '
                                 f"one of {valid}.")
        elif key in FEATURE_TYPES and is_name_collection(entry):
            named.extend(entry)
        elif is_name_collection(entry):
            raise ValueError(f"`{parameter}` maps `{key}` to a list, but `{key}` is not a feature type; only one of "
                             f"{valid} can map to a list of feature names.")
        else:
            raise TypeError(f"`{parameter}` must map a feature name to one of {valid}, or one of those types to a "
                            f"list of feature names; got `{key}` mapped to {describe(entry)}.")
    check_known_features(parameter, named, feature_names)


def _check_ordinal_feature_values(parameter: str, value: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``ordinal_feature_values``: feature names mapped to lists of their values, in order.

    Raises
    ------
    TypeError
        If it is not a mapping, or a feature's values are not an ordered collection.
    ValueError
        If it names a feature that is not in the data.
    """
    mapping = check_feature_mapping(parameter, value, feature_names,
                                    "of feature names to lists of their values, in order")
    for feature, values in mapping.items():
        if not is_name_collection(values) or isinstance(values, AbstractSet):
            hint = " A set has no order." if isinstance(values, AbstractSet) else ""
            raise TypeError(f"The `{parameter}` entry for `{feature}` must be a list of its values, in order, not "
                            f"{describe(values)}.{hint}")


def _check_dependent_features(parameter: str, value: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``dependent_features``: feature names mapped to lists of the features each depends on.

    Raises
    ------
    TypeError
        If it is not a mapping, or a feature's dependents are not a list of names.
    ValueError
        If it names a feature that is not in the data.
    """
    mapping = check_feature_mapping(parameter, value, feature_names,
                                    "of feature names to lists of the features each depends on")
    for feature, dependents in mapping.items():
        if isinstance(dependents, str):
            raise TypeError(f"The `{parameter}` entry for `{feature}` must be a list of feature names, not "
                            f'{describe(dependents)}. To name a single feature, pass `["{dependents}"]`.')
        if not is_name_collection(dependents):
            raise TypeError(f"The `{parameter}` entry for `{feature}` must be a list of feature names, not "
                            f"{describe(dependents)}.")
        check_known_features(parameter, dependents, feature_names)


def _check_datetime_feature_formats(parameter: str, value: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``datetime_feature_formats``: feature names mapped to a format, a (format, locale) pair, or False.

    Raises
    ------
    TypeError
        If it is not a mapping, or a feature's entry is of none of the accepted forms.
    ValueError
        If it names a feature that is not in the data.
    """
    mapping = check_feature_mapping(parameter, value, feature_names,
                                    "of feature names to a format string, a (format, locale) pair, or False")
    for feature, dt_format in mapping.items():
        if dt_format is None or dt_format is False or isinstance(dt_format, str):
            continue
        if (
            isinstance(dt_format, Sequence)
            and len(dt_format) == 2
            and all(isinstance(part, str) for part in dt_format)
        ):
            continue
        hint = (" Give a format string to parse it as a date/time, or False to declare it not a date/time."
                if is_bool(dt_format) else "")
        raise TypeError(f"The `{parameter}` entry for `{feature}` must be a format string, a (format, locale) pair "
                        f"of strings, or False, not {describe(dt_format)}.{hint}")


def _check_fanout_feature_map(parameter: str, value: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``fanout_feature_map``, in either of its accepted forms.

    Raises
    ------
    TypeError
        If it is of neither form, or a group's fan-out features are not a list of names.
    ValueError
        If it names a feature that is not in the data, or a list-form group is incomplete.
    """
    named: list[Any] = []
    for key_features, fanout_features in normalize_fanout_feature_map(value).items():
        if isinstance(key_features, tuple):
            named.extend(key_features)
        else:
            named.append(key_features)
        if isinstance(fanout_features, str):
            raise TypeError(f"The fan-out features of `{key_features}` in `{parameter}` must be a list of feature "
                            f'names, not {describe(fanout_features)}. To name a single feature, pass '
                            f'`["{fanout_features}"]`.')
        if not is_name_collection(fanout_features):
            raise TypeError(f"The fan-out features of `{key_features}` in `{parameter}` must be a list of feature "
                            f"names, not {describe(fanout_features)}.")
        named.extend(fanout_features)
    check_known_features(parameter, named, feature_names)


def _check_time_series_types_override(parameter: str, value: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``time_series_types_override``: feature names mapped to one of :data:`TIME_SERIES_TYPES`.

    Raises
    ------
    TypeError
        If it is not a mapping.
    ValueError
        If it names a feature that is not in the data or gives an unrecognized time series type.
    """
    valid = ", ".join(f'"{ts_type}"' for ts_type in TIME_SERIES_TYPES)
    mapping = check_feature_mapping(parameter, value, feature_names, f"of feature names to one of {valid}")
    for feature, ts_type in mapping.items():
        if ts_type not in TIME_SERIES_TYPES:
            raise ValueError(f"The `{parameter}` entry for `{feature}` must be one of {valid}, not "
                             f"{describe(ts_type)}.")


def _check_lags(parameter: str, value: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``lags``: a list of lag indices for every feature, or feature names mapped to an index or list of them.

    Raises
    ------
    TypeError
        If it is of neither form, or holds an index that is not an integer.
    ValueError
        If it names a feature that is not in the data.
    """
    if isinstance(value, dict):
        check_known_features(parameter, value, feature_names)
        for feature, feature_lags in value.items():
            if is_int(feature_lags) or (isinstance(feature_lags, list) and all(map(is_int, feature_lags))):
                continue
            raise TypeError(f"The `{parameter}` entry for `{feature}` must be an int or a list of ints, not "
                            f"{describe(feature_lags)}.")
        return
    if isinstance(value, list):
        if not all(map(is_int, value)):
            raise TypeError(f"`{parameter}` must be a list of ints, or a dict of feature names to an int or list of "
                            "ints.")
        return
    # An int here is almost always meant for `num_lags`
    hint = " Did you mean `num_lags`?" if is_int(value) else ""
    raise TypeError(f"`{parameter}` must be a list or dict, but a value of type {type(value).__name__} was "
                    f"provided.{hint}")


def _check_num_lags(parameter: str, value: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``num_lags``: a number of lags for every feature, or feature names mapped to their numbers of lags.

    Raises
    ------
    TypeError
        If it is of neither form, or holds a number that is not an integer.
    ValueError
        If it holds a negative number or names a feature that is not in the data.
    """
    if isinstance(value, dict):
        check_known_features(parameter, value, feature_names)
        for feature, feature_num_lags in value.items():
            check_int(parameter, feature_num_lags, minimum=0, feature=feature)
        return
    if is_int(value):
        check_int(parameter, value, minimum=0)
        return
    # A list here is almost always meant for `lags`
    hint = " Did you mean `lags`?" if isinstance(value, list) else ""
    raise TypeError(f"`{parameter}` must be an int or dict, but a value of type {type(value).__name__} was "
                    f"provided.{hint}")


def _check_derivative_orders(parameter: str, value: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``orders_of_derivatives`` or ``derived_orders``: feature names mapped to non-negative ints.

    Raises
    ------
    TypeError
        If it is not a mapping, or an entry is not an integer.
    ValueError
        If it names a feature that is not in the data, or an entry is negative.
    """
    mapping = check_feature_mapping(parameter, value, feature_names, "of feature names to ints")
    for feature, order in mapping.items():
        check_int(parameter, order, minimum=0, feature=feature)


def _check_boundaries(parameter: str, value: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``rate_boundaries`` or ``delta_boundaries``: feature names mapped to "min" and/or "max" values by order.

    Raises
    ------
    TypeError
        If it, a feature's entry, or a "min" or "max" entry is not a mapping.
    ValueError
        If it names a feature that is not in the data, or a feature's entry has a key other than
        "min" and "max".
    """
    mapping = check_feature_mapping(parameter, value, feature_names,
                                    'of feature names to {"min": {order: value}, "max": {order: value}}')
    for feature, bounds in mapping.items():
        if not isinstance(bounds, Mapping):
            raise TypeError(f'The `{parameter}` entry for `{feature}` must be a dict with "min" and/or "max", not '
                            f"{describe(bounds)}.")
        unexpected = [str(key) for key in bounds if key not in ("min", "max")]
        if unexpected:
            raise ValueError(f'The `{parameter}` entry for `{feature}` may have only "min" and "max", not '
                             f"{', '.join(unexpected)}.")
        for side, by_order in bounds.items():
            if not isinstance(by_order, Mapping):
                raise TypeError(f'The "{side}" of the `{parameter}` entry for `{feature}` must be a dict of '
                                f"derivative orders to values, not {describe(by_order)}.")


OptionCheck = Callable[[str, Any, Collection[Any]], None]
"""A check of one option, given the option's name, its value and the names of the features in the data."""

OPTION_CHECKS: dict[str, OptionCheck] = {
    "datetime_feature_formats": _check_datetime_feature_formats,
    "default_time_zone": _check_time_zone,
    "delta_boundaries": _check_boundaries,
    "dependent_features": _check_dependent_features,
    "derived_orders": _check_derivative_orders,
    "fanout_feature_map": _check_fanout_feature_map,
    "lags": _check_lags,
    "num_lags": _check_num_lags,
    "orders_of_derivatives": _check_derivative_orders,
    "ordinal_feature_values": _check_ordinal_feature_values,
    "rate_boundaries": _check_boundaries,
    "time_series_types_override": _check_time_series_types_override,
    "types": _check_types,
}
"""The options of forms not covered by the tables of common forms, mapped to their checks."""


# Entry points
# ------------

def validate_infer_options(options: Mapping[str, Any], feature_names: Collection[Any]) -> None:
    """
    Check every option given to :func:`~howso.utilities.infer_feature_attributes`.

    Checks the form of each option listed in this module's tables and that every feature name it
    gives is in the data. The options in :data:`OPTIONS_CHECKED_ELSEWHERE` are not checked.

    Parameters
    ----------
    options : Mapping of str to Any
        The keyword arguments given to :func:`~howso.utilities.infer_feature_attributes`.
    feature_names : Collection
        The names of the features in the data.

    Raises
    ------
    TypeError
        If an option is of the wrong form.
    ValueError
        If an option holds a value out of range or names a feature that is not in the data.
    """
    feature_names = frozenset(feature_names)

    for parameter, boolean_rule in BOOLEAN_OPTIONS.items():
        if parameter in options:
            value = options[parameter]
            check_bool(parameter, value, allow_none=boolean_rule.allow_none,
                       hint=boolean_rule.list_hint if is_name_collection(value) else "")

    for parameter in INTEGER_OPTIONS:
        check_integer_option(parameter, options)

    for parameter, choices in CHOICE_OPTIONS.items():
        if (value := options.get(parameter)) is not None and value not in choices:
            valid = ", ".join(f'"{choice}"' for choice in choices)
            raise ValueError(f"`{parameter}` must be one of {valid}, not {describe(value)}.")

    for parameter, list_rule in FEATURE_LIST_OPTIONS.items():
        if (value := options.get(parameter)) is not None:
            check_feature_list(parameter, value, feature_names, allow_single=list_rule.allow_single,
                               bool_hint=list_rule.bool_hint)

    for parameter, check in OPTION_CHECKS.items():
        if (value := options.get(parameter)) is not None:
            check(parameter, value, feature_names)


def check_time_feature(time_feature_name: Any, feature_names: Collection[Any]) -> None:
    """
    Check that the time feature of time series data is a feature in the data.

    Parameters
    ----------
    time_feature_name : Any
        The ``time_feature_name`` given to :func:`~howso.utilities.infer_feature_attributes`.
    feature_names : Collection
        The names of the features in the data.

    Raises
    ------
    ValueError
        If `time_feature_name` is not in `feature_names`. The message suggests the closest feature
        name, where one is similar.
    """
    if time_feature_name not in feature_names:
        close = get_close_matches(str(time_feature_name), [str(feature) for feature in feature_names], n=1)
        hint = f" Did you mean `{close[0]}`?" if close else ""
        raise ValueError(f"`time_feature_name` is `{time_feature_name}`, which is not a feature in the data.{hint}")
