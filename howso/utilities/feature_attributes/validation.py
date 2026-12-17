"""
Validation of the options given to :func:`~howso.utilities.infer_feature_attributes`.

Each check raises a ``TypeError`` when an option is of the wrong form and a ``ValueError`` when it
is of the right form but holds an unusable value, such as a feature name that is not in the data.
Messages name the option, describe the value received, and say what to pass instead.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence, Set as AbstractSet
from difflib import get_close_matches
from numbers import Integral, Real
from typing import Any

import numpy as np

from howso.utilities.feature_attributes.suggestions import normalize_fanout_feature_map

FEATURE_TYPES: tuple[str, ...] = ("continuous", "nominal", "ordinal")
"""The feature types accepted by ``types``."""

TIME_SERIES_TYPES: tuple[str, ...] = ("rate", "delta", "covariate")
"""The time series types accepted by ``time_series_type_default`` and ``time_series_types_override``."""

BOOLEAN_OPTIONS: tuple[str, ...] = (
    "attempt_infer_extended_nominals",
    "enable_suggestions",
    "include_extended_nominal_probabilities",
    "include_sample",
    "infer_bounds",
)
"""The options that take True or False."""

FEATURE_LIST_HINTS: dict[str, str] = {
    "mode_bound_features": "Omit it to allow mode bounds for every feature, or pass an empty list to allow "
                           "them for none.",
    "tight_bounds": "To give every feature tight bounds, pass every feature name; to give none, omit it.",
    "time_invariant_features": "Omit it to have them inferred.",
}
"""What to pass instead, for each option that takes feature names, when it is given True or False."""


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


def check_feature_list(
    parameter: str,
    value: Any,
    feature_names: Collection[Any],
    *,
    allow_single: bool = False,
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
        hint = FEATURE_LIST_HINTS.get(parameter, "") if is_bool(value) else ""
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


def _check_types(types: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``types``: feature names mapped to a feature type, and/or feature types mapped to feature names.

    Raises
    ------
    TypeError
        If `types` is not a mapping, or an entry is of neither form.
    ValueError
        If an entry gives an unrecognized feature type or names a feature that is not in the data.
    """
    check_mapping("types", types, 'of feature names to "continuous", "nominal" or "ordinal", or of those types '
                                  "to lists of feature names")
    valid = ", ".join(f'"{feature_type}"' for feature_type in FEATURE_TYPES)
    named: list[Any] = []
    for key, value in types.items():
        if isinstance(value, str):
            if value in FEATURE_TYPES:
                named.append(key)
            elif key in FEATURE_TYPES:
                raise TypeError(f'`types` maps the type "{key}" to {describe(value)}; a type maps to a list of '
                                f'feature names. To give one feature that type, pass `["{value}"]`.')
            else:
                raise ValueError(f'`types` gives `{key}` the unrecognized type "{value}"; the type must be one of '
                                 f"{valid}.")
        elif key in FEATURE_TYPES and is_name_collection(value):
            named.extend(value)
        elif is_name_collection(value):
            raise ValueError(f"`types` maps `{key}` to a list, but `{key}` is not a feature type; only one of "
                             f"{valid} can map to a list of feature names.")
        else:
            raise TypeError(f"`types` must map a feature name to one of {valid}, or one of those types to a list of "
                            f"feature names; got `{key}` mapped to {describe(value)}.")
    check_known_features("types", named, feature_names)


def _check_ordinal_feature_values(ordinal_feature_values: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``ordinal_feature_values``: feature names mapped to their values, ordered from lowest to highest.

    Raises
    ------
    TypeError
        If it is not a mapping, or a feature's values are not an ordered collection.
    ValueError
        If it names a feature that is not in the data.
    """
    mapping = check_feature_mapping("ordinal_feature_values", ordinal_feature_values, feature_names,
                                    "of feature names to lists of their values, ordered from lowest to highest")
    for feature, values in mapping.items():
        if not is_name_collection(values) or isinstance(values, AbstractSet):
            raise TypeError(f"The `ordinal_feature_values` entry for `{feature}` must be a list of its values, "
                            f"ordered from lowest to highest, not {describe(values)}.")


def _check_dependent_features(dependent_features: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``dependent_features``: feature names mapped to lists of the features each depends on.

    Raises
    ------
    TypeError
        If it is not a mapping, or a feature's dependents are not a list of names.
    ValueError
        If it names a feature that is not in the data.
    """
    mapping = check_feature_mapping("dependent_features", dependent_features, feature_names,
                                    "of feature names to lists of the features each depends on")
    for feature, dependents in mapping.items():
        if isinstance(dependents, str):
            raise TypeError(f"The `dependent_features` entry for `{feature}` must be a list of feature names, not "
                            f'{describe(dependents)}. To name a single feature, pass `["{dependents}"]`.')
        if not is_name_collection(dependents):
            raise TypeError(f"The `dependent_features` entry for `{feature}` must be a list of feature names, not "
                            f"{describe(dependents)}.")
        check_known_features("dependent_features", dependents, feature_names)


def _check_datetime_feature_formats(datetime_feature_formats: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``datetime_feature_formats``: feature names mapped to a format, a (format, locale) pair, or False.

    Raises
    ------
    TypeError
        If it is not a mapping, or a feature's entry is of none of the accepted forms.
    ValueError
        If it names a feature that is not in the data.
    """
    mapping = check_feature_mapping("datetime_feature_formats", datetime_feature_formats, feature_names,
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
        raise TypeError(f"The `datetime_feature_formats` entry for `{feature}` must be a format string, a "
                        f"(format, locale) pair of strings, or False, not {describe(dt_format)}.{hint}")


def _check_fanout_feature_map(fanout_feature_map: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``fanout_feature_map``, in either of its accepted forms.

    Raises
    ------
    TypeError
        If it is of neither form, or a group's key or fan-out features are not feature names.
    ValueError
        If it names a feature that is not in the data, or a list-form group is incomplete.
    """
    named: list[Any] = []
    for key_features, fanout_features in normalize_fanout_feature_map(fanout_feature_map).items():
        if isinstance(key_features, tuple):
            named.extend(key_features)
        else:
            named.append(key_features)
        if isinstance(fanout_features, str):
            raise TypeError(f"The fan-out features of `{key_features}` in `fanout_feature_map` must be a list of "
                            f'feature names, not {describe(fanout_features)}. To name a single feature, pass '
                            f'`["{fanout_features}"]`.')
        if not is_name_collection(fanout_features):
            raise TypeError(f"The fan-out features of `{key_features}` in `fanout_feature_map` must be a list of "
                            f"feature names, not {describe(fanout_features)}.")
        named.extend(fanout_features)
    check_known_features("fanout_feature_map", named, feature_names)


def validate_infer_options(options: Mapping[str, Any], feature_names: Collection[Any]) -> None:  # noqa: PLR0912
    """
    Check the options shared by every form of :func:`~howso.utilities.infer_feature_attributes`.

    Checks the form of each option and that every feature name it gives is in the data. Options
    given as None, and options not given, are not checked. ``data_type_overrides``, ``text_features``
    and the rare value options are checked by the inferrer, against each other and the data.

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
    for parameter in BOOLEAN_OPTIONS:
        if parameter in options:
            hint = ""
            if parameter == "infer_bounds" and is_name_collection(options[parameter]):
                hint = "To give specific features tight bounds, pass their names in `tight_bounds`."
            check_bool(parameter, options[parameter], hint=hint)

    if "max_rows_to_eval" in options:
        check_int("max_rows_to_eval", options["max_rows_to_eval"], minimum=1)
    check_int("max_distilled_cases", options.get("max_distilled_cases"), minimum=1, allow_none=True)
    check_int("max_workers", options.get("max_workers"), minimum=0, allow_none=True,
              hint="Pass None to choose the number of workers automatically, or 0 to disable multiprocessing.")
    check_int("memory_warning_threshold", options.get("memory_warning_threshold"), minimum=0, allow_none=True)

    if (default_time_zone := options.get("default_time_zone")) is not None and not isinstance(default_time_zone, str):
        raise TypeError(f'`default_time_zone` must be a time zone name such as "America/New_York", not '
                        f"{describe(default_time_zone)}.")

    if (id_feature_name := options.get("id_feature_name")) is not None:
        check_feature_list("id_feature_name", id_feature_name, feature_names, allow_single=True)
    for parameter in ("tight_bounds", "mode_bound_features"):
        if (value := options.get(parameter)) is not None:
            check_feature_list(parameter, value, feature_names)

    if (types := options.get("types")) is not None:
        _check_types(types, feature_names)
    if (ordinal_feature_values := options.get("ordinal_feature_values")) is not None:
        _check_ordinal_feature_values(ordinal_feature_values, feature_names)
    if (dependent_features := options.get("dependent_features")) is not None:
        _check_dependent_features(dependent_features, feature_names)
    if (datetime_feature_formats := options.get("datetime_feature_formats")) is not None:
        _check_datetime_feature_formats(datetime_feature_formats, feature_names)
    if fanout_feature_map := options.get("fanout_feature_map"):
        _check_fanout_feature_map(fanout_feature_map, feature_names)


def _check_lags(lags: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``lags``: a list of lag indices for every feature, or feature names mapped to an index or list of them.

    Raises
    ------
    TypeError
        If it is of neither form, or holds an index that is not an integer.
    ValueError
        If it names a feature that is not in the data.
    """
    if isinstance(lags, dict):
        check_known_features("lags", lags, feature_names)
        for feature, feature_lags in lags.items():
            if is_int(feature_lags) or (isinstance(feature_lags, list) and all(map(is_int, feature_lags))):
                continue
            raise TypeError(f"The `lags` entry for `{feature}` must be an int or a list of ints, not "
                            f"{describe(feature_lags)}.")
        return
    if isinstance(lags, list):
        if not all(map(is_int, lags)):
            raise TypeError("`lags` must be a list of ints, or a dict of feature names to an int or list of ints.")
        return
    hint = " Did you mean `num_lags`?" if is_int(lags) else ""
    raise TypeError(f"`lags` must be a list or dict, but a value of type {type(lags).__name__} was provided.{hint}")


def _check_num_lags(num_lags: Any, feature_names: Collection[Any]) -> None:
    """
    Check ``num_lags``: a number of lags for every feature, or feature names mapped to their numbers of lags.

    Raises
    ------
    TypeError
        If it is of neither form, or holds a number that is not an integer.
    ValueError
        If it holds a negative number or names a feature that is not in the data.
    """
    if isinstance(num_lags, dict):
        check_known_features("num_lags", num_lags, feature_names)
        for feature, feature_num_lags in num_lags.items():
            check_int("num_lags", feature_num_lags, minimum=0, feature=feature)
        return
    if is_int(num_lags):
        check_int("num_lags", num_lags, minimum=0)
        return
    hint = " Did you mean `lags`?" if isinstance(num_lags, list) else ""
    raise TypeError(f"`num_lags` must be an int or dict, but a value of type {type(num_lags).__name__} was "
                    f"provided.{hint}")


def _check_boundaries(parameter: str, boundaries: Any, feature_names: Collection[Any]) -> None:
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
    mapping = check_feature_mapping(parameter, boundaries, feature_names,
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


def validate_time_series_options(  # noqa: PLR0912
    options: Mapping[str, Any],
    feature_names: Collection[Any],
    time_feature_name: str,
) -> None:
    """
    Check the options that apply only to time series data, and the time feature.

    Options given as None, and options not given, are not checked.

    Parameters
    ----------
    options : Mapping of str to Any
        The keyword arguments given to :func:`~howso.utilities.infer_feature_attributes`.
    feature_names : Collection
        The names of the features in the data.
    time_feature_name : str
        The name of the time feature.

    Raises
    ------
    TypeError
        If an option is of the wrong form.
    ValueError
        If the time feature or a feature an option names is not in the data, or an option holds a
        value out of range.
    """
    feature_names = frozenset(feature_names)
    if time_feature_name not in feature_names:
        close = get_close_matches(str(time_feature_name), [str(feature) for feature in feature_names], n=1)
        hint = f" Did you mean `{close[0]}`?" if close else ""
        raise ValueError(f"`time_feature_name` is `{time_feature_name}`, which is not a feature in the data.{hint}")
    check_bool("time_feature_is_universal", options.get("time_feature_is_universal"), allow_none=True)

    if (time_invariant_features := options.get("time_invariant_features")) is not None:
        check_feature_list("time_invariant_features", time_invariant_features, feature_names, allow_single=True)

    valid = ", ".join(f'"{ts_type}"' for ts_type in TIME_SERIES_TYPES)
    ts_type_default = options.get("time_series_type_default")
    if ts_type_default is not None and ts_type_default not in TIME_SERIES_TYPES:
        raise ValueError(f"`time_series_type_default` must be one of {valid}, not {describe(ts_type_default)}.")
    if (overrides := options.get("time_series_types_override")) is not None:
        overrides = check_feature_mapping("time_series_types_override", overrides, feature_names,
                                          f"of feature names to one of {valid}")
        for feature, ts_type in overrides.items():
            if ts_type not in TIME_SERIES_TYPES:
                raise ValueError(f"The `time_series_types_override` entry for `{feature}` must be one of {valid}, "
                                 f"not {describe(ts_type)}.")

    if (lags := options.get("lags")) is not None:
        _check_lags(lags, feature_names)
    if (num_lags := options.get("num_lags")) is not None:
        _check_num_lags(num_lags, feature_names)

    for parameter in ("orders_of_derivatives", "derived_orders"):
        if (orders := options.get(parameter)) is not None:
            orders = check_feature_mapping(parameter, orders, feature_names, "of feature names to ints")
            for feature, order in orders.items():
                check_int(parameter, order, minimum=0, feature=feature)

    for parameter in ("rate_boundaries", "delta_boundaries"):
        if (boundaries := options.get(parameter)) is not None:
            _check_boundaries(parameter, boundaries, feature_names)
