from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Literal, overload, TYPE_CHECKING, TypeAlias, TypedDict, Unpack
import warnings

import pandas as pd

from howso.utilities.feature_attributes.abstract_data import InferFeatureAttributesAbstractData
from howso.utilities.feature_attributes.base import (
    FeatureAttributesBase,
    PRESERVE_RARE_VALUES_DISTILLED_MIN_CASES_DEFAULT,
    PRESERVE_RARE_VALUES_MIN_CASES_DEFAULT,
)
from howso.utilities.feature_attributes.pandas import InferFeatureAttributesDataFrame
from howso.utilities.feature_attributes.protocols import (
    IFACompatibleADCProtocol,
    SQLRelationalDatastoreProtocol,
    TableNameProtocol,
)
from howso.utilities.feature_attributes.relational import InferFeatureAttributesSQLDatastore
from howso.utilities.feature_attributes.suggestions import FanoutFeaturesInput
from howso.utilities.feature_attributes.time_series import IFATimeSeriesADC, IFATimeSeriesPandas
from howso.utilities.feature_attributes.validation import check_integer_option

if TYPE_CHECKING:
    from howso.client.typing import (
        DataTypeOverrides,
        FeatureType,
        PreserveRareValues,
        PreserveRareValuesCaps,
        TextFeatures,
    )

# Every option declared here is validated before inference; see `validation.py` for where to add the
# validation of a new option.
class InferOptions(TypedDict, total=False):
    """Infer feature attributes options."""

    attempt_infer_extended_nominals: bool
    data_type_overrides: DataTypeOverrides
    datetime_feature_formats: dict[str, str | tuple[str, str] | Literal[False]]
    default_time_zone: str | None
    dependent_features: dict[str, list[str]]
    enable_suggestions: bool
    fanout_feature_map: FanoutFeaturesInput
    id_feature_name: str | Sequence[str] | None
    include_extended_nominal_probabilities: bool
    include_sample: bool
    infer_bounds: bool
    max_distilled_cases: int | None
    max_rows_to_eval: int
    max_workers: int | None
    memory_warning_threshold: int | None
    mode_bound_features: Iterable[str]
    nominal_substitution_config: dict[str, dict[str, Any]]
    ordinal_feature_values: dict[str, list[Any] | tuple[str]]
    preserve_rare_values: PreserveRareValues | None
    preserve_rare_values_caps: PreserveRareValuesCaps | None
    preserve_rare_values_distilled_min_cases: int
    preserve_rare_values_min_cases: int
    significance_threshold: int
    text_features: TextFeatures
    tight_bounds: Iterable[str]
    types: dict[str, FeatureType] | dict[FeatureType, list[str]]


class InferTimeSeriesOptions(InferOptions, total=False):
    """Infer feature attributes options for time-series data."""

    delta_boundaries: dict[str, dict[Literal["min", "max"], dict[int | str, Any]]]
    derived_orders: dict[str, int]
    lags: dict[str, int | list[int]] | list[int]
    num_lags: int | dict[str, int]
    orders_of_derivatives: dict[str, int]
    rate_boundaries: dict[str, dict[Literal["min", "max"], dict[int | str, Any]]]
    time_feature_is_universal: bool | None
    time_invariant_features: Iterable[str]
    time_series_type_default: Literal["rate", "delta", "covariate"]
    time_series_types_override: dict[str, Literal["rate", "delta", "covariate"]]


TIME_SERIES_OPTIONS: frozenset[str] = InferTimeSeriesOptions.__optional_keys__ - InferOptions.__optional_keys__
"""The options that apply only to time series data, when ``time_feature_name`` is given."""


@overload
def infer_feature_attributes(
    data: pd.DataFrame | IFACompatibleADCProtocol | SQLRelationalDatastoreProtocol,
    *,
    tables: Iterable[TableNameProtocol] | None = None,
    time_feature_name: str,
    **kwargs: Unpack[InferTimeSeriesOptions],
) -> FeatureAttributesBase: ...


@overload
def infer_feature_attributes(
    data: pd.DataFrame | IFACompatibleADCProtocol | SQLRelationalDatastoreProtocol,
    *,
    tables: Iterable[TableNameProtocol] | None = None,
    time_feature_name: None = None,
    **kwargs: Unpack[InferOptions],
) -> FeatureAttributesBase: ...


def infer_feature_attributes(
    data: pd.DataFrame | IFACompatibleADCProtocol | SQLRelationalDatastoreProtocol,
    *,
    tables: Iterable[TableNameProtocol] | None = None,
    time_feature_name: str | None = None,
    **kwargs: Any,
) -> FeatureAttributesBase:
    """
    Infer the feature attributes of a given data source.

    Feature attributes provide Howso with a schema like representation of the data and is required in order to
    ingest the data into Howso. It is important to inspect the result of this method in order to verify the accuracy
    of what was inferred and so that any inaccuracies can be corrected before data ingestion. This method makes a best
    guess at the feature attributes and in some cases may not automatically set certain attributes if there is
    ambiguity, instead providing suggestions for further consideration which can be reviewed by accessing the
    :attr:`~howso.utilities.feature_attributes.base.FeatureAttributesBase.suggestions` attribute. When any
    suggestions were produced, a short summary of what was found is printed once inference completes.

    Parameters
    ----------
    data : Any
        The data source to infer feature attributes from. Must be a supported data type.

    attempt_infer_extended_nominals : bool, default False
        (Optional) If set to True, detections of extended nominals will be
        attempted. If the detection fails, the categorical variables will
        be set to ``int-id`` subtype.

        .. note ::
            Please refer to ``kwargs`` for other parameters related to
            extended nominals.

    data_type_overrides : dict of str to list or str, optional
        (Optional) Dict that configures how features are to be processed. Useful in circumstances
        where the data type is ambiguous or not what might be reasonably inferred.
        May be a mapping of feature name to data type descriptor or data type descriptor to list
        of applicable features, but not a mix of the two; it is read as the latter when any of its
        values is a list. Features not listed will be inferred normally. Data type descriptors
        roughly correspond to a feature's `data_type` attribute in the resulting feature
        attributes dictionary. They are as follows:

        - "boolean" : Booleans
        - "number" : Int or float values
        - "date" : Dates with no time component
        - "datetime" : Datetimes
        - "time" : Timestamps with no date component
        - "timedelta" : Durations, given as timedeltas or as numbers of seconds
        - "string" : Strings, compared by edit distance when given as "continuous" in `types`
        - "string_mixable" : Continuous strings whose predicted values may mix characters from
          multiple original values
        - "amalgam" : Amalgam language code
        - "json" : Valid JSON
        - "yaml" : Valid YAML

        Examples::

            {
                "string": ["col_of_labels_that_look_like_json"],
                "json": ["col_of_json_documents", "col_of_python_dicts"],
            }

            {
                "col_with_no_dates": "time",
                "col_that_is_amalgam": "amalgam",
            }

    datetime_feature_formats : dict, optional
        (Optional) Dict defining custom (non-ISO8601) datetime or time-only formats.
        By default, datetime features are assumed to be in ISO8601 format.  Non-English datetimes
        must have locales specified.  If locale is omitted, the default system locale is used.
        The keys are feature names, and each value is a format string or a (format, locale) pair,
        given as a tuple or list. Time-only feature formats are expected to adhere to the format codes used in
        strftime(). A value of ``False`` declares a feature as not a date/time, so date-like
        strings are kept as strings rather than inferred as date, time or datetime features.
        ``False`` has no effect on features whose data are already date/time objects.

        Examples::

            {
                "start_date": ("%Y-%m-%d %A %H.%M.%S", "es_ES"),
                "end_date": "%Y-%m-%d",
                "start_time": "%H:%M:%S %p",
                "version_label": False,
            }

    default_time_zone : str, default None
        (Optional) The fallback time zone for any datetime feature if one is not provided in
        ``datetime_feature_formats`` and it is not inferred from the data. If not specified
        anywhere, the Howso Engine will default to UTC.

    delta_boundaries : dict, optional
        (Optional) For time series, specify the delta boundaries in the form
        {"feature" : {"min|max" : {order : value}}}. Works with partial values
        by specifying only particular order of derivatives you would like to
        overwrite. Invalid orders will be ignored.

        Examples::

            {
                "stock_value": {
                    "min": {
                        '0' : 0.178,
                        '1': 3.4582e-3,
                        '2': None
                    }
                }
            }

    dependent_features : dict, optional
        Dict mapping a feature to a list of other feature(s) that it depends on or
        that are dependent on it. This restricts the cases that can be selected as
        neighbors (such as in :meth:`~howso.engine.Trainee.react`) to ones that
        satisfy the dependency, if possible. If this is not possible, either due to
        insufficient data which satisfy the dependency or because dependencies are
        probabilistic, the dependency may not be maintained. Be aware that dependencies
        introduce further constraints to data and so several dependencies or dependencies
        on already constrained datasets may restrict which operations are possible while
        maintaining the dependency. As a rule of thumb, sets of features that have
        dependency relationships should generally not include more than 1 continuous feature,
        unless the continuous features have a small number of values that are commonly used.

        Examples:
            If there's a feature name 'measurement' that contains
            measurements such as BMI, heart rate and weight, while the
            feature 'measurement_amount' contains the numerical values
            corresponding to the measurement, dependent features could be
            passed in as follows:

            .. code-block:: json

                {
                    "measurement": [ "measurement_amount" ]
                }

            Since dependence directionality is not important, this will
            also work:

            .. code-block:: json

                {
                    "measurement_amount": [ "measurement" ]
                }

    derived_orders : dict, optional
        (Optional) Dict of features to the number of orders of derivatives
        that should be derived instead of synthesized. For example, for a
        feature with a 3rd order of derivative, setting its derived_orders
        to 2 will synthesize the 3rd order derivative value, and then use
        that synthed value to derive the 2nd and 1st order.

    enable_suggestions : bool, default True
        (Optional) If False, skip all automatic suggestion computation.
        Explicitly provided configuration parameters are still applied as
        normal. Disabling suggestions can meaningfully reduce runtime on large
        datasets when suggestions are not needed.

    fanout_feature_map : dict of str or tuple of str to list of str, or list of dict, optional
        (Optional) Dict mapping "key" feature names or tuples of "key" feature names to list of "fanout" feature names.
        Fanout features are features with values fanned out across multiple cases. Key features are features
        whose values can be used to select groups of cases that have the same duplicated fanout values.
        May also be a list of dicts, each with a ``key_features`` list and a ``fanout_features`` list, as
        found under ``parameters`` in the output of ``suggestions.to_dict()``.

    id_feature_name : str or list of str, default None
        (Optional) The name(s) of the ID feature(s).

    include_extended_nominal_probabilities : bool, default False
        (Optional) If true, extended nominal probabilities will be appended
        as metadata into the feature object.

    include_sample : bool, default False
        If True, include a ``sample`` field containing a sample of the data
        from each feature in the output feature attributes dictionary.

    infer_bounds : bool, default True
        (Optional) If True, bounds will be inferred for the features if the
        feature column has at least one non NaN value. To give specific features
        tight bounds, name them in ``tight_bounds``.

    lags : list or dict, optional
        (Optional) A list containing the specific indices of the desired lag
        features to derive for each feature (not including the series time
        feature). Specifying derived lag features for the feature specified by
        time_feature_name must be done using a dictionary. A dictionary can be
        used to specify a list of specific lag  indices for specific features.
        For example: {"feature1": [1, 3, 5]} would derive three different
        lag features for feature1. The resulting lag features hold values
        1, 3, and 5 timesteps behind the current timestep respectively.

        .. note ::
            Using the lags parameter will override the num_lags parameter per
            feature

        .. note ::
            A lag feature is a feature that provides a "lagging value" to a
            case by holding the value of a feature from a previous timestep.
            These lag features allow for cases to hold more temporal information.

    max_distilled_cases : int, default None
        (Optional) The maximum target size of the data after distillation. If provided, allows for
        a potentially more accurate suggestion of a `preserve_rare_values` configuration.

        .. note ::
            See also: `preserve_rare_values`.

    max_rows_to_eval : int, default 10M
        (Optional) If using a data source with streaming capabilities, sets the maximum number of
        rows to consider when inferring feature attributes where applicable. Useful for preventing
        excessive runtimes with very large data.

    max_workers : int, default None
        If unset or set to None (recommended), let the ProcessPoolExecutor
        choose the best maximum number of process pool workers to process
        columns in a multi-process fashion. In this case, if the product of the
        data's rows and columns > 25,000,000 or if the data is time series and the
        number of rows > 500,000 multiprocessing will be used.

        An integer of at least 1 sets the number of workers, and zero (0) disables
        multiprocessing so the feature attributes are calculated serially.

    memory_warning_threshold : int, default 512
        (Optional) Maximum number of bytes that a feature's per-case average can compute to
        without raising a warning about memory usage (Pandas DataFrame only). None disables the
        warning.

    mode_bound_features : list of str, optional
        (Optional) Explicit list of feature names to use mode bounds for
        when inferring loose bounds. If None, assumes all features; an empty
        list uses mode bounds for no features. A mode bound is used instead of a loose bound when the mode for the
        feature is the same as an original bound, as it may represent an
        application-specific min/max.

    nominal_substitution_config : dict of dicts, optional
        (Optional) Configuration of the nominal substitution engine
        and the nominal generators and detectors.

    num_lags : int or dict, optional
        (Optional) An integer specifying the number of lag features to
        derive for each feature (not including the series time feature).
        Specifying derived lag features for the feature specified by
        time_feature_name must be done using a dictionary. A dictionary can be
        used to specify numbers of lags for specific features. Features that
        are not specified will default to 1 lag feature.

        .. note ::
            The num_lags parameter will be overridden by the lags parameter per
            feature.

    orders_of_derivatives : dict, optional
        (Optional) Dict of features and their corresponding order of
        derivatives for the specified type (delta/rate). If provided will
        generate the specified number of derivatives and boundary values. If
        set to 0, will not generate any delta/rate features. By default all
        continuous features have an order value of 1.

    ordinal_feature_values : dict, optional
        (Optional) Dict for ordinal string features defining an ordered
        list of string values for each feature, conventionally from low to
        high; only the order of the values matters, not its direction. If
        specified will set 'type' to be 'ordinal' for all features in
        this map.

        Example::

            {
                "grade" : [ "F", "D", "C", "B", "A" ],
                "size" : [ "small", "medium", "large", "huge" ]
            }

    preserve_rare_values : dict or list of str or "all" or "off", optional
        (Optional) The rare values to preserve during data distillation, so that their signal is
        not lost. Case weight multipliers are written to each feature's "value_weight_multipliers"
        attribute, a list of dicts of "value" and "multiplier" naming every value whose case weight
        changes. For accurate computation, please also specify `max_distilled_cases`.

        A dict maps each feature name to one of three forms:

        - A list of values to protect. Each is weighted to keep approximately
          `preserve_rare_values_distilled_min_cases` cases after distillation, funded by the
          feature's other values.
          When not every value fits, those with the most cases are given priority. Without
          `max_distilled_cases`, the multipliers are computed for a default target of 50,000 cases.
        - A list of dicts of "value" and "multiplier", giving the multiplier each value should
          receive, at least 1. The feature's other values are reweighted to fund them so the total
          case weight is unchanged: values with fewer than `preserve_rare_values_min_cases` cases
          keep a weight of 1, and every other value is scaled by one common factor, except that no
          value is scaled below the number of cases that keeps
          `preserve_rare_values_distilled_min_cases` after distillation. See
          `preserve_rare_values_caps` to limit how much weight those values give up. Without
          `max_distilled_cases`, the floor is computed for a target of 50,000 cases. If the other
          values cannot fund the multipliers, each multiplier's increase over 1 is scaled down and a
          warning is issued.
        - A dict with a "value_weight_multipliers" list, the complete configuration in the form
          written to the feature attributes, used as-is. This is the form a suggestion's
          `get_config()` returns.

        Example::

            {
                "feature_a": ["x", "y"],  # All multipliers to be computed automatically
                "feature_b": [
                    {"value": "x", "multiplier": 3},   # Some multipliers specified; weights will
                    {"value": "y", "multiplier": 150}  # be balanced automatically
                ]
            }

        A list of nominal feature names preserves all of the detected rare values of those features,
        and "all" does so for every nominal feature; both require `max_distilled_cases`. "off"
        disables rare value preservation entirely, including its automatic suggestion.

    preserve_rare_values_caps : list of str or dict of str to float, optional
        (Optional) Features whose significant values give up only part of their case weight to
        fund rare value preservation. Given as a list of feature names, each keeps at least half
        of its weight; given as a dict, the value for each feature is the largest share of its
        weight a significant value of that feature may give up, greater than 0 and at most 1.
        Features not listed give up as much as preserving every rare value requires, which draws
        the weights of their significant values toward the floor that keeps
        `preserve_rare_values_distilled_min_cases` cases after distillation. When a cap leaves too
        little weight, the rare values with the most cases are preserved and a warning reports how
        many.

    preserve_rare_values_distilled_min_cases : int, default 3
        (Optional) The number of cases each preserved rare value is expected to keep after
        distillation. It is also the fewest cases a frequent value is expected to keep when its
        case weight is reduced to fund the rare values.

    preserve_rare_values_min_cases : int, default 15
        (Optional) The number of cases a value needs in the data to be considered for rare value
        preservation. Values with fewer cases keep their case weight and do not fund rare values.
        Must be at least `preserve_rare_values_distilled_min_cases`.

    rate_boundaries : dict, optional
        (Optional) For time series, specify the rate boundaries in the form
        {"feature" : {"min|max" : {order : value}}}. Works with partial values
        by specifying only particular order of derivatives you would like to
        overwrite. Invalid orders will be ignored.

        Examples::

            {
                "stock_value": {
                    "min": {
                        '0' : 0.178,
                        '1': 3.4582e-3,
                        '2': None
                    }
                }
            }

    significance_threshold : int, optional
        (Optional) Deprecated; use `preserve_rare_values_min_cases`, which receives this value.
        The number of cases each rare value keeps after distillation is set only by
        `preserve_rare_values_distilled_min_cases`.

    tables : Iterable of TableNameProtocol
        (Optional, required for datastores) An Iterable of table names to
        infer feature attributes for.

        If included, feature attributes will be generated in the form
        ``{table_name: {feature_attribute: value}}``.

    text_features : list of str, optional
        (Optional) Names of features that hold text, such as reviews, comments or descriptions.
        Their values are split into words for training and joined back together in predictions, so
        values are compared word by word. Other string features given as "continuous" in `types` are
        compared character by character. Given as a list, tuple or set of names, even for a single
        feature.

    tight_bounds : list of str, optional
        (Optional) Names of the features to give tight min and max bounds, the smallest and
        largest values in the data. Given as a list, tuple or set of names, even for a single
        feature; to give every feature tight bounds, name every feature.

    time_feature_is_universal : bool, optional
        If True, the time feature will be treated as universal and future data
        is excluded while making predictions. If False, the time feature will
        not be treated as universal and only future data within the same series
        is excluded while making predictions. It is recommended to set this
        value to True if there is any possibility of global relevancy of time,
        which is the default behavior.

    time_feature_name : str, default None
        (Optional, required for time series) The name of the time feature.

    time_invariant_features : list of str, optional
        (Optional) Names of time-invariant features. If none are provided, they will be
        inferred automatically.

    time_series_type_default : str, default 'rate'
        (Optional) Type specifying how time series is generated.
        One of 'rate', 'delta', or 'covariate'. Default is 'rate'. If 'rate',
        it uses the difference of the current value from its
        previous value divided by the change in time since the
        previous value. When 'delta' is specified, just uses
        the difference of the current value from its previous value
        regardless of the elapsed time. When 'covariate' is specified,
        feature values are predicted via interpolation at each timestep
        rather than being derived using a delta or rate.

    time_series_types_override : dict, optional
        (Optional) Dict of features and their corresponding time series type,
        one of 'rate', 'delta', or 'covariate'. Used to override ``time_series_type_default``
        for the specified features.

    types : dict, optional
        (Optional) Dict of features and their intended type (i.e., "nominal,"
        "ordinal," or "continuous"), or types mapped to lists of feature names.
        Any types provided here will override the types that would
        otherwise be inferred, and will direct ``infer_feature_attributes`` to
        compute the attributes accordingly. Plain string features given as "continuous"
        are compared character by character, by edit distance; to compare text word by
        word, name it in ``text_features`` instead.

        Example::

            {
                "feature_1": "nominal",
                "feature_2": "ordinal",
                "continuous": ["feature_3", "feature_4", "feature_5"]
            }

    Returns
    -------
    FeatureAttributesBase
        A subclass of ``FeatureAttributesBase`` (Single/MultiTableFeatureAttributes)
        that extends ``dict``, thus providing dict-like access to feature
        attributes and useful accessor methods. The subclass variant is dependent
        on the provided data source.

    Raises
    ------
    TypeError
        If an option is of the wrong form, such as True or a single name where a list of feature
        names is expected, or if a time series option is given without ``time_feature_name``.
    ValueError
        If an option names a feature that is not in the data, holds a value out of range, or
        conflicts with another option.

    Examples
    --------
    .. code-block:: python

        # 'data' is a DataFrame
        >> attrs = infer_feature_attributes(data)
        # Can access feature attributes like a dict
        >> attrs
            {
                "feature_one": {
                    "type": "continuous",
                    "bounds": {"allow_null": True},
                },
                "feature_two": {
                    "type": "nominal",
                }
            }
        >> attrs["feature_one"]
            {
                "type": "continuous",
                "bounds": {"allow_null": True}
            }
        # Or can call methods to do other stuff
        >> attrs.get_parameters()
            {'type': "continuous"}

        # Now 'data' is an object that implements SQLRelationalDatastoreProtocol
        >> attrs = infer_feature_attributes(data, tables)
        >> attrs
            {
                "table_1": {
                    "feature_one": {
                        "type": "continuous",
                        "bounds": {"allow_null": True},
                    },
                    "feature_two": {
                        "type": "nominal",
                    }
                },
                "table_2" : {...},
            }
        >> attrs.to_json()
            '{"table_1" : {...}}'

    """
    if not time_feature_name:
        time_series_options = sorted(TIME_SERIES_OPTIONS.intersection(kwargs))
        if time_series_options:
            names = ", ".join(f"`{name}`" for name in time_series_options)
            verb = "applies" if len(time_series_options) == 1 else "apply"
            raise TypeError(f"{names} {verb} only to time series data; please also pass `time_feature_name`.")
    # Check if time series attributes should be calculated
    if time_feature_name:
        if isinstance(data, pd.DataFrame):
            infer = IFATimeSeriesPandas(data, time_feature_name)
        elif isinstance(data, IFACompatibleADCProtocol):
            infer = IFATimeSeriesADC(data, time_feature_name)
        else:
            raise NotImplementedError(
                "`infer_feature_attributes` for time series only supported for DataFrames and AbstractData classes."
            )
    elif time_feature_name:
        raise ValueError(
            "'time_feature_name' was included, but 'data' must be of type DataFrame "
            "for time series feature attributes to be calculated."
        )
    # Else, check data type
    elif isinstance(data, pd.DataFrame):
        infer = InferFeatureAttributesDataFrame(data)
    elif isinstance(data, SQLRelationalDatastoreProtocol):
        if tables is None:
            raise TypeError("'tables' is a required parameter if 'data' implements SQLRelationalDatastoreProtocol.")
        infer = InferFeatureAttributesSQLDatastore(data, tables)
    elif isinstance(data, IFACompatibleADCProtocol):
        infer = InferFeatureAttributesAbstractData(data)
    else:
        raise NotImplementedError("Data not recognized as a DataFrame, AbstractData class, or compatible datastore.")

    _resolve_rare_value_thresholds(kwargs)
    return infer(**kwargs)


def _resolve_rare_value_thresholds(options: dict[str, Any]) -> None:
    """
    Check the rare value thresholds in `options`, replacing a deprecated `significance_threshold`.

    A `significance_threshold` is moved to `preserve_rare_values_min_cases` with a deprecation
    warning. The number of cases kept after distillation is set only by
    `preserve_rare_values_distilled_min_cases`.

    Parameters
    ----------
    options : dict
        The keyword arguments given to :func:`infer_feature_attributes`, updated in place.

    Raises
    ------
    TypeError
        If a threshold is not an int.
    ValueError
        If a threshold is less than 1, both `significance_threshold` and
        `preserve_rare_values_min_cases` are given, or `preserve_rare_values_min_cases` is less than
        `preserve_rare_values_distilled_min_cases`.
    """
    for parameter in ("significance_threshold", "preserve_rare_values_min_cases",
                      "preserve_rare_values_distilled_min_cases"):
        check_integer_option(parameter, options)
    significance_threshold = options.pop("significance_threshold", None)
    if significance_threshold is not None:
        if options.get("preserve_rare_values_min_cases") is not None:
            raise ValueError("`significance_threshold` is deprecated and replaced by "
                             "`preserve_rare_values_min_cases`; pass only `preserve_rare_values_min_cases`.")
        warnings.warn(
            "`significance_threshold` is deprecated; use `preserve_rare_values_min_cases`, which receives its value. "
            "The number of cases each rare value keeps after distillation is set by "
            "`preserve_rare_values_distilled_min_cases`.",
            DeprecationWarning, stacklevel=3,
        )
        options["preserve_rare_values_min_cases"] = significance_threshold
    min_cases = options.get("preserve_rare_values_min_cases", PRESERVE_RARE_VALUES_MIN_CASES_DEFAULT)
    distilled_min_cases = options.get("preserve_rare_values_distilled_min_cases",
                                      PRESERVE_RARE_VALUES_DISTILLED_MIN_CASES_DEFAULT)
    if min_cases < distilled_min_cases:
        raise ValueError(f"`preserve_rare_values_min_cases` ({min_cases}) must be at least "
                         f"`preserve_rare_values_distilled_min_cases` ({distilled_min_cases}): a value with fewer "
                         "cases in the data than it should keep after distillation cannot keep them.")
