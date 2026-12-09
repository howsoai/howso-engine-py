from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from contextlib import nullcontext
import decimal
from enum import Enum
from functools import partial
import json
import locale
from typing import Any, overload, TYPE_CHECKING, TypeAlias
import warnings
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionArray
from pandas.core.dtypes.common import (
    is_datetime64_any_dtype,
    is_timedelta64_dtype,
)

from howso.utilities.internals import IgnoreWarnings, to_pandas_datetime_format
from howso.utilities.tokenizing import HowsoTokenizer, TokenizerProtocol
from howso.utilities.utilities import (
    DATETIME_TIMEZONE_PATTERN,
    is_null_value,
    LocaleOverride,
    seconds_to_time,
    serialize_datetimes,
    tokenize_strings,
)

if TYPE_CHECKING:
    from pandas._typing import AstypeArg, DtypeObj

__all__ = [
    "FeatureSerializer",
    "FeatureType",
    "deserialize_cases",
    "format_dataframe",
    "serialize_cases",
]

ColumnValues: TypeAlias = list[Any] | pd.Series
"""The values of one column: a list of case values or an existing Series."""

ArrayLike: TypeAlias = list[Any] | pd.Series | pd.Index | np.ndarray | ExtensionArray
"""1d array like of values."""

_FLOAT_EXACT_INT = 2**53
"""The magnitude from which a 64-bit float no longer holds every integer exactly."""

_TRUE = frozenset({"true", "y", "yes", "on", ".true", "(true)"})
"""String values that translate to True for boolean data."""


class FeatureType(Enum):
    """Feature type enum."""

    UNKNOWN = "object"
    STRING = "string"
    TOKENIZABLE_STRING = "tokenizable_string"
    NUMERIC = "numeric"
    INTEGER = "integer"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    DATE = "date"
    TIME = "time"
    TIMEDELTA = "timedelta"
    CONTAINER = "container"

    def __str__(self) -> str:
        """Return a string representation."""
        return str(self.value)


class FeatureSerializer:
    """Adapter for serialization and deserialization of feature data."""

    @overload
    @classmethod
    def serialize(
        cls,
        data: None,
        columns: Sequence[str] | None,
        features: Mapping[str, Any],
        *,
        tokenizer: TokenizerProtocol | None = None,
        warn: bool = False,
    ) -> None: ...

    @overload
    @classmethod
    def serialize(
        cls,
        data: pd.DataFrame | np.ndarray | Iterable[Any],
        columns: Sequence[str] | None,
        features: Mapping[str, Any],
        *,
        tokenizer: TokenizerProtocol | None = None,
        warn: bool = False,
    ) -> list[list[Any]]: ...

    @classmethod
    def serialize(  # noqa: PLR0912
        cls,
        data: pd.DataFrame | np.ndarray | Iterable[Any] | None,
        columns: Sequence[str] | None,
        features: Mapping[str, Any],
        *,
        tokenizer: TokenizerProtocol | None = None,
        warn: bool = False,
    ) -> list[list[Any]] | None:
        """
        Serialize case data into list of lists.

        Parameters
        ----------
        data : pd.DataFrame or np.ndarray or Iterable or None
            The data to serialize, typically in a Pandas DataFrame, Numpy ndarray or Python Iterable such as a list.
        columns : Sequence of str or None
            The case column mapping. The order corresponds to the order of cases in output.
            `columns` must be provided for non-DataFrame Iterables.
        features : Mapping
            The dictionary of feature name to feature attributes.
        tokenizer : TokenizerProtocol, default None
            An object that satisfies :class:`howso.client.protocols.TokenizerProtocol`. Provides a tokenizer and
            `detokenize` method for processing tokenizable strings. If not specified, defaults to using
            :class:`howso.utilities.HowsoTokenizer`.
        warn : bool, default False
            If warnings should be raised by serializer.

        Returns
        -------
        list of list or Any or None
            The serialized data from DataFrame.

        ...

        Raises
        ------
        HowsoError
            An `pd.ndarray` or `Iterable` is provided, `columns` was left undefined
            or the given columns does not match the columns defined within a given `pd.DataFrame`.
        ValueError
            The provided `pd.DataFrame` contains non-unique columns or, an unexpected datatype
            was received (should be either pd.DataFrame, np.ndarray or Python Iterable (non-str)).
        """
        # Import locally to prevent a circular import
        from howso.client.exceptions import HowsoError  # noqa: PLC0415

        if data is None:
            return None
        if isinstance(data, np.ndarray):
            if columns is None:
                raise HowsoError("Columns must be provided with numpy arrays.")
            data = pd.DataFrame.from_records(data, columns=list(columns))

        if isinstance(data, pd.DataFrame):
            if columns is not None:
                columns = list(columns)
                try:
                    filtered_data = data[columns]
                except KeyError as key_error:
                    raise HowsoError(
                        f"The provided DataFrame is missing one or more of the expected named columns: {columns}."
                    ) from key_error
            else:
                columns = data.columns.tolist()
                filtered_data = data

            data_columns = []
            for col in columns:
                col_data = filtered_data[col]
                if isinstance(col_data, pd.DataFrame):
                    raise ValueError(  # noqa: TRY004
                        "The provided DataFrame contains duplicate column names. All column names must be unique."
                    )
                dtype = col_data.dtype
                if is_datetime64_any_dtype(dtype):
                    # `to_pydatetime` emits a FutureWarning even when the issue
                    # is fixed.
                    with IgnoreWarnings(FutureWarning):
                        # Make sure datetimes are returned as python datetimes
                        data_columns.append(np.array(col_data.dt.to_pydatetime()))
                elif is_timedelta64_dtype(dtype):
                    # Make sure timedeltas are returned as python timedeltas
                    data_columns.append(col_data.dt.to_pytimedelta())
                else:
                    data_columns.append(col_data.to_numpy())
            result = np.array(data_columns, dtype=object).T.tolist()

        elif isinstance(data, Iterable) and not isinstance(data, str):
            if columns is None:
                raise HowsoError("Columns must be provided with python Iterables.")
            result = list(data)
        else:
            raise TypeError(
                "Received unexpected data type for case data. Cases should be either a DataFrame or a list."
            )

        # Convert 1d list (single case) to 2d list for serialization
        # We check if the first item in the serialized list is a list
        # rather than converting to a numpy array and checking the shape to
        # avoid the conversion of a (potentially quite large) list.
        if len(result) > 0 and not isinstance(result[0], list):
            result = [result]

        # Serialize datetime objects
        serialize_datetimes(result, columns, features, warn=warn)

        # Tokenize any tokenizable strings
        tokenize_strings(result, columns, features, tokenizer=tokenizer or HowsoTokenizer())

        # Stringify any raw JSONs
        cls._stringify_json(result, columns, features)

        return result

    @staticmethod
    def _stringify_json(
        cases: list[list[Any]],
        columns: Sequence[str],
        features: Mapping[str, Any],
    ) -> None:
        """
        Ensure that any JSON features have their cases stringified.

        Null values are left as-is so that they are sent to the engine as nulls rather than as the
        JSON string "null".

        Parameters
        ----------
        cases : list of list of Any
            A 2d list of case values corresponding to the provided feature names.
        columns : Sequence of str
            The list of feature names, corresponding to the columns in the 2d case list.
        features : Mapping
            The dictionary of feature name to feature attributes.
        """
        for idx, feature_name in enumerate(columns):
            if features.get(feature_name, {}).get("data_type") == "json":
                orig_type_info = features[feature_name].get("original_type", {})
                # Applicable if original type is an object (Python list/dict) or string, tokenized into a list
                if orig_type_info.get("data_type", {}) in ["container", "tokenizable_string"]:
                    coerce_set = orig_type_info.get("coercion") == "set"
                    for row in cases:
                        value = row[idx]
                        if is_null_value(value):
                            row[idx] = None
                            continue
                        if coerce_set:
                            # If an original type indicates a set, convert to list for serialization
                            value = list(value)
                        row[idx] = json.dumps(value)

    @classmethod
    def deserialize(
        cls,
        data: list[list[Any]],
        columns: Sequence[str],
        features: Mapping[str, Any] | None = None,
        *,
        index: pd.Index | None = None,
        tokenizer: TokenizerProtocol | None = None,
    ) -> pd.DataFrame:
        """
        Deserialize case data into a DataFrame.

        If feature attributes contain original typing information, columns
        will be converted to the same data type as original training cases.

        Parameters
        ----------
        data : list of list
            The context data.
            NOTE: The data list will be mutated, its values removed, as it is converted into Series objects.
        columns : Sequence of str, optional
            The case column mapping. The order corresponds to the order of cases in `data` and the order of
            the columns in the returned DataFrame.
        features : Mapping, optional
            The dictionary of feature name to feature attributes.
            If not specified, no column typing will be attempted.
        index : pandas.Index, optional
            The index of the resulting DataFrame. Defaults to a RangeIndex.
        tokenizer : TokenizerProtocol, optional
            An object that satisfies :class:`howso.client.protocols.TokenizerProtocol`. Provides a tokenizer and
            `detokenize` method for processing tokenizable strings. If not specified, defaults to using
            :class:`howso.utilities.HowsoTokenizer`.

        Returns
        -------
        pandas.DataFrame
            The deserialized data.
        """
        data = [] if data is None else data  # pyright: ignore[reportUnnecessaryComparison]
        columns = list(columns)

        # One shared index, so no column needs aligning when the frame is built. Taken before the rows are consumed.
        index = pd.RangeIndex(len(data)) if index is None else index

        formatted_columns = cls._convert_columns(data, columns, index, features=features, tokenizer=tokenizer)
        df = pd.DataFrame(formatted_columns, index=index)
        del formatted_columns
        df.columns = pd.Index(columns)
        return df

    @classmethod
    def _convert_columns(
        cls,
        rows: list[list[Any]],
        columns: Sequence[str],
        index: pd.Index,
        *,
        features: Mapping[str, Any] | None = None,
        tokenizer: TokenizerProtocol | None = None,
    ) -> dict[int, pd.Series]:
        """Convert and consume each column of `rows` into a Series of its final dtype, in column order."""
        n_cols = len(columns)
        for row in rows:
            if len(row) != n_cols:
                raise ValueError(
                    f"Unable to deserialize data. Every row must have {n_cols} values, "
                    f"encountered row with {len(row)}."
                )

        formatted_columns: list[pd.Series] = []
        # Work from the last column back: `list.pop` takes each value out of its row, so the column list
        # holds the only reference to each value and they are freed once the column is converted.
        for position in reversed(range(n_cols)):
            name = columns[position]
            attributes = features.get(name) if features is not None else None
            values = [row.pop() for row in rows]
            formatted_columns.append(
                cls.format_column(
                    column=values,
                    name=name,
                    index=index,
                    feature=attributes,
                    tokenizer=tokenizer,
                )
            )
            del values
        rows.clear()
        # The columns were converted last to first, so reverse them back into column order
        return dict(enumerate(reversed(formatted_columns)))

    @classmethod
    def format_dataframe(
        cls,
        df: pd.DataFrame,
        features: Mapping[str, Any],
        *,
        tokenizer: TokenizerProtocol | None = None,
    ) -> pd.DataFrame:
        """
        Format DataFrame columns to original type using feature attributes.

        .. note::

            Returns a new DataFrame unless no column needs formatting, in which case `df` itself is returned.

        Parameters
        ----------
        df : pandas.DataFrame
            The DataFrame to format columns of.
        features : Mapping
            The dictionary of feature name to feature attributes.
        tokenizer : TokenizerProtocol, default None
            An object that satisfies :class:`howso.client.protocols.TokenizerProtocol`. Provides a tokenizer and
            `detokenize` method for processing tokenizable strings. If not specified, defaults to using
            :class:`howso.utilities.HowsoTokenizer`.

        Returns
        -------
        pandas.DataFrame
            The formatted data.
        """
        columns = [df.iloc[:, position] for position in range(df.shape[1])]
        formatted_columns: dict[int, pd.Series] = {}
        for position, (label, column) in enumerate(zip(df.columns, columns, strict=True)):
            try:
                attributes = features[label]
            except (TypeError, KeyError):
                # Column not in feature attributes, keep it as is
                formatted_columns[position] = column
                continue
            formatted_columns[position] = cls.format_column(column, attributes, tokenizer=tokenizer)

        if all(formatted is column for formatted, column in zip(formatted_columns.values(), columns, strict=True)):
            # Nothing was formatted, so there is no need to rebuild the frame
            return df
        del columns

        df_new = pd.DataFrame(formatted_columns, index=df.index)
        del formatted_columns
        df_new.columns = df.columns
        return df_new

    @classmethod
    def format_column(  # noqa: PLR0911, PLR0912
        cls,
        column: list[Any] | pd.Series | np.ndarray,
        feature: Mapping[str, Any] | None,
        *,
        index: pd.Index | None = None,
        name: Hashable | None = None,
        tokenizer: TokenizerProtocol | None = None,
    ) -> pd.Series:
        """
        Format column based on feature typing information.

        Parameters
        ----------
        column : list or pandas.Series or numpy.ndarray
            The column to format; a Series, or the column's values.
        feature : Mapping
            The feature attributes for the column.
        index : pandas.Index, optional
            The index of the resulting Series. Defaults to the index of `column` when it is a Series, otherwise
            a RangeIndex. Values are matched to the index by position.
        name : Hashable, optional
            The name of the resulting Series. Defaults to the name of `column` when it is a Series.
        tokenizer : TokenizerProtocol, optional
            An object that satisfies :class:`howso.client.protocols.TokenizerProtocol`. Provides a tokenizer and
            `detokenize` method for processing tokenizable strings. If not specified, defaults to using
            :class:`howso.utilities.HowsoTokenizer`.

        Returns
        -------
        pandas.Series
            The formatted column. When `column` is a Series that needs no formatting, `column` itself.
        """
        feature = {} if feature is None else feature
        data_type = cls._get_typing_info(feature).get("data_type")

        if isinstance(column, pd.Series):
            if name is None:
                name = column.name
            if index is None:
                index = column.index

        try:
            # Convert other array types to Series
            if not isinstance(column, (list, pd.Series)):
                column = pd.Series(column, index=index, name=name, copy=False)

            match data_type:
                case FeatureType.NUMERIC.value:
                    return cls._format_numeric_column(column, feature, index, name)
                case FeatureType.INTEGER.value:
                    return cls._format_integer_column(column, feature, index, name)
                case FeatureType.STRING.value:
                    return cls._format_string_column(column, feature, index, name)
                case FeatureType.TOKENIZABLE_STRING.value:
                    return cls._format_tokenizable_string_column(column, feature, index, name, tokenizer=tokenizer)
                case FeatureType.DATETIME.value:
                    return cls._format_datetime_column(column, feature, index, name)
                case FeatureType.DATE.value:
                    return cls._format_date_column(column, feature, index, name)
                case FeatureType.TIME.value:
                    return cls._format_time_column(column, feature, index, name)
                case FeatureType.TIMEDELTA.value:
                    return cls._format_timedelta_column(column, feature, index, name)
                case FeatureType.BOOLEAN.value:
                    return cls._format_boolean_column(column, feature, index, name)
                case FeatureType.CONTAINER.value:
                    return cls._format_container_column(column, feature, index, name)
                case _:
                    return cls._format_unknown_column(column, feature, index, name)
        except locale.Error:
            feature_locale = feature.get("locale")
            warnings.warn(
                f'Unable to format {data_type} column "{name}", the required '
                f'locale "{feature_locale}" does not appear to be available on this system. '
                "Column will retain inferred dtype. Note: This feature may not work "
                "properly until this locale is installed.",
                stacklevel=2,
            )
        except Exception:  # noqa: BLE001
            warnings.warn(
                f'Unable to format {data_type} column "{name}". Column will retain inferred dtype.',
                stacklevel=2,
            )

        # Fallback to plain series construction
        return cls._to_series(column, index=index, name=name)

    @classmethod
    def _format_timedelta_column(
        cls,
        values: ColumnValues,
        feature: Mapping[str, Any],
        index: pd.Index | None = None,
        name: Hashable | None = None,
    ) -> pd.Series:
        """
        Format timedelta column.

        Parameters
        ----------
        values : ColumnValues
            The column values to format.
        feature : Mapping
            The feature attributes for the column.
        index : pandas.Index, optional
            The index of the resulting Series.
        name : Hashable, optional
            The name of the resulting Series.

        Returns
        -------
        pandas.Series
            The formatted column.
        """
        if isinstance(values, pd.Series) and pd.api.types.is_timedelta64_dtype(values.dtype):
            # Nothing to format
            return cls._to_series(values, index=index, name=name)

        typing_info = cls._get_typing_info(feature)
        try:
            unit = typing_info["unit"]
            if unit not in ["days", "seconds", "nanoseconds"]:
                raise ValueError("invalid unit type")  # noqa: TRY301
        except (TypeError, KeyError, ValueError):
            warnings.warn(
                f'Unknown timedelta unit for feature "{name}", column will not be translated to a timedelta64.',
                stacklevel=3,
            )
            return cls._to_series(values, index=index, name=name)

        timedeltas = pd.to_timedelta(values, unit=unit)
        return cls._to_series(timedeltas, index=index, name=name)

    @classmethod
    def _format_datetime_column(
        cls,
        values: ColumnValues,
        feature: Mapping[str, Any],
        index: pd.Index | None = None,
        name: Hashable | None = None,
    ) -> pd.Series:
        """
        Format datetime column.

        Parameters
        ----------
        values : ColumnValues
            The column values to format.
        feature : Mapping
            The feature attributes for the column.
        index : pandas.Index, optional
            The index of the resulting Series.
        name : Hashable, optional
            The name of the resulting Series.

        Returns
        -------
        pandas.Series
            The formatted column.
        """
        typing_info = cls._get_typing_info(feature)
        date_time_format = feature.get("date_time_format") or None
        date_locale = feature.get("locale") or None
        format_includes_timezone = False
        if date_time_format and DATETIME_TIMEZONE_PATTERN.findall(date_time_format):
            format_includes_timezone = True
        target_format = None
        if date_time_format is not None:
            target_format = to_pandas_datetime_format(date_time_format)

        # Load timezone information if provided
        tz = typing_info.get("timezone")
        if tz is not None:
            try:
                tz = ZoneInfo(tz)
            except KeyError:
                warnings.warn(
                    f'Unknown timezone "{tz}" for feature "{name}", '
                    "datetime column may not contain original timezone information.",
                    stacklevel=3,
                )
                tz = None

        # Format the column as datetime64
        with LocaleOverride(date_locale, category=locale.LC_TIME) if date_locale else nullcontext():
            parse_as_utc = tz is not None and format_includes_timezone
            datetimes = pd.to_datetime(values, format=target_format, utc=parse_as_utc)

            if tz is not None:
                dt = datetimes.dt if isinstance(datetimes, pd.Series) else datetimes

                if parse_as_utc:
                    # When format string includes timezone we load the datetime as UTC,
                    # then we convert it to the named timezone
                    datetimes = dt.tz_convert(tz)
                else:
                    # Since format string does not include timezone
                    # we just have to localize the datetime object
                    datetimes = dt.tz_localize(tz)

        return cls._to_series(datetimes, index=index, name=name)

    @classmethod
    def _format_date_column(
        cls,
        values: ColumnValues,
        feature: Mapping[str, Any],
        index: pd.Index | None = None,
        name: Hashable | None = None,
    ) -> pd.Series:
        """
        Format date only column.

        Parameters
        ----------
        values : ColumnValues
            The column values to format.
        feature : Mapping
            The feature attributes for the column.
        index : pandas.Index, optional
            The index of the resulting Series.
        name : Hashable, optional
            The name of the resulting Series.

        Returns
        -------
        pandas.Series
            The formatted column.
        """
        date_time_format = feature.get("date_time_format") or None
        date_locale = feature.get("locale") or None
        target_format = None
        if date_time_format is not None:
            target_format = to_pandas_datetime_format(date_time_format)

        with LocaleOverride(date_locale, category=locale.LC_TIME) if date_locale else nullcontext():
            dates = pd.to_datetime(values, format=target_format)
        return cls._to_series(dates, index=index, name=name)

    @classmethod
    def _format_time_column(
        cls,
        values: ColumnValues,
        feature: Mapping[str, Any],
        index: pd.Index | None = None,
        name: Hashable | None = None,
    ) -> pd.Series:
        """
        Format time only column.

        Parameters
        ----------
        values : ColumnValues
            The column values to format.
        feature : Mapping
            The feature attributes for the column.
        index : pandas.Index, optional
            The index of the resulting Series.
        name : Hashable, optional
            The name of the resulting Series.

        Returns
        -------
        pandas.Series
            The formatted column.
        """
        typing_info = cls._get_typing_info(feature)
        date_time_format = feature.get("date_time_format") or None
        if date_time_format is not None:
            return cls._format_datetime_column(values, feature, index, name)

        # Time feature does not use a date_time_format, treat as seconds
        tz = None
        try:
            tz_name = typing_info["timezone"]
            if tz_name is not None:
                try:
                    tz = ZoneInfo(tz_name)
                except KeyError:
                    warnings.warn(
                        f'Unknown timezone defined for feature "{name}", time column will not be timezone aware.',
                        stacklevel=3,
                    )
        except (TypeError, KeyError):
            pass

        array = np.fromiter(map(partial(seconds_to_time, tzinfo=tz), values), dtype=object, count=len(values))
        return cls._to_series(array, index=index, name=name)

    @classmethod
    def _format_boolean_column(
        cls,
        values: ColumnValues,
        feature: Mapping[str, Any],
        index: pd.Index | None = None,
        name: Hashable | None = None,
    ) -> pd.Series:
        """
        Format boolean column.

        Parameters
        ----------
        values : ColumnValues
            The column values to format.
        feature : Mapping
            The feature attributes for the column.
        index : pandas.Index, optional
            The index of the resulting Series.
        name : Hashable, optional
            The name of the resulting Series.

        Returns
        -------
        pandas.Series
            The formatted column.
        """
        if isinstance(values, pd.Series) and pd.api.types.is_bool_dtype(values.dtype):
            # Nothing to format
            return cls._to_series(values, index=index, name=name)

        nullable = feature.get("bounds", {}).get("null_observed", False)

        def _to_code(value: Any) -> int:
            # 0 = False, 1 = True, 2 = null
            if value is True or value is False:
                return value
            if value is None:
                return 2
            if isinstance(value, int):
                return bool(value)
            if isinstance(value, str):
                return value.strip().lower() in _TRUE
            if is_null_value(value):
                return 2
            return bool(value)

        # Encode all values in one pass into a compact array
        codes = np.fromiter(map(_to_code, values), dtype=np.uint8, count=len(values))
        mask = codes == 2  # null values
        if nullable or mask.any():
            # Nullable boolean array, masked positions become <NA>
            array = pd.arrays.BooleanArray(codes == 1, mask, copy=False)
        else:
            # Plain bool array when no nulls present
            array = codes == 1
        return cls._to_series(array, index=index, name=name)

    @classmethod
    def _format_integer_column(
        cls,
        values: ColumnValues,
        feature: Mapping[str, Any],
        index: pd.Index | None = None,
        name: Hashable | None = None,
    ) -> pd.Series:
        """
        Format integer column.

        Parameters
        ----------
        values : ColumnValues
            The column values to format.
        feature : Mapping
            The feature attributes for the column.
        index : pandas.Index, optional
            The index of the resulting Series.
        name : Hashable, optional
            The name of the resulting Series.

        Returns
        -------
        pandas.Series
            The formatted column.
        """
        # The paths a column can take, fastest first:
        #   1. Integer Series: range checked and cast as is, with no parsing.
        #   2. Float Series: its own floats are cast, with no parsing.
        #   3. Lists, and object or string Series: parsed to floats by numpy in one pass, then cast.
        #   4. Fallback of 3, when numpy can't parse the values: parsed to floats by pandas, then cast.
        #   5. Fallback of 3 or 4, when floats can't hold the values exactly: each converted in python with int().
        if isinstance(values, pd.Series) and values.dtype.kind in "iub":
            # Path 1: integer Series, numpy or masked. Exact as they are, so are never passed through floats.
            # Only masked dtypes can hold nulls.
            has_nulls = not isinstance(values.dtype, np.dtype) and values.hasnans
            dtype, numpy_dtype = cls._integer_dtype(feature, has_nulls)
            cls._check_integer_range(values.min(), values.max(), numpy_dtype, name)
            return cls._to_series(values, index=index, name=name, dtype=dtype)

        # Lists, and object or string Series, are parsed into a new float array
        parsed = isinstance(values, list) or values.dtype == object or isinstance(values.dtype, pd.StringDtype)
        if isinstance(values, pd.Series) and isinstance(values.dtype, np.dtype) and values.dtype.kind == "f":
            # Path 2: float Series. The Series' own data, without a copy.
            floats = values.to_numpy()
        else:
            # Path 3: everything else, parsed to float64 in one pass. Takes lists of numbers, None and strings.
            try:
                floats = np.asarray(values, dtype=np.float64)
            except (TypeError, ValueError, OverflowError):
                # Path 4 (fallback): what numpy can't parse, parsed by pandas with more copies.
                # pd.NA, masked or string arrays with nulls, and strings numpy can't parse (which raise here).
                # to_numeric gives a bare masked array for a list, so wrap it to make NA NaN like the path above.
                floats = pd.Series(pd.to_numeric(values, dtype_backend="numpy_nullable"), copy=False).to_numpy(
                    np.float64, na_value=np.nan
                )

        mask: np.ndarray = np.isnan(floats)
        dtype, numpy_dtype = cls._integer_dtype(feature, bool(mask.any()))
        # fmin and fmax skip NaN, and give NaN when there are no numbers
        low, high = np.fmin.reduce(floats, initial=np.nan), np.fmax.reduce(floats, initial=np.nan)
        # A float rounds ints from 2**53, so parsed values that large are converted one by one instead, where numpy
        # checks the range of each exactly. They only fit 64 bits; for smaller sizes the range check raises.
        rounded = parsed and numpy_dtype.itemsize == 8 and bool(low <= -_FLOAT_EXACT_INT or high >= _FLOAT_EXACT_INT)
        # Casting below won't check the range, so this is checked before any value can wrap around.
        cls._check_integer_range(low, high, numpy_dtype, name, limits=not rounded)

        if rounded:
            # Path 5 (fallback): the floats are inexact, so convert the original values one by one instead
            del floats  # Freed first, so it never coexists with the int array
            try:
                ints = np.fromiter(
                    # Nulls get a placeholder 0, hidden by the mask
                    (0 if null else cls._to_exact_int(value) for value, null in zip(values, mask, strict=True)),
                    dtype=numpy_dtype,
                    count=len(mask),  # Known length, so the array is allocated once
                )
            except OverflowError:
                # numpy raises for any int that doesn't fit the dtype, which is the exact range check
                raise ValueError(f'Column "{name}" contains values outside the range of {numpy_dtype}.') from None
        elif parsed and floats.flags.writeable and floats.dtype.itemsize == numpy_dtype.itemsize:
            # Our own float64 array, cast to 64-bit ints in place: same width, so no second array.
            # Writeable is a safeguard: pandas can hand back read-only arrays, which can't be written over.
            ints = floats.view(numpy_dtype)  # The same memory, read as ints
            with np.errstate(invalid="ignore"):  # NaN casts to an arbitrary int, hidden by the mask
                # Each float is replaced by its int, truncated. "unsafe" allows the float -> int conversion.
                np.copyto(ints, floats, casting="unsafe")
            del floats
        else:
            # A caller's array, a read-only one, or a different width: cast to a new array
            with np.errstate(invalid="ignore"):  # NaN casts to an arbitrary int, hidden by the mask
                ints = floats.astype(numpy_dtype)
            del floats

        # Masked directly, sharing both arrays
        array = ints if isinstance(dtype, np.dtype) else pd.arrays.IntegerArray(ints, mask, copy=False)
        return cls._to_series(array, index=index, name=name, dtype=dtype)

    @classmethod
    def _integer_dtype(cls, feature: Mapping[str, Any], has_nulls: bool) -> tuple[DtypeObj, np.dtype]:
        """
        Get the dtype of an integer column, from the size and sign of its original type.

        Parameters
        ----------
        feature : Mapping
            The feature attributes for the column.
        has_nulls : bool
            If the column contains nulls.

        Returns
        -------
        tuple
            The dtype of the column: the numpy dtype when no nulls are possible, otherwise the nullable dtype. And
            the numpy dtype of its integers.
        """
        typing_info = cls._get_typing_info(feature)
        if feature.get("subtype") == "int-id" or feature.get("unique"):
            # Unique or int-id features are output as 64bit ints, ignore original type size
            size = 8
        else:
            size = typing_info.get("size")
            size = size if size in {1, 2, 4, 8} else 8

        prefix = "UInt" if typing_info.get("unsigned") else "Int"
        if not (has_nulls or feature.get("bounds", {}).get("null_observed", False)):
            # Use plain numpy dtype (lowercase int) when no nulls are possible
            prefix = prefix.lower()
        dtype = cls._to_dtype(f"{prefix}{size * 8}", fallback=f"{prefix}64")
        return dtype, np.dtype(dtype.name.lower())

    @staticmethod
    def _check_integer_range(
        low: Any,
        high: Any,
        dtype: np.dtype,
        name: Hashable | None,
        *,
        limits: bool = True,
    ) -> None:
        """
        Check the lowest and highest number of a column can be cast to an integer dtype.

        Parameters
        ----------
        low : Any
            The lowest number of the column, null when it has no numbers.
        high : Any
            The highest number of the column, null when it has no numbers.
        dtype : numpy.dtype
            The numpy integer dtype the column is cast to.
        name : Hashable, optional
            The name of the column, for error messages.
        limits : bool, default True
            If the numbers should be checked against the limits of `dtype`.

        Raises
        ------
        ValueError
            If the numbers are infinite, negative when `dtype` is unsigned, or outside the limits of `dtype`.
        """
        if pd.isna(low):
            return
        if np.isinf(low) or np.isinf(high):
            raise ValueError(f'Column "{name}" contains infinite values.')
        # int() truncates toward zero like the cast, and is exact for every integer
        low, high = int(low), int(high)
        if dtype.kind == "u" and low < 0:
            raise ValueError(f'Column "{name}" is unsigned but contains negative values.')
        if limits and (low < np.iinfo(dtype).min or high > np.iinfo(dtype).max):
            raise ValueError(f'Column "{name}" contains values outside the range of {dtype}.')

    @staticmethod
    def _to_exact_int(value: Any) -> int:
        """
        Convert one value to an int, truncating toward zero, without passing ints or digit strings through a float.

        Parameters
        ----------
        value : Any
            A number, or a string of one.

        Returns
        -------
        int
            The integer.
        """
        try:
            return int(value)
        except ValueError:
            # Strings of floats, like "1e18" or "1.7"
            return int(float(value))

    @classmethod
    def _format_numeric_column(
        cls,
        values: ColumnValues,
        feature: Mapping[str, Any],
        index: pd.Index | None = None,
        name: Hashable | None = None,
    ) -> pd.Series:
        """
        Format numeric column.

        Parameters
        ----------
        values : ColumnValues
            The column values to format.
        feature : Mapping
            The feature attributes for the column.
        index : pandas.Index, optional
            The index of the resulting Series.
        name : Hashable, optional
            The name of the resulting Series.

        Returns
        -------
        pandas.Series
            The formatted column.
        """
        typing_info = cls._get_typing_info(feature)

        if typing_info.get("format") == "decimal":
            # Note: We cast to string first here in attempt to prevent floating point errors.
            decimals = np.fromiter(
                (decimal.Decimal(str(x)) if x is not None else None for x in values),
                dtype=object,
                count=len(values),
            )
            return cls._to_series(decimals, index=index, name=name)

        if feature.get("subtype") == "int-id" or feature.get("unique"):
            # Unique or int-id features are output as 64bit, leave as-is ignore original type size
            dtype_name = "float64"
        else:
            size = typing_info.get("size")
            dtype_name = f"float{size * 8}" if size in {1, 2, 4, 8, 16} else "float"

        dtype = cls._to_dtype(dtype_name, fallback="float")
        return cls._to_series(values, index=index, name=name, dtype=dtype)

    @classmethod
    def _format_string_column(
        cls,
        values: ColumnValues,
        feature: Mapping[str, Any],  # noqa: ARG003
        index: pd.Index | None = None,
        name: Hashable | None = None,
    ) -> pd.Series:
        """
        Format string column.

        Parameters
        ----------
        values : ColumnValues
            The column values to format.
        feature : Mapping
            The feature attributes for the column.
        index : pandas.Index, optional
            The index of the resulting Series.
        name : Hashable, optional
            The name of the resulting Series.

        Returns
        -------
        pandas.Series
            The formatted column.
        """
        return cls._to_series(values, index=index, name=name)

    @classmethod
    def _format_tokenizable_string_column(
        cls,
        values: ColumnValues,
        feature: Mapping[str, Any],
        index: pd.Index | None = None,
        name: Hashable | None = None,
        *,
        tokenizer: TokenizerProtocol | None = None,
    ) -> pd.Series:
        """
        Format tokenizable string column.

        Parameters
        ----------
        values : ColumnValues
            The column values to format.
        feature : Mapping
            The feature attributes for the column.
        index : pandas.Index, optional
            The index of the resulting Series.
        name : Hashable, optional
            The name of the resulting Series.
        tokenizer : TokenizerProtocol, default None
            An object that satisfies :class:`howso.client.protocols.TokenizerProtocol`. Provides a tokenizer and
            `detokenize` method for processing tokenizable strings. If not specified, defaults to using
            :class:`howso.utilities.HowsoTokenizer`.

        Returns
        -------
        pandas.Series
            The formatted column.
        """
        tokenizer = tokenizer or HowsoTokenizer()
        array = cls._destringify_json(values, feature, tokenizer=tokenizer)
        # keep as the object dtype array as is, targeting a str dtype would copy again
        return cls._to_series(array, index=index, name=name)

    @classmethod
    def _format_container_column(
        cls,
        values: ColumnValues,
        feature: Mapping[str, Any],
        index: pd.Index | None = None,
        name: Hashable | None = None,
    ) -> pd.Series:
        """
        Format a container column.

        Parameters
        ----------
        values : ColumnValues
            The column values to format.
        feature : Mapping
            The feature attributes for the column.
        index : pandas.Index, optional
            The index of the resulting Series.
        name : Hashable, optional
            The name of the resulting Series.

        Returns
        -------
        pandas.Series
            The formatted column.
        """
        array = cls._destringify_json(values, feature)
        return cls._to_series(array, index=index, name=name, dtype="object")

    @classmethod
    def _format_unknown_column(
        cls,
        values: ColumnValues,
        feature: Mapping[str, Any],  # noqa: ARG003
        index: pd.Index | None = None,
        name: Hashable | None = None,
    ) -> pd.Series:
        """
        Format unknown typed column.

        Parameters
        ----------
        values : ColumnValues
            The column values to format.
        feature : Mapping
            The feature attributes for the column.
        index : pandas.Index, optional
            The index of the resulting Series.
        name : Hashable, optional
            The name of the resulting Series.

        Returns
        -------
        pandas.Series
            The formatted column.
        """
        return cls._to_series(values, index=index, name=name)

    @staticmethod
    def _destringify_json(
        values: ColumnValues,
        features: Mapping[str, Any],
        *,
        tokenizer: TokenizerProtocol | None = None,
    ) -> np.ndarray:
        """
        De-stringify JSON feature values.

        Null values are returned as None. A null may arrive either directly as a null value or JSON
        encoded as the literal ``null`` (which `json.loads` decodes to None).

        Parameters
        ----------
        values : ColumnValues
            The column values to destringify.
        features : Mapping
            The feature attributes for the column.
        tokenizer : TokenizerProtocol, optional
            A tokenizer to allow detokenizing strings.
            Only applies to features whose original data type is "tokenizable_string".
        """
        typing_info = features.get("original_type", {}) or {}
        is_set = typing_info.get("coercion") == "set"
        is_tokenized = typing_info.get("data_type") == "tokenizable_string"

        def _process(raw_value: Any) -> Any:
            if isinstance(raw_value, (str, bytes, bytearray)):
                # The JSON literal ``null`` decodes to None, which cannot be coerced any further
                value = json.loads(raw_value)
            elif is_null_value(raw_value):
                return None
            else:
                value = raw_value

            if value is not None:
                if is_tokenized and tokenizer is not None:
                    value = tokenizer.detokenize(value)
                elif is_set:
                    value = set(value)
            return value

        return np.fromiter(map(_process, values), dtype=object, count=len(values))

    @staticmethod
    def _to_series(
        values: ArrayLike,
        index: pd.Index | None = None,
        name: Hashable | None = None,
        *,
        copy: bool = False,
        dtype: AstypeArg | None = None,
    ) -> pd.Series:
        """
        Make a Series of `values`, with `index` and `name` applied by position (never aligned).

        A Series is only changed through its own methods, so it is returned as is when nothing differs, and is
        never copied unless its dtype changes. Arrays are used without copying by default, so formatters should only
        pass arrays they created or specify `copy=True`. A list is converted in one pass, straight to `dtype`
        when specified.

        Parameters
        ----------
        values : ArrayLike
            The values of the Series.
        index : pandas.Index, optional
            The index of the resulting Series.
        name : Hashable, optional
            The name of the resulting Series.
        copy : bool,  default False
            If values should be copied when constructing the Series object.
            (Only applies to numpy or extension arrays)
        dtype : AstypeArg, optional
            The dtype to convert to. Defaults to the dtype of `values` when it is an array, otherwise pandas'
            default inference.

        Returns
        -------
        pandas.Series
            The Series.
        """
        if isinstance(values, pd.Series):
            if dtype is not None and values.dtype != dtype:
                values = values.astype(dtype)
            if index is not None and values.index is not index:
                values = values.set_axis(index)
            if name is not None and values.name != name:
                values = values.copy(deep=False)
                values.name = name
            return values
        if dtype is None and isinstance(values, (np.ndarray, ExtensionArray)):
            # Keep the dtype, otherwise pandas 3 re-infers object arrays of strings as `str` (a copy)
            # If the input is pandas.Index, leave `dtype` None
            dtype = values.dtype
        return pd.Series(values, index=index, name=name, dtype=dtype, copy=copy)

    @staticmethod
    def _to_dtype(name: str, *, fallback: str | None = None) -> DtypeObj:
        """
        Parse a dtype name.

        Parameters
        ----------
        name : str
            The name of the dtype to parse.
        fallback : str, optional
            A fallback name to try if `name` could not be found for the platform.

        Returns
        -------
        DtypeObj
            The pandas dtype object.
        """
        try:
            return pd.api.types.pandas_dtype(name)
        except TypeError:
            if fallback is not None:
                # dtype may not be supported by platform, try fallback
                return pd.api.types.pandas_dtype(fallback)
            raise

    @staticmethod
    def _get_typing_info(feature: Mapping[str, Any] | None) -> dict[str, Any]:
        """
        Get typing info from feature attributes.

        Parameters
        ----------
        feature : Mapping or None
            The feature attributes.

        Returns
        -------
        dict
            The typing info for the feature. Or empty dict if none found.
        """
        if feature is None:
            return {}
        try:
            typing_info = feature["original_type"]
        except (TypeError, KeyError):
            return {}
        return typing_info or {}


serialize_cases = FeatureSerializer.serialize
deserialize_cases = FeatureSerializer.deserialize
format_column = FeatureSerializer.format_column
format_dataframe = FeatureSerializer.format_dataframe
