"""Utilities for handing react response data."""
from __future__ import annotations

from collections.abc import Mapping
from itertools import accumulate, pairwise
from typing import Any

import pandas as pd

from howso.utilities import deserialize_cases, TokenizerProtocol


def format_case_table(
    detail: Mapping[str, list[Any]] | None,
    feature_attributes: Mapping[str, Any],
    *,
    tokenizer: TokenizerProtocol | None = None,
) -> pd.DataFrame:
    """
    Format a single DataFrame of case values, where each case maps to one row in the DataFrame.

    NOTE: The "values" list of `detail` is consumed (left empty) so that the case data is not held twice.
    """
    if detail is None:
        return pd.DataFrame()
    features = detail.get("features")
    values = detail.get("values")
    if not values:
        return pd.DataFrame(columns=features)
    if not features:
        # No columns, but keep one (empty) row per case so rows stay aligned to reaction cases
        index = pd.RangeIndex(len(values))
        values.clear()
        return pd.DataFrame(index=index)
    if None in values:
        # Treat null rows as a row of nulls so each row still maps to its case. Replaced in place so the
        # "values" list itself is what gets consumed, and each null row must be a list of its own as every
        # row is emptied individually. However, there generally should never be nulls in these lists so we
        # only do this when a null was found to save some performance/memory on the standard path.
        n_features = len(features)
        values[:] = [[None] * n_features if row is None else row for row in values]
    return deserialize_cases(
        data=values,
        columns=features,
        features=feature_attributes,
        tokenizer=tokenizer,
    )


def format_case_tables(
    detail: Mapping[str, list[Any]] | None,
    feature_attributes: Mapping[str, Any],
    *,
    tokenizer: TokenizerProtocol | None = None,
) -> list[pd.DataFrame]:
    """
    Format a list of per-case case-tables into a list of DataFrames in one formatting pass.

    All cases are concatenated into one DataFrame, formatted once, then sliced back into one
    DataFrame per case. This also guarantees consistent column dtypes across cases, which per-case
    inference does not.

    NOTE: The "values" list of `detail` is consumed (left empty) so that the case data is not held twice.
    """
    if detail is None:
        return []
    features = detail.get("features") or []
    tables = detail.get("values") or []
    sizes = [len(table) if table else 0 for table in tables]  # treat nulls as empty table

    flat: list[list[Any]] = []
    if features:
        # Take each table out of `tables` as its rows are moved, so that `flat` holds the only references
        # to the rows and they are freed as they are deserialized. Reversed so `list.pop` takes them in order.
        tables.reverse()
        while tables:
            table = tables.pop()
            if table:
                flat.extend(table)
    else:
        tables.clear()
    if not flat:
        return [pd.DataFrame(columns=features) for _ in sizes]

    df = deserialize_cases(
        data=flat,
        columns=features,
        features=feature_attributes,
        tokenizer=tokenizer,
    )
    return [
        df.iloc[start:stop].reset_index(drop=True) if stop > start else pd.DataFrame(columns=features)
        for start, stop in pairwise(accumulate(sizes, initial=0))
    ]
