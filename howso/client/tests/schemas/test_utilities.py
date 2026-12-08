from typing import Any

import pytest

from howso.client.schemas._utilities import format_case_table, format_case_tables

CASE_TABLE_ATTRIBUTES = {
    "num": {"type": "continuous", "original_type": {"data_type": "numeric", "size": 8}},
    "nom": {"type": "nominal", "original_type": {"data_type": "string"}},
}


def test_format_case_table_consumes_values():
    """Tests that `format_case_table` leaves the values of the detail empty and keeps null rows aligned."""
    detail = {"features": ["num", "nom"], "values": [[1.5, "a"], None, [2.5, "b"], None]}
    values = detail["values"]
    df = format_case_table(detail, CASE_TABLE_ATTRIBUTES)

    assert detail["values"] is values
    assert values == []
    assert df.columns.tolist() == ["num", "nom"]
    assert df.index.tolist() == [0, 1, 2, 3]
    assert df["num"].tolist()[::2] == [1.5, 2.5]
    assert df["nom"].tolist()[::2] == ["a", "b"]
    assert df.iloc[[1, 3]].isna().all(axis=None)


def test_format_case_table_without_features_consumes_values():
    """Tests that `format_case_table` keeps a row per case and empties the values when there are no features."""
    detail = {"features": [], "values": [[], []]}
    df = format_case_table(detail, CASE_TABLE_ATTRIBUTES)
    assert df.shape == (2, 0)
    assert detail["values"] == []


def test_format_case_tables_consumes_values():
    """Tests that `format_case_tables` leaves the values of the detail empty and returns a table per case."""
    detail = {
        "features": ["num", "nom"],
        "values": [[[1.5, "a"], [2.5, "b"]], None, [], [[3.5, "c"]], None],
    }
    values = detail["values"]
    tables = format_case_tables(detail, CASE_TABLE_ATTRIBUTES)

    assert detail["values"] is values
    assert values == []
    assert [len(table) for table in tables] == [2, 0, 0, 1, 0]
    assert all(table.columns.tolist() == ["num", "nom"] for table in tables)
    assert tables[0]["num"].tolist() == [1.5, 2.5]
    assert tables[0]["nom"].tolist() == ["a", "b"]
    assert tables[3]["num"].tolist() == [3.5]
    assert tables[3].index.tolist() == [0]


@pytest.mark.parametrize("detail", [
    {"features": ["num", "nom"], "values": [None, [], None]},
    {"features": [], "values": [[[]], None]},
])
def test_format_case_tables_without_rows_consumes_values(detail: dict[str, Any]):
    """Tests that `format_case_tables` returns an empty table per case and empties the values."""
    features = detail["features"]
    n_cases = len(detail["values"])
    tables = format_case_tables(detail, CASE_TABLE_ATTRIBUTES)
    assert len(tables) == n_cases
    assert all(table.empty and table.columns.tolist() == features for table in tables)
    assert detail["values"] == []
