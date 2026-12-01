"""`columns_normalizing` renames, selects and types columns without touching rows."""

import pandas as pd
import pytest

from nuikit.errors import DataError

from ingestkit.pipeline.steps.base import StepFactory


def _step(**settings):
    return StepFactory.from_config(
        {"kind": "columns_normalizing", "name": "columns", **settings}
    )


def test_rename_skips_a_column_the_table_lacks(context):
    table = pd.DataFrame({"fullText": ["a"], "id": [1]})

    result = _step(rename={"fullText": "text", "pubTime": "datetime"}).process(
        table, context
    )

    assert list(result.table.columns) == ["text", "id"]
    assert list(table.columns) == ["fullText", "id"]


def test_required_column_missing_after_renaming_is_refused(context):
    with pytest.raises(DataError, match="no column url"):
        _step(required=["url"]).process(pd.DataFrame({"id": [1]}), context)


def test_keep_orders_the_columns_and_skips_absent_ones(context):
    table = pd.DataFrame({"a": [1], "b": [2], "c": [3]})

    result = _step(keep=["c", "missing", "a"]).process(table, context)

    assert list(result.table.columns) == ["c", "a"]


def test_integer_columns_turn_missing_counts_into_zero(context):
    table = pd.DataFrame({"likes": [1.0, None]})

    result = _step(integer_columns=["likes", "views"]).process(table, context)

    assert result.table["likes"].tolist() == [1, 0]
