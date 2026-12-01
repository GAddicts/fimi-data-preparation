"""`duplicates_filtering` leaves one row per value of its columns."""

import pandas as pd

from ingestkit.pipeline.steps.base import StepFactory


def test_the_last_of_the_duplicates_stays_by_default(context):
    table = pd.DataFrame({"url": ["a", "b", "a"], "id": [1, 2, 3]})
    step = StepFactory.from_config({"kind": "duplicates_filtering", "name": "d"})

    result = step.process(table, context)

    assert result.table["id"].tolist() == [2, 3]


def test_keep_first_and_a_subset_of_two_columns(context):
    table = pd.DataFrame({"a": [1, 1, 1], "b": [1, 1, 2], "id": [1, 2, 3]})
    step = StepFactory.from_config(
        {
            "kind": "duplicates_filtering",
            "name": "d",
            "subset": ["a", "b"],
            "keep": "first",
        }
    )

    result = step.process(table, context)

    assert result.table["id"].tolist() == [1, 3]
