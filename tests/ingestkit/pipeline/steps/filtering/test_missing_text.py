"""`missing_text_filtering` keeps exactly the rows whose text has words."""

import pandas as pd

from ingestkit.pipeline.steps.base import StepFactory
from ingestkit.pipeline.steps.filtering.missing_text import has_text


def test_has_text_is_false_for_blank_text_and_for_values_that_are_not_text():
    values = pd.Series(["a", " \n", None, 1.5])

    assert has_text(values).tolist() == [True, False, False, False]


def test_rows_without_text_are_dropped(context):
    table = pd.DataFrame({"text": ["words", None, "   ", 5, "more"], "id": range(5)})
    step = StepFactory.from_config({"kind": "missing_text_filtering", "name": "m"})

    result = step.process(table, context)

    assert result.table["id"].tolist() == [0, 4]
