"""`length_filtering` drops the texts outside its limits and counts both ends."""

import pandas as pd

from ingestkit.pipeline.steps.base import StepFactory


def test_short_and_long_texts_are_dropped_and_counted(context):
    table = pd.DataFrame({"text": ["one two", "one two three four", "w " * 50]})
    step = StepFactory.from_config(
        {"kind": "length_filtering", "name": "len", "min_words": 4, "max_chars": 40}
    )

    result = step.process(table, context)

    assert result.table["text"].tolist() == ["one two three four"]
    assert result.facts == {"too_short": 1, "too_long": 1}
