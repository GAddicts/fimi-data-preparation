"""`title_normalizing` prepends a title once, and only where it is wanted."""

import pandas as pd
import pytest

from nuikit.errors import ConfigError

from ingestkit.pipeline.steps.base import StepFactory
from ingestkit.pipeline.steps.normalizing.title import prepend_titles


def test_prepend_titles_skips_the_rows_it_is_told_to():
    texts = prepend_titles(
        pd.Series(["a", "b"]),
        pd.Series(["T", "T"]),
        separator=" - ",
        skip=pd.Series([True, False]),
    )

    assert texts.tolist() == ["a", "T - b"]


def _step(**settings):
    return StepFactory.from_config(
        {"kind": "title_normalizing", "name": "titles", **settings}
    )


def test_title_is_prepended_unless_missing_or_already_in_the_text(context):
    table = pd.DataFrame(
        {
            "title": ["Flood", "Flood", None, ""],
            "text": ["rain fell", "Flood: rain", "a", "b"],
        }
    )

    result = _step().process(table, context)

    assert result.table["text"].tolist() == [
        "Flood: rain fell",
        "Flood: rain",
        "a",
        "b",
    ]
    assert result.facts == {"prepended": 1}


def test_skip_query_leaves_the_matching_messages_as_they_are(context):
    table = pd.DataFrame(
        {"title": ["T", "T"], "text": ["a", "b"], "source": ["tiktok.com", "news.md"]}
    )

    result = _step(skip_query='source == "tiktok.com"').process(table, context)

    assert result.table["text"].tolist() == ["a", "T: b"]


def test_skip_query_that_names_no_column_is_a_config_error(context):
    table = pd.DataFrame({"title": ["T"], "text": ["a"]})

    with pytest.raises(ConfigError, match="skip_query"):
        _step(skip_query="nothing == 1").process(table, context)
