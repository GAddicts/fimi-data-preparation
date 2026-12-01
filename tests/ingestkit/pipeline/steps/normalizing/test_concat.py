"""`concat_normalizing` joins columns in order and leaves out what adds nothing."""

import pandas as pd
import pytest

from nuikit.errors import ConfigError

from ingestkit.pipeline.steps.base import StepFactory
from ingestkit.pipeline.steps.normalizing.concat import concat_texts


def _step(**settings):
    return StepFactory.from_config(
        {
            "kind": "concat_normalizing",
            "name": "titles",
            "columns": ["title", "text"],
            "output_column": "text",
            **settings,
        }
    )


def test_concat_texts_leaves_out_empty_and_contained_texts_and_skipped_rows():
    titles = ["Flood", "Flood", None, "", "Flood"]
    texts = ["rain fell", "Flood: rain", "a", "b", "rain fell"]

    joined = concat_texts(
        [titles, texts],
        separator=": ",
        skip_contained=True,
        skip=[False, False, False, False, True],
    )

    assert joined == ["Flood: rain fell", "Flood: rain", "a", "b", "rain fell"]


def test_concat_texts_repeats_a_contained_text_when_told_to_and_joins_three_columns():
    joined = concat_texts(
        [["S"], ["T"], ["T and more"]],
        separator=" | ",
        skip_contained=False,
        skip=[False],
    )

    assert joined == ["S | T | T and more"]


def test_the_joined_text_goes_to_the_output_column_and_the_inputs_stay(context):
    table = pd.DataFrame({"title": ["T", "T"], "text": ["a", "T b"]})

    result = _step(output_column="titled").process(table, context)

    assert (
        result.table["titled"].tolist(),
        result.table["text"].tolist(),
        result.facts,
    ) == (["T: a", "T b"], ["a", "T b"], {"joined": 1})


def test_skip_query_leaves_the_matching_rows_with_the_last_column_only(context):
    table = pd.DataFrame(
        {"title": ["T", "T"], "text": ["a", "b"], "source": ["tiktok.com", "news.md"]}
    )

    result = _step(skip_query='source == "tiktok.com"').process(table, context)

    assert result.table["text"].tolist() == ["a", "T: b"]


def test_skip_query_that_names_no_column_is_a_config_error(context):
    table = pd.DataFrame({"title": ["T"], "text": ["a"]})

    with pytest.raises(ConfigError, match="skip_query"):
        _step(skip_query="nothing == 1").process(table, context)
