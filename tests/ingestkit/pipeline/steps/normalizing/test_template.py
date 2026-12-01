"""`template_normalizing` fills a template per row and leaves rows it would spoil."""

import pandas as pd
import pytest
from pydantic import ValidationError

from nuikit.errors import ConfigError

from ingestkit.pipeline.steps.base import StepFactory
from ingestkit.pipeline.steps.normalizing.template import (
    fill_template,
    template_columns,
)


def _step(**settings):
    return StepFactory.from_config(
        {
            "kind": "template_normalizing",
            "name": "titles",
            "template": "Title: {title}.\n{text}",
            "output_column": "text",
            **settings,
        }
    )


def _fill(template, values, **options):
    options = {"skip_empty": True, "contained_in": None, **options}
    n_rows = len(next(iter(values.values())))
    options.setdefault("current", ["kept"] * n_rows)
    options.setdefault("skip", [False] * n_rows)
    return fill_template(template, values, **options)


def test_template_columns_are_the_named_fields_once_each_in_order():
    assert template_columns("{b} {a}: {b} {{not a field}}") == ["b", "a"]


@pytest.mark.parametrize(
    "template", ["{}", "{text!r}", "{text:>9}", "{row.text}", "{a"]
)
def test_a_field_that_is_not_a_plain_column_name_is_refused(template):
    with pytest.raises(ValueError, match=r"plain column name|expected|Single"):
        template_columns(template)


def test_a_row_with_an_empty_or_missing_value_keeps_its_text_unless_told_otherwise():
    values = {"title": ["T", "", None], "text": ["a", "b", "c"]}

    kept = _fill("{title}: {text}", values)
    filled = _fill("{title}: {text}", values, skip_empty=False)

    assert (kept, filled) == (["T: a", "kept", "kept"], ["T: a", ": b", ": c"])


def test_a_row_whose_text_already_holds_the_other_values_keeps_it():
    values = {"title": ["Flood", "Flood"], "text": ["Flood: rain", "rain"]}

    filled = _fill(
        "{title}: {text}", values, current=values["text"], contained_in="text"
    )

    assert filled == ["Flood: rain", "Flood: rain"]


def test_an_empty_value_does_not_count_as_contained():
    values = {"title": [""], "text": ["rain"]}

    filled = _fill(
        "{title}: {text}",
        values,
        skip_empty=False,
        current=["rain"],
        contained_in="text",
    )

    assert filled == [": rain"]


def test_a_skipped_row_keeps_its_text_and_a_missing_one_is_empty():
    values = {"text": ["a", "b"]}

    filled = _fill("<{text}>", values, current=["x", None], skip=[True, True])

    assert filled == ["x", ""]


def test_the_template_replaces_a_column_it_names_and_counts_the_rows_it_filled(context):
    table = pd.DataFrame({"title": ["T", "T", None], "text": ["a", "T b", "c"]})

    result = _step().process(table, context)

    assert (result.table["text"].tolist(), result.facts) == (
        ["Title: T.\na", "T b", "c"],
        {"filled": 1},
    )
    assert table["text"].tolist() == ["a", "T b", "c"]


def test_a_new_output_column_gets_the_template_and_nothing_is_checked_as_contained(
    context,
):
    table = pd.DataFrame({"title": ["T", ""], "text": ["T b", "c"]})

    result = _step(output_column="titled", template="{title}|{text}").process(
        table, context
    )

    assert result.table["titled"].tolist() == ["T|T b", ""]


def test_skip_query_leaves_the_matching_rows_as_they_are(context):
    table = pd.DataFrame(
        {"title": ["T", "T"], "text": ["a", "b"], "source": ["tiktok.com", "news.md"]}
    )

    result = _step(skip_query='source == "tiktok.com"', template="{title}: {text}")
    texts = result.process(table, context).table["text"].tolist()

    assert texts == ["a", "T: b"]


def test_skip_query_that_names_no_column_is_a_config_error(context):
    table = pd.DataFrame({"title": ["T"], "text": ["a"]})

    with pytest.raises(ConfigError, match="skip_query"):
        _step(skip_query="nothing == 1").process(table, context)


def test_a_template_without_a_column_is_refused():
    with pytest.raises(ValidationError, match="names no column"):
        _step(template="no fields here")
