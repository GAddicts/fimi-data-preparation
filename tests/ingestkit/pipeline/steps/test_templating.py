"""Templates name plain columns, fill with a row's texts and can hold any literal."""

import pandas as pd
import pytest

from ingestkit.pipeline.steps.templating import (
    as_text,
    check_template,
    fill,
    literal,
    template_columns,
)


def test_template_columns_are_the_named_fields_once_each_in_order():
    assert template_columns("{b} {a}: {b} {{not a field}}") == ["b", "a"]


@pytest.mark.parametrize(
    "template", ["{}", "{text!r}", "{text:>9}", "{row.text}", "{a"]
)
def test_a_field_that_is_not_a_plain_column_name_is_refused(template):
    with pytest.raises(ValueError, match=r"plain column name|expected|Single"):
        template_columns(template)


def test_check_template_says_how_to_write_a_field_and_asks_for_a_column_when_needed():
    with pytest.raises(ValueError, match=r"write a field as \{column\}"):
        check_template("{text:>9}", needs_column=False)
    with pytest.raises(ValueError, match="names no column"):
        check_template("no field", needs_column=True)

    assert check_template("no field", needs_column=False) == "no field"


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_a_missing_value_fills_as_an_empty_text(missing):
    assert (as_text(missing), fill("<{a}|{b}>", {"a": missing, "b": 3})) == ("", "<|3>")


def test_a_literal_fills_to_itself_whatever_braces_it_holds():
    text = 'Return {"key": 1} and {this}'

    assert fill(literal(text), {}) == text
