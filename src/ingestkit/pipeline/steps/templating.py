"""Templates over columns: texts with `{column}` fields, filled row by row."""

import math
from collections.abc import Mapping
from string import Formatter

lazy import pandas as pd

_HELP = "write a field as {column} and a lone brace as {{ or }}"


def template_columns(template: str) -> list[str]:
    """Return the columns `template` names, each once, in the order it names them.

    Raises:
        ValueError: a brace is not closed, or a field is not a plain column name,
            such as `{}`, `{text!r}`, `{text:>10}` or `{row.text}`.
    """
    names: list[str] = []
    for _, name, spec, conversion in Formatter().parse(template):
        if name is None:
            continue
        if not name.isidentifier() or spec or conversion:
            written = name + (f"!{conversion}" if conversion else "")
            written += f":{spec}" if spec else ""
            raise ValueError(f"field {{{written}}} is not a plain column name")
        if name not in names:
            names.append(name)
    return names


def check_template(template: str, *, needs_column: bool) -> str:
    """Return `template` when it can be filled; say how to write it otherwise.

    Args:
        template: text with `{column}` fields.
        needs_column: refuse a template that names no column.

    Raises:
        ValueError: a field cannot be read, or no column is named and one is needed.
    """
    try:
        names = template_columns(template)
    except ValueError as e:
        raise ValueError(f"template cannot be read: {e}; {_HELP}") from e
    if needs_column and not names:
        raise ValueError("template names no column; put one in braces, such as {text}")
    return template


def as_text(value: object) -> str:
    """Return `value` as text; a missing value, as pandas marks one, is empty."""
    is_missing = (
        value is None
        or value is pd.NA
        or (isinstance(value, float) and math.isnan(value))
    )
    return "" if is_missing else str(value)


def fill(template: str, values: Mapping[str, object]) -> str:
    """Return `template` with each `{column}` replaced by the text of its value."""
    return template.format(**{name: as_text(value) for name, value in values.items()})


def literal(text: str) -> str:
    """Return `text` as a template that fills to `text` itself, braces included."""
    return text.replace("{", "{{").replace("}", "}}")
