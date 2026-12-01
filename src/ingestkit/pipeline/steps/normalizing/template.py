"""`template_normalizing` step: writes a column from a template over other columns."""

import math
from collections.abc import Mapping, Sequence
from string import Formatter

from attrs import define
from pydantic import Field, field_validator
lazy import pandas as pd

from nuikit.errors import ConfigError

from ingestkit.pipeline.steps.base import (
    Step,
    StepConfig,
    StepContext,
    StepFactory,
    StepResult,
    column,
)


class TemplateNormalizingConfig(StepConfig):
    """Settings of the `template_normalizing` step."""

    template: str = Field(
        description="text of a row with `{column}` where the row's value of that "
        r"column goes, such as `{title}: {text}`; `{{` and `}}` are braces"
    )
    output_column: str = Field(
        description="may be a column the template names, which it then replaces; "
        "a new column is empty in the rows that are skipped"
    )
    skip_empty: bool = Field(
        default=True,
        description="true: a row where a value the template names is missing or "
        "empty keeps its text in output_column",
    )
    skip_contained: bool = Field(
        default=True,
        description="true: a row keeps its text when output_column already "
        "contains every other value the template names, such as a title the text "
        "starts with; nothing is checked when the template does not name "
        "output_column",
    )
    skip_query: str | None = Field(
        default=None,
        description="pandas expression; rows where it is true keep their text in "
        'output_column, such as `source == "tiktok.com"`; null: none',
    )

    @field_validator("template")
    @classmethod
    def _names_plain_columns(cls, template: str) -> str:
        try:
            names = template_columns(template)
        except ValueError as e:
            raise ValueError(
                f"template cannot be read: {e}; write a field as {{column}} and a lone "
                "brace as {{ or }}"
            ) from e
        if not names:
            raise ValueError(
                "template names no column; put one in braces, such as {text}"
            )
        return template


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


def _as_text(value: object) -> str:
    """Return `value` as text; a missing value, as pandas marks one, is empty."""
    is_missing = (
        value is None
        or value is pd.NA
        or (isinstance(value, float) and math.isnan(value))
    )
    return "" if is_missing else str(value)


def fill_template(
    template: str,
    values: Mapping[str, Sequence[object]],
    *,
    current: Sequence[object],
    skip: Sequence[bool],
    skip_empty: bool,
    contained_in: str | None,
) -> list[str]:
    """Return, per row, the template filled with the row's values, or its text.

    Args:
        template: text with `{column}` fields.
        values: the values of each column the template names.
        current: what a row keeps when the template is not filled for it; a
            missing value is an empty text.
        skip: rows that keep their text.
        skip_empty: also keep it when a value the template names is missing or
            empty.
        contained_in: column whose text may already hold the other values, which
            then keeps the row's text; None: not checked.
    """
    filled: list[str] = []
    for index, kept in enumerate(current):
        texts = {name: _as_text(of_column[index]) for name, of_column in values.items()}
        # An empty value is in every text: it says nothing about being contained.
        others = [text for name, text in texts.items() if name != contained_in and text]
        keeps = (
            skip[index]
            or (skip_empty and not all(texts.values()))
            or (
                contained_in is not None
                and bool(others)
                and all(text in texts[contained_in] for text in others)
            )
        )
        if keeps:
            filled.append(_as_text(kept))
        else:
            filled.append(template.format(**texts))
    return filled


@StepFactory.register("template_normalizing")  # Outermost: attrs replaces the class.
@define
class TemplateNormalizing(Step[TemplateNormalizingConfig]):
    """Step that builds a text from other columns, such as a title before a text."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        names = template_columns(config.template)
        self.check_columns(table, names)
        skip = [False] * len(table)
        if config.skip_query:
            try:
                mask = table.eval(config.skip_query, engine="python")
                skip = pd.Series(mask, index=table.index).astype(bool).tolist()
            except Exception as e:
                raise ConfigError(
                    f"step {self.name}: skip_query `{config.skip_query}` cannot be "
                    f"read: {e}; the table has {', '.join(map(str, table.columns))}"
                ) from e
        # A new column has no text to keep: a row that is skipped gets an empty one.
        current = (
            column(table, config.output_column).tolist()
            if config.output_column in table
            else [""] * len(table)
        )
        checks_contained = config.skip_contained and config.output_column in names
        texts = fill_template(
            config.template,
            {name: column(table, name).tolist() for name in names},
            current=current,
            skip=skip,
            skip_empty=config.skip_empty,
            contained_in=config.output_column if checks_contained else None,
        )
        n_filled = sum(
            text != _as_text(before)
            for text, before in zip(texts, current, strict=True)
        )
        return StepResult(
            table.assign(**{config.output_column: texts}), facts={"filled": n_filled}
        )
