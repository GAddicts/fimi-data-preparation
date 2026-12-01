"""`concat_normalizing` step: joins the texts of several columns into one."""

from collections.abc import Sequence

from attrs import define
from pydantic import Field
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


class ConcatNormalizingConfig(StepConfig):
    """Settings of the `concat_normalizing` step."""

    columns: list[str] = Field(
        min_length=2,
        description="columns whose texts are joined, in this order, such as a title "
        "and the text; a missing or empty value is left out",
    )
    output_column: str = Field(
        description="may be one of `columns`, which it then replaces"
    )
    separator: str = ": "
    skip_contained: bool = Field(
        default=True,
        description="true: a text that a later column of the row already contains "
        "is left out, such as a title the text starts with",
    )
    skip_query: str | None = Field(
        default=None,
        description="pandas expression; rows where it is true get only the text of "
        'the last column, such as `source == "tiktok.com"`; null: none',
    )


def concat_texts(
    parts: Sequence[Sequence[object]],
    *,
    separator: str,
    skip_contained: bool,
    skip: Sequence[bool],
) -> list[str]:
    """Return, per row, the texts of its columns joined by `separator`.

    Args:
        parts: the values of each column, column by column, in joining order.
        separator: put between two texts of a row.
        skip_contained: leave out a text that a later column of the row contains.
        skip: rows that get only the text of the last column.
    """
    joined: list[str] = []
    for row, only_last in zip(zip(*parts, strict=True), skip, strict=True):
        texts = ["" if pd.isna(value) else str(value) for value in row]
        if only_last:
            joined.append(texts[-1])
            continue
        kept = [
            text
            for index, text in enumerate(texts)
            if text
            and not (
                skip_contained and any(text in later for later in texts[index + 1 :])
            )
        ]
        joined.append(separator.join(kept))
    return joined


@StepFactory.register("concat_normalizing")  # Outermost: attrs replaces the class.
@define
class ConcatNormalizing(Step[ConcatNormalizingConfig]):
    """Step that puts one text before another, such as a title before its text."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        self.check_columns(table, config.columns)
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
        last = column(table, config.columns[-1]).tolist()
        texts = concat_texts(
            [column(table, name).tolist() for name in config.columns],
            separator=config.separator,
            skip_contained=config.skip_contained,
            skip=skip,
        )
        n_joined = sum(
            text != ("" if pd.isna(before) else str(before))
            for text, before in zip(texts, last, strict=True)
        )
        return StepResult(
            table.assign(**{config.output_column: texts}), facts={"joined": n_joined}
        )
