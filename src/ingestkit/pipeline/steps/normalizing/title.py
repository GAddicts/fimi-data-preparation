"""`title_normalizing` step: puts a message's title before its text."""

from attrs import define
from pydantic import Field
lazy import numpy as np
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


class TitleNormalizingConfig(StepConfig):
    """Settings of the `title_normalizing` step."""

    text_column: str = "text"
    title_column: str = "title"
    separator: str = Field(default=": ", description="between the title and the text")
    skip_query: str | None = Field(
        default=None,
        description="pandas expression; messages where it is true keep their text, "
        'such as `source == "tiktok.com"`; null: none',
    )


def prepend_titles(
    texts: pd.Series, titles: pd.Series, *, separator: str, skip: pd.Series
) -> pd.Series:
    """Return each text with its title before it.

    A text keeps its form when its row is in `skip`, when it has no title, or when
    it already contains the title.
    """
    titles = titles.fillna("").astype(str)
    contained = [
        title in text for title, text in zip(titles, texts.astype(str), strict=True)
    ]
    unchanged = skip | (titles == "") | pd.Series(contained, index=texts.index)
    return pd.Series(
        np.where(unchanged, texts, titles + separator + texts.astype(str)),
        index=texts.index,
    )


@StepFactory.register("title_normalizing")  # Outermost: attrs replaces the class.
@define
class TitleNormalizing(Step[TitleNormalizingConfig]):
    """Step that makes the title part of the text the later steps read."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        self.check_columns(table, [config.text_column, config.title_column])
        skip = pd.Series(data=False, index=table.index)
        if config.skip_query:
            try:
                skip = table.eval(config.skip_query, engine="python").astype(bool)
            except Exception as e:
                raise ConfigError(
                    f"step {self.name}: skip_query `{config.skip_query}` cannot be "
                    f"read: {e}; the table has {', '.join(map(str, table.columns))}"
                ) from e
        texts = prepend_titles(
            column(table, config.text_column),
            column(table, config.title_column),
            separator=config.separator,
            skip=skip,
        )
        n_prepended = int((texts != table[config.text_column]).sum())
        return StepResult(
            table.assign(**{config.text_column: texts}),
            facts={"prepended": n_prepended},
        )
