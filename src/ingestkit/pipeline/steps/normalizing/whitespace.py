"""`whitespace_normalizing` step: collapses runs of spaces and blank lines."""

from attrs import define
lazy import pandas as pd

from ingestkit.pipeline.steps.base import (
    Step,
    StepConfig,
    StepContext,
    StepFactory,
    StepResult,
    column,
)


class WhitespaceNormalizingConfig(StepConfig):
    """Settings of the `whitespace_normalizing` step."""

    text_column: str = "text"


def collapse_whitespace(texts: pd.Series) -> pd.Series:
    """Return `texts` with single spaces and newlines and no blank lines."""
    return (
        texts.astype("string")
        .str.replace(r"\r\n?", "\n", regex=True)
        .str.replace(r"[ \t]+", " ", regex=True)
        .str.replace(r" ?\n ?", "\n", regex=True)
        .str.replace(r"\n{2,}", "\n", regex=True)
        .str.strip()
    )


@StepFactory.register("whitespace_normalizing")  # Outermost: attrs replaces the class.
@define
class WhitespaceNormalizing(Step[WhitespaceNormalizingConfig]):
    """Step that removes whitespace a reader would not miss."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        name = self.config.text_column
        self.check_columns(table, [name])
        texts = collapse_whitespace(column(table, name))
        return StepResult(table.assign(**{name: texts}))
