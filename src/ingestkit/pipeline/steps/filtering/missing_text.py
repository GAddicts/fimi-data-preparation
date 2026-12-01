"""`missing_text_filtering` step: drops messages that have no text."""

from attrs import define
lazy import pandas as pd

from ingestkit.pipeline.steps.base import (
    Step,
    StepConfig,
    StepContext,
    StepFactory,
    StepResult,
    column,
    rows,
)


class MissingTextFilteringConfig(StepConfig):
    """Settings of the `missing_text_filtering` step."""

    text_column: str = "text"


def has_text(texts: pd.Series) -> pd.Series:
    """Tell, per value, whether it is text with something besides whitespace."""
    return texts.map(lambda text: isinstance(text, str) and bool(text.strip()))


@StepFactory.register("missing_text_filtering")  # Outermost: attrs replaces the class.
@define
class MissingTextFiltering(Step[MissingTextFilteringConfig]):
    """Step that keeps the messages the text steps can read."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        self.check_columns(table, [self.config.text_column])
        mask = has_text(column(table, self.config.text_column))
        return StepResult(rows(table, mask))
