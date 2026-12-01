"""`length_filtering` step: drops texts that are too short or too long."""

from attrs import define
from pydantic import Field, NonNegativeInt, PositiveInt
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


class LengthFilteringConfig(StepConfig):
    """Settings of the `length_filtering` step."""

    text_column: str = "text"
    min_words: NonNegativeInt = Field(
        default=4, description="a text with fewer whitespace-separated words is dropped"
    )
    max_chars: PositiveInt | None = Field(
        default=None, description="a longer text is dropped; null: no limit"
    )


@StepFactory.register("length_filtering")  # Outermost: attrs replaces the class.
@define
class LengthFiltering(Step[LengthFilteringConfig]):
    """Step that keeps the texts long enough to carry a statement."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        self.check_columns(table, [config.text_column])
        texts = column(table, config.text_column).astype(str)
        too_short = texts.str.split().str.len() < config.min_words
        too_long = (
            texts.str.len() > config.max_chars
            if config.max_chars is not None
            else pd.Series(data=False, index=table.index)
        )
        facts = {"too_short": int(too_short.sum()), "too_long": int(too_long.sum())}
        return StepResult(rows(table, ~(too_short | too_long)), facts=facts)
