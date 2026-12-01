"""`duplicates_filtering` step: keeps one message per value of some columns."""

from typing import Literal

from attrs import define
from pydantic import Field
lazy import pandas as pd

from ingestkit.pipeline.steps.base import (
    Step,
    StepConfig,
    StepContext,
    StepFactory,
    StepResult,
)


class DuplicatesFilteringConfig(StepConfig):
    """Settings of the `duplicates_filtering` step."""

    subset: list[str] = Field(
        default=["url"],
        min_length=1,
        description="messages equal in all of these columns are duplicates",
    )
    keep: Literal["first", "last"] = Field(
        default="last", description="first|last: which of the duplicates stays"
    )


@StepFactory.register("duplicates_filtering")  # Outermost: attrs replaces the class.
@define
class DuplicatesFiltering(Step[DuplicatesFilteringConfig]):
    """Step that removes the copies of a message."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        self.check_columns(table, self.config.subset)
        kept = table.drop_duplicates(subset=self.config.subset, keep=self.config.keep)
        return StepResult(kept)
