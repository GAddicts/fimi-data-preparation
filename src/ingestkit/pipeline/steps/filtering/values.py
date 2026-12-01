"""`values_filtering` step: keeps messages by lists of allowed and denied values."""

from attrs import define
from pydantic import Field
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


class ValuesFilteringConfig(StepConfig):
    """Settings of the `values_filtering` step."""

    allowed: dict[str, list[str]] = Field(
        default={},
        description="column to the values a message may have there; a column "
        "with an empty list is not checked",
    )
    denied: dict[str, list[str]] = Field(
        default={}, description="column to the values that drop a message"
    )


@StepFactory.register("values_filtering")  # Outermost: attrs replaces the class.
@define
class ValuesFiltering(Step[ValuesFilteringConfig]):
    """Step that applies a project's lists: languages, sources, channels."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        self.check_columns(table, [*config.allowed, *config.denied])
        kept = table
        dropped: dict[str, int] = {}
        for name, values in config.allowed.items():
            if values:
                before = len(kept)
                kept = rows(kept, column(kept, name).isin(values))
                dropped[name] = before - len(kept)
        for name, values in config.denied.items():
            before = len(kept)
            kept = rows(kept, ~column(kept, name).isin(values))
            dropped[name] = dropped.get(name, 0) + before - len(kept)
        return StepResult(kept, facts={"dropped_by_column": dropped})
