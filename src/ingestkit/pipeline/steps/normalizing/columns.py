"""`columns_normalizing` step: renames the columns and keeps the ones wanted."""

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
)


class ColumnsNormalizingConfig(StepConfig):
    """Settings of the `columns_normalizing` step."""

    rename: dict[str, str] = Field(
        default={},
        description="column of the table to the name it gets; a column the table "
        "lacks is skipped",
    )
    required: list[str] = Field(
        default=[], description="columns the table must have after renaming"
    )
    keep: list[str] | None = Field(
        default=None,
        description="columns kept, in this order; null: all; one the table lacks "
        "is skipped",
    )
    integer_columns: list[str] = Field(
        default=[],
        description="columns made whole numbers, a missing value 0; one the table "
        "lacks is skipped",
    )


@StepFactory.register("columns_normalizing")  # Outermost: attrs replaces the class.
@define
class ColumnsNormalizing(Step[ColumnsNormalizingConfig]):
    """Step that gives the columns the names the later steps read."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        renamed = table.rename(columns=self.config.rename)
        self.check_columns(renamed, self.config.required)
        if self.config.keep is not None:
            renamed = renamed.loc[:, [c for c in self.config.keep if c in renamed]]
        counts = {
            name: column(renamed, name).fillna(0).astype(int)
            for name in self.config.integer_columns
            if name in renamed
        }
        return StepResult(
            renamed.assign(**counts), facts={"columns": list(renamed.columns)}
        )
