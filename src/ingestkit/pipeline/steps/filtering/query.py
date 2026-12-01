"""`query_filtering` step: keeps the messages that pass a pandas expression."""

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
    rows,
)


class QueryFilteringConfig(StepConfig):
    """Settings of the `query_filtering` step."""

    query: str = Field(
        description="pandas expression over the columns, true for the messages "
        'kept, such as `source != "vk.com" or channel_url in ["vk.com/a"]`'
    )


@StepFactory.register("query_filtering")  # Outermost: attrs replaces the class.
@define
class QueryFiltering(Step[QueryFilteringConfig]):
    """Step for a rule that the list and duplicate steps cannot express."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        query = self.config.query
        try:
            # The python engine also reads `.str` methods, which numexpr refuses.
            mask = table.eval(query, engine="python")
        except Exception as e:
            raise ConfigError(
                f"step {self.name}: query `{query}` cannot be read: {e}; "
                f"the table has the columns {', '.join(map(str, table.columns))}"
            ) from e
        if not (isinstance(mask, pd.Series) and mask.dtype == bool):
            raise ConfigError(
                f"step {self.name}: query `{query}` gives no true or false per "
                'message; write a comparison such as `language == "russian"`'
            )
        return StepResult(rows(table, mask))
