"""`urls_normalizing` step: strips schemes, `www.` and per-source URL parts."""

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

_PREFIX = r"^(?:https?://)?(?:www\.)?"


class URLsNormalizingConfig(StepConfig):
    """Settings of the `urls_normalizing` step."""

    columns: list[str] = Field(
        default=["url"],
        description="columns whose values lose `http://`, `https://` and `www.`",
    )
    url_column: str = Field(
        default="url", description="column remove_by_source changes"
    )
    source_column: str = "source"
    remove_by_source: dict[str, str] = Field(
        default={},
        description="source, spelled as in source_column, to a regular expression "
        "removed from the URLs of its messages, such as tracking parameters",
    )


def strip_prefix(urls: pd.Series) -> pd.Series:
    """Return `urls` as text without scheme and `www.`; missing ones stay missing."""
    return urls.astype("string").str.replace(_PREFIX, "", regex=True)


@StepFactory.register("urls_normalizing")  # Outermost: attrs replaces the class.
@define
class URLsNormalizing(Step[URLsNormalizingConfig]):
    """Step that makes the URLs of one page spell the same."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        self.check_columns(table, config.columns)
        result = table.assign(
            **{c: strip_prefix(column(table, c)) for c in config.columns}
        )
        if config.remove_by_source:
            self.check_columns(result, [config.url_column, config.source_column])
            urls = result[config.url_column]
            for source, pattern in config.remove_by_source.items():
                of_source = result[config.source_column] == source
                urls = urls.mask(of_source, urls.str.replace(pattern, "", regex=True))
            result = result.assign(**{config.url_column: urls})
        return StepResult(result)
