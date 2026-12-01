"""`url_source_filtering` step: drops messages whose URL is not of their source."""

from urllib.parse import urlparse

from attrs import define
lazy import pandas as pd

from ingestkit.pipeline.steps.base import (
    Step,
    StepConfig,
    StepContext,
    StepFactory,
    StepResult,
    rows,
)


class URLSourceFilteringConfig(StepConfig):
    """Settings of the `url_source_filtering` step."""

    url_column: str = "url"
    source_column: str = "source"


def source_matches_url(source: str, url: str) -> bool:
    """Tell whether `url` is on the site `source` names.

    The source is the URL's host, or one of the host's parts between dots.
    """
    source, url = source.lower(), url.lower()
    with_scheme = url if url.startswith(("http://", "https://")) else f"http://{url}"
    host = urlparse(with_scheme).netloc
    return source == host or source in host.split(".")


@StepFactory.register("url_source_filtering")  # Outermost: attrs replaces the class.
@define
class URLSourceFiltering(Step[URLSourceFilteringConfig]):
    """Step that removes messages attributed to a site their URL is not on."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        self.check_columns(table, [config.url_column, config.source_column])
        pairs = zip(
            table[config.source_column].astype(str),
            table[config.url_column].astype(str),
            strict=True,
        )
        mask = [source_matches_url(source, url) for source, url in pairs]
        return StepResult(rows(table, mask))
