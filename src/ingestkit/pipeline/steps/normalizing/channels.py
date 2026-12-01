"""`channels_normalizing` step: derives each message's channel URL and name."""

from collections.abc import Collection, Mapping
from urllib.parse import urlparse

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


class ChannelsNormalizingConfig(StepConfig):
    """Settings of the `channels_normalizing` step."""

    url_column: str = "url"
    source_column: str = "source"
    social_sources: list[str] = Field(
        default=[],
        description="lowercase sources where a channel is the first part of the "
        "URL path, such as t.me; elsewhere the channel is the site",
    )
    path_cut_by_source: dict[str, str] = Field(
        default={},
        description="lowercase source to a text: the channel URL of its messages "
        "is the URL up to that text; replaces the social_sources rule for it",
    )
    name_columns: list[str] = Field(
        default=["group_name", "author_name"],
        description="columns tried in order for the channel name of a social "
        "source; elsewhere the name is the source",
    )
    name_replacements: dict[str, str] = Field(
        default={}, description="text in a channel name to what replaces it"
    )
    channel_url_column: str = Field(
        default="channel_url", description="column the step writes"
    )
    channel_name_column: str = Field(
        default="channel_name", description="column the step writes"
    )


def channel_url(
    source: str, url: str, *, social: Collection[str], cuts: Mapping[str, str]
) -> str:
    """Return the URL of the channel a message at `url` belongs to.

    Args:
        source: site of the message.
        url: address of the message, with or without a scheme.
        social: lowercase sources whose channel is the first part of the path.
        cuts: lowercase source to the text its channel URL ends before.
    """
    with_scheme = url if url.startswith(("http://", "https://")) else f"http://{url}"
    parsed = urlparse(with_scheme)
    path = parsed.path.rstrip("/")
    source = source.lower()
    if source in cuts:
        return f"{parsed.netloc}{path.split(cuts[source])[0].rstrip('/')}/"
    parts = [part for part in path.split("/") if part]
    if source in social and parts:
        return f"{parsed.netloc}/{parts[0]}"
    return parsed.netloc


@StepFactory.register("channels_normalizing")  # Outermost: attrs replaces the class.
@define
class ChannelsNormalizing(Step[ChannelsNormalizingConfig]):
    """Step that adds the channel a message was published in."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        self.check_columns(table, [config.url_column, config.source_column])
        social = set(config.social_sources)
        sources = table[config.source_column].astype(str)
        urls = [
            channel_url(source, url, social=social, cuts=config.path_cut_by_source)
            for source, url in zip(
                sources, table[config.url_column].astype(str), strict=True
            )
        ]

        names = pd.Series(pd.NA, index=table.index, dtype="string")
        for column in config.name_columns:
            if column in table:
                names = names.fillna(table[column].astype("string"))
        is_social = sources.str.lower().isin(social)
        names = names.where(is_social, sources).fillna("")
        for old, new in config.name_replacements.items():
            names = names.str.replace(old, new, regex=False)

        result = table.assign(
            **{config.channel_url_column: urls, config.channel_name_column: names}
        )
        return StepResult(result, facts={"channels": int(pd.Series(urls).nunique())})
