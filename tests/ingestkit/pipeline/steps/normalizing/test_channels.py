"""`channels_normalizing` gives every message the channel it was published in."""

import pandas as pd
import pytest

from ingestkit.pipeline.steps.base import StepFactory
from ingestkit.pipeline.steps.normalizing.channels import channel_url


@pytest.mark.parametrize(
    ("source", "url", "expected"),
    [
        ("t.me", "t.me/channel/123", "t.me/channel"),
        ("T.me", "https://t.me/channel/123/", "t.me/channel"),
        ("news.md", "news.md/politics/story", "news.md"),
        ("ok.ru", "ok.ru/group/5/topic/9", "ok.ru/group/5/"),
        ("t.me", "t.me", "t.me"),
    ],
)
def test_channel_url_is_the_first_path_part_on_social_sources_and_the_site_elsewhere(
    source, url, expected
):
    assert (
        channel_url(source, url, social={"t.me"}, cuts={"ok.ru": "topic"}) == expected
    )


def test_channel_name_is_the_first_name_column_with_a_value_or_the_source(context):
    table = pd.DataFrame(
        {
            "url": ["t.me/a/1", "t.me/b/2", "news.md/x"],
            "source": ["t.me", "t.me", "news.md"],
            "group_name": ["Group &quot;A&quot;", None, "ignored"],
            "author_name": ["Author", "B author", "ignored"],
        }
    )
    step = StepFactory.from_config(
        {
            "kind": "channels_normalizing",
            "name": "channels",
            "social_sources": ["t.me"],
            "name_replacements": {"&quot;": '"'},
        }
    )

    result = step.process(table, context)

    assert result.table["channel_name"].tolist() == ['Group "A"', "B author", "news.md"]
    assert result.table["channel_url"].tolist() == ["t.me/a", "t.me/b", "news.md"]
    assert result.facts == {"channels": 3}
