"""`url_source_filtering` keeps a message only when its URL is on its source."""

import pandas as pd
import pytest

from ingestkit.pipeline.steps.base import StepFactory
from ingestkit.pipeline.steps.filtering.url_source import source_matches_url


@pytest.mark.parametrize(
    ("source", "url", "expected"),
    [
        ("t.me", "t.me/channel/1", True),
        ("T.me", "https://T.ME/channel", True),
        ("facebook", "m.facebook.com/post", True),
        ("news.md", "other.md/news.md/story", False),
        ("t.me", "evil.example/t.me", False),
    ],
)
def test_source_matches_url_compares_the_host_and_not_the_path(source, url, expected):
    assert source_matches_url(source, url) is expected


def test_mismatched_rows_are_dropped(context):
    table = pd.DataFrame({"source": ["t.me", "t.me"], "url": ["t.me/a/1", "x.md/a"]})
    step = StepFactory.from_config({"kind": "url_source_filtering", "name": "u"})

    assert step.process(table, context).table["url"].tolist() == ["t.me/a/1"]
