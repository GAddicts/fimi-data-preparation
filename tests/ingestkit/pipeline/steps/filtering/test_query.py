"""`query_filtering` keeps the rows its expression is true for, or says why not."""

import pandas as pd
import pytest

from nuikit.errors import ConfigError

from ingestkit.pipeline.steps.base import StepFactory

TABLE = pd.DataFrame(
    {
        "source": ["vk.com", "vk.com", "t.me"],
        "channel_url": ["vk.com/a", "vk.com/b", "t.me/c"],
    }
)


def _step(query):
    return StepFactory.from_config(
        {"kind": "query_filtering", "name": "q", "query": query}
    )


def test_a_whitelist_rule_keeps_other_sources_and_the_listed_channels(context):
    step = _step('source != "vk.com" or channel_url in ["vk.com/a"]')

    assert step.process(TABLE, context).table["channel_url"].tolist() == [
        "vk.com/a",
        "t.me/c",
    ]


def test_a_text_method_can_be_used_in_the_query(context):
    step = _step('channel_url.str.match("vk.com/[ab]$")')

    assert len(step.process(TABLE, context).table) == 2


@pytest.mark.parametrize(
    ("query", "message"),
    [("missing == 1", "cannot be read"), ("source", "true or false")],
)
def test_a_query_that_cannot_filter_is_a_config_error(query, message, context):
    with pytest.raises(ConfigError, match=message):
        _step(query).process(TABLE, context)
