"""`urls_normalizing` makes the spellings of one address equal."""

import pandas as pd

from ingestkit.pipeline.steps.base import StepFactory
from ingestkit.pipeline.steps.normalizing.urls import strip_prefix


def test_strip_prefix_removes_scheme_and_www_and_keeps_missing_values():
    urls = pd.Series(["https://www.a.md/x", "http://b.md", "c.md/www.x", None])

    assert strip_prefix(urls).tolist()[:3] == ["a.md/x", "b.md", "c.md/www.x"]
    assert strip_prefix(urls).isna().tolist() == [False, False, False, True]


def test_remove_by_source_changes_only_the_urls_of_that_source(context):
    table = pd.DataFrame(
        {
            "url": ["https://t.me/a/1?single", "x.md/p?single"],
            "source": ["t.me", "x.md"],
        }
    )
    step = StepFactory.from_config(
        {
            "kind": "urls_normalizing",
            "name": "urls",
            "remove_by_source": {"t.me": r"\?.*$"},
        }
    )

    result = step.process(table, context)

    assert result.table["url"].tolist() == ["t.me/a/1", "x.md/p?single"]
